#pragma once

#include "DeepLearning/Api/DataType.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Api/Network/Network.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Thor::SegmentedPrimitiveDetail {

inline bool isSupportedValueDataType(DataType dataType) {
    return dataType == DataType::FP16 || dataType == DataType::BF16 || dataType == DataType::FP32;
}

inline void requireSupportedValueDataType(DataType dataType, const char* layerName) {
    if (!isSupportedValueDataType(dataType)) {
        throw std::invalid_argument(std::string(layerName) +
                                    " supports only FP16, BF16, and FP32 values; FP64 and non-floating dtypes are intentionally unsupported.");
    }
}

inline uint64_t elementsPerValue(const std::vector<uint64_t>& trailingDimensions, const char* layerName) {
    uint64_t elements = 1;
    for (uint64_t dim : trailingDimensions) {
        if (dim == 0 || elements > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::overflow_error(std::string(layerName) + " trailing value size overflows uint64_t.");
        }
        elements *= dim;
    }
    return elements;
}

// What a saved Tensor::architectureJson() of `live` must be after load. Saved ids are the
// tensors' original graph ids.
inline nlohmann::json expectedTensorReference(const Tensor& live) {
    return nlohmann::json{{"version", live.getVersion()},
                          {"id", live.getOriginalId()},
                          {"dimensions", live.getDimensions()},
                          {"data_type", nlohmann::json(live.getDataType())}};
}

inline void requireTensorReference(const nlohmann::json& serialized, const Tensor& live, const char* layerName) {
    if (serialized != expectedTensorReference(live)) {
        throw std::runtime_error(std::string(layerName) + " serialized tensor reference does not match its graph tensor.");
    }
}

// The record form of a ragged layer (plans/Thor_Ragged_Record_Dedup_Plan_2026-12-18.md): each graph tensor is written
// once, in the layer's own slot, as Tensor::architectureJson(); each distinct row partition is written once, as its
// token's record: "row_partition" where the layer has one, or a "row_partitions" table that the layer's parts name by
// index where it has several. A layer that can be ragged or dense adds "use_ragged". M is a ragged tensor's values'
// leading extent. Which slots lie on which partition is the layer's own rule.

// A tensor the layer creates (an output), from its record, which must be exactly that tensor's record.
inline Tensor readOwnedTensor(const nlohmann::json& record, const char* layerName) {
    const Tensor tensor = Tensor::deserialize(record);
    requireTensorReference(record, tensor, layerName);
    return tensor;
}

// A graph tensor named by its record: looked up by its original id, and the record must equal it.
inline Tensor readGraphTensor(const nlohmann::json& record, Network* network, const char* layerName) {
    if (!record.is_object() || !record.contains("id")) {
        throw std::runtime_error(std::string(layerName) + " serialized tensor reference is malformed.");
    }
    Tensor tensor = network->getApiTensorByOriginalId(record.at("id").get<uint64_t>());
    requireTensorReference(record, tensor, layerName);
    return tensor;
}

// A row partition's token, written once per partition under `key`.
inline void writeRowPartition(nlohmann::json& j, const char* key, const RaggedTensor& onPartition) {
    j[key] = onPartition.getRowPartitionToken().architectureJson();
}

// The token a record names: a graph tensor, one element.
inline Tensor readRowPartition(const nlohmann::json& record, Network* network, const char* layerName) {
    Tensor token = readGraphTensor(record, network, layerName);
    if (token.getDimensions() != std::vector<uint64_t>{1}) {
        throw std::runtime_error(std::string(layerName) + " row partition token must be a [1] tensor.");
    }
    return token;
}

// values on the partition token names, with M its leading extent.
inline RaggedTensor onRowPartition(const Tensor& values, const Tensor& token, const char* layerName) {
    const std::vector<uint64_t> dimensions = values.getDimensions();
    if (dimensions.empty() || dimensions.front() == 0) {
        throw std::runtime_error(std::string(layerName) + " ragged values need a leading extent M.");
    }
    return RaggedTensor::logical(values, token, dimensions.front());
}

// The graph tensor a record names, on the partition `token` names.
inline RaggedTensor readGraphTensorOnRowPartition(const nlohmann::json& record,
                                                  const Tensor& token,
                                                  Network* network,
                                                  const char* layerName) {
    return onRowPartition(readGraphTensor(record, network, layerName), token, layerName);
}

// An output the layer creates on `partition`'s row partition: its record must be exactly a tensor record, its leading
// extent the partition's M, and its identity its own.
inline RaggedTensor readOwnedOutputOnRowPartition(const nlohmann::json& record,
                                                  const RaggedTensor& partition,
                                                  const char* layerName) {
    const Tensor output = readOwnedTensor(record, layerName);
    if (output.getDimensions().empty() || output.getDimensions().front() != partition.getMaxValuesPerRow() ||
        output.getOriginalId() == partition.getValues().getOriginalId() ||
        output.getOriginalId() == partition.getRowPartitionToken().getOriginalId()) {
        throw std::runtime_error(std::string(layerName) + " ragged output must own its values and have its partition's M.");
    }
    return partition.withValues(output);
}

// A dense record (use_ragged false), or a dense side, must name no row partition.
inline void requireNoRowPartition(const nlohmann::json& j, std::initializer_list<const char*> keys, const char* layerName) {
    for (const char* key : keys) {
        if (j.contains(key)) {
            throw std::runtime_error(std::string(layerName) + " dense record names a row partition ('" + key + "').");
        }
    }
}

// A layer that is ragged or dense, all of whose ragged tensors lie on one partition (the one-in, one-out layers, the
// losses, the metrics): "use_ragged", and when ragged the partition's token under "row_partition".
inline void writeUseRaggedAndRowPartition(nlohmann::json& j, const std::optional<RaggedTensor>& onPartition) {
    j["use_ragged"] = onPartition.has_value();
    if (onPartition.has_value()) writeRowPartition(j, "row_partition", onPartition.value());
}

// The token of such a record, or none for a dense record, which must name no partition.
inline std::optional<Tensor> readUseRaggedAndRowPartition(const nlohmann::json& j, Network* network, const char* layerName) {
    if (!j.at("use_ragged").get<bool>()) {
        requireNoRowPartition(j, {"row_partition"}, layerName);
        return std::nullopt;
    }
    return readRowPartition(j.at("row_partition"), network, layerName);
}

// A layer with several partition-bearing parts (FullyConnected's and Embedding's applications, Attention's query and
// key/value sides, RaggedGather's source and indices, RaggedSequenceConcatenate's inputs), which may share partitions:
// each distinct partition once, in first-use order, under "row_partitions". Returns each part's index into that list,
// which the layer writes under its own key(s).
inline std::vector<uint64_t> writeRowPartitionTable(nlohmann::json& j, const std::vector<RaggedTensor>& parts) {
    std::vector<Tensor> tokens;
    nlohmann::json partitions = nlohmann::json::array();
    std::vector<uint64_t> indices;
    for (const RaggedTensor& part : parts) {
        const Tensor token = part.getRowPartitionToken();
        auto found = std::find(tokens.begin(), tokens.end(), token);
        if (found == tokens.end()) {
            partitions.push_back(token.architectureJson());
            tokens.push_back(token);
            found = tokens.end() - 1;
        }
        indices.push_back(static_cast<uint64_t>(found - tokens.begin()));
    }
    j["row_partitions"] = std::move(partitions);
    return indices;
}

// Each part's partition token, from "row_partitions" and the parts' indices in part order. The record must be the
// one writeRowPartitionTable makes: every partition listed once and used, indices in first-use order.
inline std::vector<Tensor> readRowPartitionTable(const nlohmann::json& j,
                                                 const nlohmann::json& indices,
                                                 Network* network,
                                                 const char* layerName) {
    const nlohmann::json& partitions = j.at("row_partitions");
    if (!partitions.is_array() || partitions.empty() || !indices.is_array()) {
        throw std::runtime_error(std::string(layerName) + " row partition table is malformed.");
    }
    std::vector<Tensor> tokens;
    for (const nlohmann::json& record : partitions) {
        const Tensor token = readRowPartition(record, network, layerName);
        if (std::find(tokens.begin(), tokens.end(), token) != tokens.end()) {
            throw std::runtime_error(std::string(layerName) + " lists a row partition twice.");
        }
        tokens.push_back(token);
    }
    std::vector<Tensor> partTokens;
    uint64_t nextNew = 0;
    for (const nlohmann::json& index : indices) {
        const uint64_t k = index.is_number_unsigned() ? index.get<uint64_t>() : std::numeric_limits<uint64_t>::max();
        if (k > nextNew || k >= tokens.size()) {
            throw std::runtime_error(std::string(layerName) + " row partition indices are not in first-use order.");
        }
        if (k == nextNew) ++nextNew;
        partTokens.push_back(tokens[k]);
    }
    if (nextNew != tokens.size()) {
        throw std::runtime_error(std::string(layerName) + " lists a row partition no part uses.");
    }
    return partTokens;
}

// Parts in a list (FullyConnected's and Embedding's applications, RaggedSequenceConcatenate's inputs): part i's index
// under `key`, a list.
inline void writeRowPartitionIndexList(nlohmann::json& j, const char* key, const std::vector<RaggedTensor>& parts) {
    const std::vector<uint64_t> indices = writeRowPartitionTable(j, parts);
    j[key] = indices;
}

inline std::vector<Tensor> readRowPartitionIndexList(const nlohmann::json& j,
                                                     const char* key,
                                                     size_t parts,
                                                     Network* network,
                                                     const char* layerName) {
    const nlohmann::json& indices = j.at(key);
    if (!indices.is_array() || indices.size() != parts) {
        throw std::runtime_error(std::string(layerName) + " needs one row partition index per part under '" + key + "'.");
    }
    return readRowPartitionTable(j, indices, network, layerName);
}

// Named sides, each ragged or dense (Attention's and ScaledDotProductAttention's query and key/value, RaggedGather's
// source and indices): a ragged side's index under its key. Self-attention's two sides name one partition, listed once.
struct RowPartitionSide {
    const char* key;
    std::optional<RaggedTensor> onPartition;  // none for a dense side
};

inline void writeSideRowPartitions(nlohmann::json& j, const std::vector<RowPartitionSide>& sides) {
    std::vector<RaggedTensor> ragged;
    for (const RowPartitionSide& side : sides)
        if (side.onPartition.has_value()) ragged.push_back(side.onPartition.value());
    if (ragged.empty()) return;
    const std::vector<uint64_t> indices = writeRowPartitionTable(j, ragged);
    size_t next = 0;
    for (const RowPartitionSide& side : sides)
        if (side.onPartition.has_value()) j[side.key] = indices[next++];
}

// Each side's token in side order, none for a dense side; `sides` pairs each key with whether that side is ragged.
inline std::vector<std::optional<Tensor>> readSideRowPartitions(const nlohmann::json& j,
                                                                const std::vector<std::pair<const char*, bool>>& sides,
                                                                Network* network,
                                                                const char* layerName) {
    nlohmann::json indices = nlohmann::json::array();
    for (const auto& [key, ragged] : sides) {
        if (ragged) indices.push_back(j.at(key));
        else requireNoRowPartition(j, {key}, layerName);
    }
    std::vector<std::optional<Tensor>> tokens(sides.size());
    if (indices.empty()) {
        requireNoRowPartition(j, {"row_partitions"}, layerName);
        return tokens;
    }
    const std::vector<Tensor> raggedTokens = readRowPartitionTable(j, indices, network, layerName);
    size_t next = 0;
    for (size_t i = 0; i < sides.size(); ++i)
        if (sides[i].second) tokens[i] = raggedTokens[next++];
    return tokens;
}

// An output on a row partition the layer creates (RaggedSequenceSlice, RaggedSequenceConcatenate): its values under
// "feature_output" and its token under "output_row_partition", both the layer's own.
inline void writeNewRowPartitionOutput(nlohmann::json& j, const RaggedTensor& output) {
    j["feature_output"] = output.getValues().architectureJson();
    j["output_row_partition"] = output.getRowPartitionToken().architectureJson();
}

// That output, with the layer's semantic M; neither tensor may be one of `inputs`' tensors.
inline RaggedTensor readNewRowPartitionOutput(const nlohmann::json& j,
                                              uint64_t semanticM,
                                              DataType valuesDType,
                                              DataType offsetsDType,
                                              const std::vector<uint64_t>& trailing,
                                              const std::vector<RaggedTensor>& inputs,
                                              const char* layerName) {
    const Tensor values = readOwnedTensor(j.at("feature_output"), layerName);
    const Tensor token = readOwnedTensor(j.at("output_row_partition"), layerName);
    std::vector<uint64_t> expectedValuesDimensions{semanticM};
    expectedValuesDimensions.insert(expectedValuesDimensions.end(), trailing.begin(), trailing.end());
    bool aliasesAnInput = values.getOriginalId() == token.getOriginalId();
    for (const RaggedTensor& input : inputs) {
        for (const uint64_t id : {input.getValues().getOriginalId(), input.getRowPartitionToken().getOriginalId()})
            aliasesAnInput = aliasesAnInput || values.getOriginalId() == id || token.getOriginalId() == id;
    }
    if (semanticM == 0 || values.getDimensions() != expectedValuesDimensions ||
        token.getDimensions() != std::vector<uint64_t>{1} || values.getDataType() != valuesDType ||
        token.getDataType() != offsetsDType || aliasesAnInput) {
        throw std::runtime_error(std::string(layerName) + " output tensor identity, dtype, or geometry mismatch.");
    }
    return RaggedTensor::logical(values, token, semanticM);
}

// A ragged-only layer with one input and one output on its partition (SegmentedSoftmax, SegmentedLogSoftmax):
// feature_input, feature_output and row_partition.
inline void writeRaggedLayerTensors(nlohmann::json& j, const RaggedTensor& input, const RaggedTensor& output) {
    THOR_THROW_IF_FALSE(output.sharesPartitionWith(input));
    j["feature_input"] = input.getValues().architectureJson();
    j["feature_output"] = output.getValues().architectureJson();
    writeRowPartition(j, "row_partition", input);
}

struct RaggedLayerTensors {
    RaggedTensor input;
    RaggedTensor output;
};

inline RaggedLayerTensors readRaggedLayerTensors(const nlohmann::json& j, Network* network, const char* layerName) {
    const Tensor token = readRowPartition(j.at("row_partition"), network, layerName);
    const RaggedTensor input = readGraphTensorOnRowPartition(j.at("feature_input"), token, network, layerName);
    return {input, readOwnedOutputOnRowPartition(j.at("feature_output"), input, layerName)};
}

// The graph tensors of a layer with one input and one output, which is ragged when the input is: feature_input and
// feature_output, use_ragged, and when ragged the input's row_partition, which the output keeps.
struct OptionallyRaggedLayerTensors {
    Tensor input;
    Tensor output;
    std::optional<RaggedTensor> raggedInput;
    std::optional<RaggedTensor> raggedOutput;
};

inline void writeOptionallyRaggedLayerTensors(nlohmann::json& j,
                                              const Tensor& input,
                                              const Tensor& output,
                                              const std::optional<RaggedTensor>& raggedInput,
                                              const std::optional<RaggedTensor>& raggedOutput) {
    THOR_THROW_IF_FALSE(raggedInput.has_value() == raggedOutput.has_value());
    j["feature_input"] = input.architectureJson();
    j["feature_output"] = output.architectureJson();
    if (raggedInput.has_value()) {
        THOR_THROW_IF_FALSE(raggedInput->getValues() == input && raggedOutput->getValues() == output &&
                            raggedOutput->sharesPartitionWith(raggedInput.value()));
    }
    writeUseRaggedAndRowPartition(j, raggedInput);
}

inline OptionallyRaggedLayerTensors readOptionallyRaggedLayerTensors(const nlohmann::json& j,
                                                                     Network* network,
                                                                     const char* layerName) {
    const Tensor input = readGraphTensor(j.at("feature_input"), network, layerName);
    const std::optional<Tensor> partition = readUseRaggedAndRowPartition(j, network, layerName);
    if (!partition.has_value()) return {input, readOwnedTensor(j.at("feature_output"), layerName), std::nullopt, std::nullopt};
    const RaggedTensor raggedInput = onRowPartition(input, partition.value(), layerName);
    const RaggedTensor raggedOutput = readOwnedOutputOnRowPartition(j.at("feature_output"), raggedInput, layerName);
    return {input, raggedOutput.getValues(), raggedInput, raggedOutput};
}

}  // namespace Thor::SegmentedPrimitiveDetail

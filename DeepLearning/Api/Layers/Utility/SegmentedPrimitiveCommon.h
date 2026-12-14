#pragma once

#include "DeepLearning/Api/DataType.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Api/Network/Network.h"

#include <algorithm>
#include <cstdint>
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

inline constexpr const char* kLayerRaggedReferenceVersion = "1.0.0";

// A layer names each ragged tensor it reads or writes with one record:
//   {layer_ragged_reference_version: "1.0.0", ragged_rank: 1, max_values_per_row: M,
//    values: <values tensor, dims [M, ...features]>, offsets: <row partition token, dims [1]>}
// That is the only form read. On load, the record must equal the reference rebuilt from the
// live graph tensors, so a key, a version, an id, a dtype or a dimension that differs is an error.
inline nlohmann::json architectureJsonForLayerRaggedReference(const RaggedTensor& input) {
    THOR_THROW_IF_FALSE(input.hasMaxValuesPerRow() &&
                        input.getOffsetsDimensions() == std::vector<uint64_t>{1} &&
                        input.getValuesDimensions().front() == input.getMaxValuesPerRow());
    return nlohmann::json{{"layer_ragged_reference_version", kLayerRaggedReferenceVersion},
                          {"ragged_rank", input.getRaggedRank()},
                          {"values", input.getValues().architectureJson()},
                          {"offsets", input.getRowPartitionToken().architectureJson()},
                          {"max_values_per_row", input.getMaxValuesPerRow()}};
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

inline nlohmann::json expectedLayerRaggedReference(const RaggedTensor& live) {
    return nlohmann::json{{"layer_ragged_reference_version", kLayerRaggedReferenceVersion},
                          {"ragged_rank", live.getRaggedRank()},
                          {"values", expectedTensorReference(live.getValues())},
                          {"offsets", expectedTensorReference(live.getRowPartitionToken())},
                          {"max_values_per_row", live.getMaxValuesPerRow()}};
}

inline void requireLayerRaggedReference(const nlohmann::json& serialized, const RaggedTensor& live, const char* layerName) {
    if (serialized != expectedLayerRaggedReference(live)) {
        throw std::runtime_error(std::string(layerName) + " serialized ragged reference does not match its graph tensors.");
    }
}

// The ids a reference names, read before the live tensors can be looked up.
inline const nlohmann::json& layerRaggedReferencePart(const nlohmann::json& reference, const char* part, const char* layerName) {
    if (!reference.is_object() || !reference.contains(part) || !reference.at(part).is_object() ||
        !reference.at(part).contains("id")) {
        throw std::runtime_error(std::string(layerName) + " serialized ragged reference is malformed.");
    }
    return reference.at(part);
}

// Looks up the referenced tensors in the live graph, which is loaded before dependent layers.
inline RaggedTensor reconstructInput(const nlohmann::json& inputJson, Network* network, const char* layerName) {
    Tensor values = network->getApiTensorByOriginalId(
        layerRaggedReferencePart(inputJson, "values", layerName).at("id").get<uint64_t>());
    Tensor offsets = network->getApiTensorByOriginalId(
        layerRaggedReferencePart(inputJson, "offsets", layerName).at("id").get<uint64_t>());
    const auto dimensions = values.getDimensions();
    if (dimensions.empty() || dimensions.front() == 0 || offsets.getDimensions() != std::vector<uint64_t>{1}) {
        throw std::runtime_error(std::string(layerName) +
                                 " requires logical source M and a canonical [1] partition token.");
    }
    RaggedTensor input = RaggedTensor::logical(std::move(values), std::move(offsets), dimensions.front());
    requireLayerRaggedReference(inputJson, input, layerName);
    return input;
}

// Output values that keep the input's row partition. `featureOutputJson` is the layer's own
// output tensor record; `raggedOutputJson` must reference that tensor with the input's partition.
inline Tensor reconstructPreservedOutputValues(const nlohmann::json& featureOutputJson,
                                              const nlohmann::json& raggedOutputJson,
                                              const RaggedTensor& logicalInput,
                                              const char* layerName) {
    Tensor values = Tensor::deserialize(featureOutputJson);
    const auto dimensions = values.getDimensions();
    if (dimensions.empty() || dimensions.front() != logicalInput.getMaxValuesPerRow()) {
        throw std::runtime_error(std::string(layerName) + " serialized logical output M mismatch.");
    }
    requireLayerRaggedReference(raggedOutputJson, logicalInput.withValues(values), layerName);
    return values;
}

// A ragged output that owns its values and keeps `logicalPartition`'s row partition.
inline Tensor reconstructRaggedOutputValues(const nlohmann::json& outputJson,
                                            const RaggedTensor& logicalPartition,
                                            const char* layerName) {
    return reconstructPreservedOutputValues(
        layerRaggedReferencePart(outputJson, "values", layerName), outputJson, logicalPartition, layerName);
}

// Layers such as sequence slice/concatenate create a new logical partition whose M comes from
// the operation. Reconstruct the layer-owned tensors; makeLayer then validates the semantics.
inline RaggedTensor reconstructNewPartitionOutput(const nlohmann::json& outputJson,
                                                  uint64_t semanticM,
                                                  DataType valuesDType,
                                                  DataType offsetsDType,
                                                  const std::vector<uint64_t>& trailing,
                                                  const char* layerName) {
    Tensor values = Tensor::deserialize(layerRaggedReferencePart(outputJson, "values", layerName));
    Tensor partition = Tensor::deserialize(layerRaggedReferencePart(outputJson, "offsets", layerName));
    std::vector<uint64_t> expectedValuesDimensions{semanticM};
    expectedValuesDimensions.insert(expectedValuesDimensions.end(), trailing.begin(), trailing.end());
    if (semanticM == 0 || values.getDimensions() != expectedValuesDimensions ||
        partition.getDimensions() != std::vector<uint64_t>{1} || values.getDataType() != valuesDType ||
        partition.getDataType() != offsetsDType || values.getOriginalId() == partition.getOriginalId()) {
        throw std::runtime_error(std::string(layerName) + " output tensor identity, dtype, or geometry mismatch.");
    }
    RaggedTensor output = RaggedTensor::logical(std::move(values), std::move(partition), semanticM);
    requireLayerRaggedReference(outputJson, output, layerName);
    return output;
}

// The graph tensors of a layer with one input and one output, which is ragged when the input is. The record writes
// them as feature_input / feature_output and, when ragged (use_ragged), also as ragged_feature_input /
// ragged_feature_output on the input's row partition. The two names of each tensor must agree.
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
    j["use_ragged"] = raggedInput.has_value();
    if (raggedInput.has_value()) {
        THOR_THROW_IF_FALSE(raggedInput->getValues() == input && raggedOutput->getValues() == output);
        j["ragged_feature_input"] = architectureJsonForLayerRaggedReference(raggedInput.value());
        j["ragged_feature_output"] = architectureJsonForLayerRaggedReference(raggedOutput.value());
    }
}

inline OptionallyRaggedLayerTensors readOptionallyRaggedLayerTensors(const nlohmann::json& j,
                                                                     Network* network,
                                                                     const char* layerName) {
    if (j.at("use_ragged").get<bool>()) {
        RaggedTensor input = reconstructInput(j.at("ragged_feature_input"), network, layerName);
        requireTensorReference(j.at("feature_input"), input.getValues(), layerName);
        Tensor output = reconstructPreservedOutputValues(j.at("feature_output"), j.at("ragged_feature_output"), input,
                                                         layerName);
        return {input.getValues(), output, input, input.withValues(output)};
    }
    if (j.contains("ragged_feature_input") || j.contains("ragged_feature_output")) {
        throw std::runtime_error(std::string(layerName) + " dense record has ragged references.");
    }
    Tensor input = network->getApiTensorByOriginalId(j.at("feature_input").at("id").get<uint64_t>());
    requireTensorReference(j.at("feature_input"), input, layerName);
    return {input, Tensor::deserialize(j.at("feature_output")), std::nullopt, std::nullopt};
}

}  // namespace Thor::SegmentedPrimitiveDetail

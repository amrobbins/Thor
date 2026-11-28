#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Diagnostics/TrainingDiagnostics.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"

#include "DeepLearning/Implementation/Layers/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TarFile/TarReader.h"

#include <utility>
#include <exception>
#include <stdexcept>
#include <set>
#include <iterator>
#include <limits>
#include <filesystem>
#include <optional>
#include <system_error>
#if THOR_ENABLE_BATCH_SUBMISSION_TIMING
#include <chrono>
#endif
#include <unordered_map>
#include <tuple>

using namespace std;
using json = nlohmann::json;

namespace Thor {

namespace {

#if THOR_ENABLE_BATCH_SUBMISSION_TIMING
using BatchTimingClock = std::chrono::high_resolution_clock;
using BatchTimingTimePoint = BatchTimingClock::time_point;

BatchTimingTimePoint timingNow(const ThorImplementation::BatchSubmissionTiming* submitTiming) {
    return submitTiming == nullptr ? BatchTimingTimePoint{} : BatchTimingClock::now();
}

uint64_t elapsedMicros(BatchTimingTimePoint start, BatchTimingTimePoint finish) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(finish - start).count());
}
#else
struct BatchTimingTimePoint {};

constexpr BatchTimingTimePoint timingNow(const ThorImplementation::BatchSubmissionTiming*) {
    return {};
}

constexpr uint64_t elapsedMicros(BatchTimingTimePoint, BatchTimingTimePoint) {
    return 0;
}
#endif

ThorImplementation::Tensor materializeLogicalRaggedOffsets(
    const ThorImplementation::TensorPlacement& placement,
    const ThorImplementation::RowPartitionDescriptor& descriptor,
    const std::vector<uint64_t>& hostOffsets) {
    THOR_THROW_IF_FALSE(hostOffsets.size() == descriptor.getBatchSize() + 1);

    const ThorImplementation::TensorPlacement cpuPlacement(
        ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::Tensor hostTensor(cpuPlacement, descriptor.getOffsetsDescriptor());
    if (descriptor.getOffsetsDataType() == ThorImplementation::DataType::UINT32) {
        uint32_t* raw = hostTensor.getMemPtr<uint32_t>();
        for (uint64_t i = 0; i < hostOffsets.size(); ++i) {
            THOR_THROW_IF_FALSE(hostOffsets[i] <= std::numeric_limits<uint32_t>::max());
            raw[i] = static_cast<uint32_t>(hostOffsets[i]);
        }
    } else {
        THOR_THROW_IF_FALSE(descriptor.getOffsetsDataType() == ThorImplementation::DataType::UINT64);
        uint64_t* raw = hostTensor.getMemPtr<uint64_t>();
        for (uint64_t i = 0; i < hostOffsets.size(); ++i) raw[i] = hostOffsets[i];
    }

    if (placement == cpuPlacement) return hostTensor;

    ThorImplementation::Tensor placedTensor(placement, descriptor.getOffsetsDescriptor());
    Stream uploadStream(placement);
    placedTensor.copyFromAsync(hostTensor, uploadStream);
    uploadStream.synchronize();
    return placedTensor;
}


std::shared_ptr<ThorImplementation::PhysicalParameter> getPhysicalParameter(ThorImplementation::StampedNetwork& stampedNetwork,
                                                                            const ParameterReference& parameterReference) {
    std::shared_ptr<ThorImplementation::Layer> physicalLayer =
        stampedNetwork.getPhysicalLayerFromApiLayer(parameterReference.getParameterizableId());
    if (physicalLayer == nullptr) {
        throw std::runtime_error("Could not find physical layer for api layer id " +
                                 std::to_string(parameterReference.getParameterizableId()) +
                                 " while copying placed-network training state.");
    }

    std::shared_ptr<ThorImplementation::Parameterizable> physicalParameterizable =
        std::dynamic_pointer_cast<ThorImplementation::Parameterizable>(physicalLayer);
    if (physicalParameterizable == nullptr) {
        throw std::runtime_error("Physical layer for api layer id " +
                                 std::to_string(parameterReference.getParameterizableId()) +
                                 " is not parameterizable while copying placed-network training state.");
    }

    return physicalParameterizable->getParameter(parameterReference.getParameterName());
}

void copyTensorState(ThorImplementation::Tensor destination, ThorImplementation::Tensor source, Stream& stream, const std::string& description) {
    if (destination.getDescriptor() != source.getDescriptor()) {
        throw std::runtime_error("Cannot copy placed-network training state for " + description +
                                 ": source and destination tensor descriptors differ.");
    }
    destination.copyFromAsync(source, stream);
}

void copyOptimizerState(ThorImplementation::Optimizer& destination, ThorImplementation::Optimizer& source, Stream& stream, const std::string& description) {
    if (!destination.isCompiled() || !source.isCompiled()) {
        return;
    }

    const std::vector<std::string> parameterNames = destination.getOptimizerParameterNames();
    for (const std::string& parameterName : parameterNames) {
        ThorImplementation::Tensor destinationTensor = destination.getOptimizerParameterTensor(parameterName);
        ThorImplementation::Tensor sourceTensor = source.getOptimizerParameterTensor(parameterName);
        copyTensorState(destinationTensor, sourceTensor, stream, description + " optimizer parameter '" + parameterName + "'");
    }

    destination.restoreHyperParameters(source.getAllHyperParameters());
}

std::optional<std::string> stateMatchKeyForParameter(Network& network, const ParameterReference& reference) {
    const std::optional<std::string> cloneKey = network.getCloneSourceKeyForLayerId(reference.getParameterizableId());
    if (!cloneKey.has_value() || cloneKey->empty()) {
        return std::nullopt;
    }

    return cloneKey.value() + ":" + reference.getParameterName();
}

size_t sameNetworkLayerIndexForParameter(Network& network, const ParameterReference& reference) {
    for (size_t layerIndex = 0; layerIndex < network.getNumLayers(); ++layerIndex) {
        const std::shared_ptr<Layer> layer = network.getLayer(static_cast<uint32_t>(layerIndex));
        if (layer != nullptr && layer->getId() == reference.getParameterizableId()) {
            return layerIndex;
        }
    }

    throw std::runtime_error(
        "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: destination parameter '" +
        reference.getParameterName() + "' refers to API layer id " +
        std::to_string(reference.getParameterizableId()) + " which is not present in the destination network.");
}

std::string sameNetworkStateKeyForParameter(Network& network, const ParameterReference& reference) {
    return "layer_index_" + std::to_string(sameNetworkLayerIndexForParameter(network, reference)) + ":" +
           reference.getParameterName();
}

std::string sameNetworkStateKeyForSerializedParameter(size_t layerIndex, const std::string& parameterName) {
    return "layer_index_" + std::to_string(layerIndex) + ":" + parameterName;
}


bool hasArchiveShard0(const std::filesystem::path& directory, const std::string& archiveName) {
    return std::filesystem::exists(directory / (archiveName + ".thor.tar")) ||
           std::filesystem::exists(directory / (archiveName + ".000000.thor.tar"));
}

struct PlacedNetworkArchiveSelection {
    std::string archiveName;
    std::string modelJsonFileName;
};

PlacedNetworkArchiveSelection selectArchiveForPlacedStateLoad(const std::filesystem::path& directory,
                                                              const std::string& archiveName) {
    if (archiveName.empty()) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact requires a non-empty artifact network name.");
    }

    std::error_code errorCode;
    if (!std::filesystem::exists(directory, errorCode)) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: directory does not exist: " + directory.string());
    }
    if (errorCode) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: failed to inspect directory '" +
                                 directory.string() + "': " + errorCode.message());
    }
    if (!std::filesystem::is_directory(directory, errorCode)) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: expected a directory containing archive '" +
                                 archiveName + ".thor.tar', got: " + directory.string());
    }
    if (errorCode) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: failed to inspect directory '" +
                                 directory.string() + "': " + errorCode.message());
    }
    if (!hasArchiveShard0(directory, archiveName)) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: expected archive '" + archiveName +
                                 ".thor.tar' or sharded archive '" + archiveName + ".000000.thor.tar' in directory " +
                                 directory.string() + ".");
    }

    const std::string modelJsonFileName = archiveName + ".thor.json";
    auto reader = std::make_shared<thor_file::TarReader>(archiveName, directory);
    if (!reader->containsFile(modelJsonFileName)) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: archive '" + archiveName + "' in " +
                                 directory.string() + " is missing expected model file '" + modelJsonFileName + "'.");
    }

    return {archiveName, modelJsonFileName};
}

json readModelJsonFromArchive(thor_file::TarReader& archiveReader, const std::string& modelJsonFileName) {
    const uint32_t modelJsonNumBytes = static_cast<uint32_t>(archiveReader.getFileSize(modelJsonFileName));
    ThorImplementation::TensorPlacement cpuPlacement(ThorImplementation::TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor descriptor(ThorImplementation::DataType::UINT8, {modelJsonNumBytes});
    ThorImplementation::Tensor jsonTensor(cpuPlacement, descriptor);
    archiveReader.registerReadRequest(modelJsonFileName, jsonTensor);
    archiveReader.executeReadRequests();

    const char* jsonBytes = jsonTensor.getMemPtr<char>();
    return json::parse(jsonBytes, jsonBytes + modelJsonNumBytes);
}

struct ArchiveParameterState {
    std::string storageFile;
    json optimizerJson;
    std::string description;
    std::string layerType;
    std::string layerVersion;
};

std::unordered_map<size_t, std::string> cloneSourceKeyByLayerIndex(const json& modelJson) {
    std::unordered_map<size_t, std::string> result;
    if (!modelJson.contains("clone_source_keys")) {
        throw std::runtime_error(
            "PlacedNetwork::loadMatchingTrainingStateFromArtifact: artifact is missing clone_source_keys; "
            "phase handoff requires exact clone-source identity and will not fall back to positional matching.");
    }

    const json& cloneSourceKeys = modelJson.at("clone_source_keys");
    if (!cloneSourceKeys.is_array()) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: clone_source_keys must be an array.");
    }
    for (const json& entry : cloneSourceKeys) {
        const size_t layerIndex = entry.at("layer_index").get<size_t>();
        const std::string key = entry.at("key").get<std::string>();
        if (!key.empty()) {
            result[layerIndex] = key;
        }
    }
    return result;
}

std::optional<std::string> stateMatchKeyForSerializedParameter(size_t layerIndex,
                                                               const std::unordered_map<size_t, std::string>& cloneKeys,
                                                               const std::string& parameterName) {
    auto cloneIt = cloneKeys.find(layerIndex);
    if (cloneIt == cloneKeys.end() || cloneIt->second.empty()) {
        return std::nullopt;
    }

    return cloneIt->second + ":" + parameterName;
}

std::unordered_map<std::string, ArchiveParameterState> archiveParameterStateByKey(const json& modelJson) {
    const json& layers = modelJson.at("layers");
    if (!layers.is_array()) {
        throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: model layers must be an array.");
    }

    const std::unordered_map<size_t, std::string> cloneKeys = cloneSourceKeyByLayerIndex(modelJson);
    std::unordered_map<std::string, ArchiveParameterState> result;
    for (size_t layerIndex = 0; layerIndex < layers.size(); ++layerIndex) {
        const json& layerJson = layers[layerIndex];
        if (!layerJson.contains("parameters")) {
            continue;
        }
        const json& parametersJson = layerJson.at("parameters");
        if (!parametersJson.is_object()) {
            throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: layer parameters must be an object.");
        }

        for (const auto& [parameterName, parameterJson] : parametersJson.items()) {
            const char* storageFileKey = nullptr;
            if (parameterJson.contains("storage_file")) {
                storageFileKey = "storage_file";
            } else if (parameterJson.contains("parameter_storage")) {
                storageFileKey = "parameter_storage";
            }
            if (storageFileKey == nullptr) {
                continue;
            }

            ArchiveParameterState state;
            state.storageFile = parameterJson.at(storageFileKey).get<std::string>();
            if (parameterJson.contains("optimizer_override")) {
                state.optimizerJson = parameterJson.at("optimizer_override");
            } else if (parameterJson.contains("optimizer")) {
                state.optimizerJson = parameterJson.at("optimizer");
            }
            state.description = "artifact layer " + std::to_string(layerIndex) + " parameter '" + parameterName + "'";

            const std::optional<std::string> key = stateMatchKeyForSerializedParameter(layerIndex, cloneKeys, parameterName);
            if (!key.has_value()) {
                continue;
            }
            auto insertResult = result.emplace(key.value(), state);
            if (!insertResult.second) {
                throw std::runtime_error("PlacedNetwork::loadMatchingTrainingStateFromArtifact: duplicate clone-source parameter key '" +
                                         key.value() + "' in serialized artifact.");
            }
        }
    }
    return result;
}

std::unordered_map<std::string, ArchiveParameterState> archiveParameterStateBySameNetworkKey(const json& modelJson) {
    const json& layers = modelJson.at("layers");
    if (!layers.is_array()) {
        throw std::runtime_error("PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: model layers must be an array.");
    }

    std::unordered_map<std::string, ArchiveParameterState> result;
    for (size_t layerIndex = 0; layerIndex < layers.size(); ++layerIndex) {
        const json& layerJson = layers[layerIndex];
        if (!layerJson.contains("parameters")) {
            continue;
        }
        const json& parametersJson = layerJson.at("parameters");
        if (!parametersJson.is_object()) {
            throw std::runtime_error("PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: layer parameters must be an object.");
        }

        for (const auto& [parameterName, parameterJson] : parametersJson.items()) {
            const char* storageFileKey = nullptr;
            if (parameterJson.contains("storage_file")) {
                storageFileKey = "storage_file";
            } else if (parameterJson.contains("parameter_storage")) {
                storageFileKey = "parameter_storage";
            }
            if (storageFileKey == nullptr) {
                continue;
            }

            const std::string key = sameNetworkStateKeyForSerializedParameter(layerIndex, parameterName);

            ArchiveParameterState state;
            state.storageFile = parameterJson.at(storageFileKey).get<std::string>();
            if (parameterJson.contains("optimizer_override")) {
                state.optimizerJson = parameterJson.at("optimizer_override");
            } else if (parameterJson.contains("optimizer")) {
                state.optimizerJson = parameterJson.at("optimizer");
            }
            state.description = "artifact layer " + std::to_string(layerIndex) + " parameter '" + parameterName + "'";
            if (layerJson.contains("layer_type") && layerJson.at("layer_type").is_string()) {
                state.layerType = layerJson.at("layer_type").get<std::string>();
            }
            if (layerJson.contains("version") && layerJson.at("version").is_string()) {
                state.layerVersion = layerJson.at("version").get<std::string>();
            }

            auto insertResult = result.emplace(key, state);
            if (!insertResult.second) {
                throw std::runtime_error(
                    "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: duplicate stable layer-position parameter key '" +
                    key + "' in serialized artifact.");
            }
        }
    }
    return result;
}

void registerArchiveTensorReadWithSizeCheck(thor_file::TarReader& archiveReader,
                                            const std::string& fileName,
                                            ThorImplementation::Tensor destination,
                                            const std::string& description) {
    if (fileName.empty()) {
        throw std::runtime_error("Cannot load " + description + " from an empty artifact file name.");
    }
    const uint64_t archiveBytes = archiveReader.getFileSize(fileName);
    const uint64_t destinationBytes = destination.getArraySizeInBytes();
    if (archiveBytes != destinationBytes) {
        throw std::runtime_error("Cannot load " + description + " from artifact file '" + fileName +
                                 "': archive tensor byte size " + std::to_string(archiveBytes) +
                                 " does not match destination tensor byte size " + std::to_string(destinationBytes) + ".");
    }
    archiveReader.registerReadRequest(fileName, destination);
}

std::optional<std::string> optimizerStateFileForParameter(const json& optimizerJson, const std::string& parameterName) {
    if (!optimizerJson.is_object()) {
        return std::nullopt;
    }

    const std::string exactKey = parameterName + "_tensor";
    if (optimizerJson.contains(exactKey) && optimizerJson.at(exactKey).is_string()) {
        return optimizerJson.at(exactKey).get<std::string>();
    }

    // Muon may serialize the selected fallback optimizer state as a nested optimizer.
    static const std::vector<std::string> nestedOptimizerKeys = {"fallback_optimizer_state", "fallback_optimizer"};
    for (const std::string& nestedKey : nestedOptimizerKeys) {
        if (!optimizerJson.contains(nestedKey)) {
            continue;
        }
        std::optional<std::string> nestedFile = optimizerStateFileForParameter(optimizerJson.at(nestedKey), parameterName);
        if (nestedFile.has_value()) {
            return nestedFile;
        }
    }

    return std::nullopt;
}


std::unordered_map<std::string, float> optimizerHyperParametersFromJson(const json& optimizerJson) {
    std::unordered_map<std::string, float> result;
    if (!optimizerJson.is_object()) {
        return result;
    }

    const auto readNumber = [&](const std::string& key) {
        if (!optimizerJson.contains(key)) {
            return;
        }
        const json& value = optimizerJson.at(key);
        if (value.is_number_float() || value.is_number_integer() || value.is_number_unsigned()) {
            result[key] = value.get<float>();
        } else if (value.is_boolean()) {
            result[key] = value.get<bool>() ? 1.0f : 0.0f;
        }
    };

    // Only restore true runtime state. Static architecture/config hyperparameters
    // are captured when the optimizer expression is compiled and must continue to
    // come from the destination API optimizer.
    readNumber("t");
    readNumber("state_round_step");
    readNumber("epoch");
    readNumber("currentBatch");
    readNumber("current_batch");
    readNumber("currentLearningRate");
    readNumber("current_learning_rate");

    const auto alias = [&](const std::string& serializedName, const std::string& runtimeName) {
        auto it = result.find(serializedName);
        if (it != result.end() && result.find(runtimeName) == result.end()) {
            result[runtimeName] = it->second;
        }
    };
    alias("current_learning_rate", "currentLearningRate");
    alias("current_batch", "currentBatch");
    alias("state_round_step", "stateRoundStep");

    for (const std::string& nestedKey : {std::string("fallback_optimizer_state"), std::string("fallback_optimizer")}) {
        if (!optimizerJson.contains(nestedKey)) {
            continue;
        }
        std::unordered_map<std::string, float> nested = optimizerHyperParametersFromJson(optimizerJson.at(nestedKey));
        for (const auto& [key, value] : nested) {
            result.emplace(key, value);
        }
    }

    return result;
}

// An optimizer state tensor the artifact holds in another dtype than the destination stores it in: read into `staged`
// (the artifact's dtype), then converted into `destination` once the reads are done.
struct StagedOptimizerStateRead {
    ThorImplementation::Tensor staged;
    ThorImplementation::Tensor destination;
    Stream stream;
};

// The dtype a saved optimizer recorded for a state ("<name>_dtype" beside its "<name>_tensor", written since 1670),
// found where optimizerStateFileForParameter finds the file (Muon may nest its fallback's state).
std::optional<ThorImplementation::DataType> recordedOptimizerStateDataType(const json& optimizerJson, const std::string& parameterName) {
    if (!optimizerJson.is_object()) {
        return std::nullopt;
    }
    const std::string fileKey = parameterName + "_tensor";
    if (optimizerJson.contains(fileKey) && optimizerJson.at(fileKey).is_string()) {
        const std::string dataTypeKey = parameterName + "_dtype";
        if (optimizerJson.contains(dataTypeKey) && optimizerJson.at(dataTypeKey).is_string()) {
            return Thor::Optimizer::stateDataTypeFromName(optimizerJson.at(dataTypeKey).get<std::string>());
        }
        return std::nullopt;
    }
    for (const std::string& nestedKey : {std::string("fallback_optimizer_state"), std::string("fallback_optimizer")}) {
        if (optimizerJson.contains(nestedKey) && optimizerStateFileForParameter(optimizerJson.at(nestedKey), parameterName).has_value()) {
            return recordedOptimizerStateDataType(optimizerJson.at(nestedKey), parameterName);
        }
    }
    return std::nullopt;
}

// The dtype an artifact holds an optimizer state in, when it is not the dtype the destination stores it in (the state
// is then read into a staged tensor of the artifact's dtype and converted after the reads; to a narrower dtype it is
// rounded to nearest, once). Recorded in the artifact since 1670. Before that a tensor file had no dtype of its own,
// and every optimizer's state was FP32 but Adam's, which could be BF16: so without a record the dtype is told by the
// file's size, FP32 or BF16 when the file is exactly that size of the destination's elements. Otherwise nullopt, and
// the read meets the size check.
std::optional<ThorImplementation::DataType> artifactOptimizerStateDataTypeToConvert(thor_file::TarReader& archiveReader,
                                                                                   const json& sourceOptimizerJson,
                                                                                   const std::string& parameterName,
                                                                                   const std::string& fileName,
                                                                                   const ThorImplementation::Tensor& destination) {
    const ThorImplementation::DataType destinationDataType = destination.getDataType();
    const std::optional<ThorImplementation::DataType> recorded = recordedOptimizerStateDataType(sourceOptimizerJson, parameterName);
    if (recorded.has_value()) {
        if (recorded.value() == destinationDataType) {
            return std::nullopt;
        }
        return recorded;
    }

    const uint64_t archiveBytes = archiveReader.getFileSize(fileName);
    const uint64_t numElements = destination.getTotalNumElements();
    if (archiveBytes == ThorImplementation::TensorDescriptor::getArraySizeInBytes(numElements, destinationDataType)) {
        return std::nullopt;
    }
    for (ThorImplementation::DataType legacy : {ThorImplementation::DataType::FP32, ThorImplementation::DataType::BF16}) {
        if (legacy != destinationDataType &&
            archiveBytes == ThorImplementation::TensorDescriptor::getArraySizeInBytes(numElements, legacy)) {
            return legacy;
        }
    }
    return std::nullopt;
}

void finishStagedOptimizerStateReads(std::vector<StagedOptimizerStateRead>& stagedReads) {
    for (StagedOptimizerStateRead& read : stagedReads) {
        read.destination.copyFromAsync(read.staged, read.stream);
    }
    // The staged tensors go out of scope with the vector: their conversions must be done first.
    for (StagedOptimizerStateRead& read : stagedReads) {
        read.stream.synchronize();
    }
    stagedReads.clear();
}

void registerOptimizerStateReadRequests(thor_file::TarReader& archiveReader,
                                        const json& sourceOptimizerJson,
                                        ThorImplementation::Optimizer& destinationOptimizer,
                                        const std::string& description,
                                        std::vector<StagedOptimizerStateRead>& stagedReads) {
    if (!sourceOptimizerJson.is_object() || !destinationOptimizer.isCompiled()) {
        return;
    }

    destinationOptimizer.restoreHyperParameters(optimizerHyperParametersFromJson(sourceOptimizerJson));

    for (const std::string& parameterName : destinationOptimizer.getOptimizerParameterNames()) {
        if (parameterName == "weights") {
            continue;
        }

        const std::optional<std::string> maybeFile = optimizerStateFileForParameter(sourceOptimizerJson, parameterName);
        if (!maybeFile.has_value()) {
            continue;
        }
        if (!archiveReader.containsFile(maybeFile.value())) {
            throw std::runtime_error("Cannot load " + description + " optimizer parameter '" + parameterName +
                                     "': artifact is missing file '" + maybeFile.value() + "'.");
        }

        ThorImplementation::Tensor destinationTensor = destinationOptimizer.getOptimizerParameterTensor(parameterName);
        const std::optional<ThorImplementation::DataType> artifactDataType = artifactOptimizerStateDataTypeToConvert(
            archiveReader, sourceOptimizerJson, parameterName, maybeFile.value(), destinationTensor);
        if (artifactDataType.has_value()) {
            ThorImplementation::Tensor staged(
                destinationTensor.getPlacement(),
                ThorImplementation::TensorDescriptor(artifactDataType.value(), destinationTensor.getDimensions()));
            registerArchiveTensorReadWithSizeCheck(archiveReader,
                                                   maybeFile.value(),
                                                   staged,
                                                   description + " optimizer parameter '" + parameterName + "'");
            stagedReads.push_back({staged, destinationTensor, destinationOptimizer.getGradientUpdateStream()});
            continue;
        }
        registerArchiveTensorReadWithSizeCheck(archiveReader,
                                               maybeFile.value(),
                                               destinationTensor,
                                               description + " optimizer parameter '" + parameterName + "'");
    }
}

}  // namespace

std::vector<ThorImplementation::PartialBatchIncompatibility>
PlacedNetwork::getPartialBatchIncompatibilities() {
    std::map<std::tuple<uint64_t, std::string, std::string>,
             ThorImplementation::PartialBatchIncompatibility> unique;
    for (ThorImplementation::StampedNetwork& stamp : stampedNetworks) {
        for (const ThorImplementation::PartialBatchIncompatibility& incompatibility :
             stamp.getPartialBatchIncompatibilities()) {
            unique.emplace(
                std::make_tuple(
                    incompatibility.layerId,
                    incompatibility.layerType,
                    incompatibility.layerName),
                incompatibility);
        }
    }
    std::vector<ThorImplementation::PartialBatchIncompatibility> result;
    result.reserve(unique.size());
    for (const auto& [key, incompatibility] : unique) {
        (void)key;
        result.push_back(incompatibility);
    }
    return result;
}

PlacedNetwork::~PlacedNetwork() {
    for (uint32_t i = 0; i < stampedNetworks.size(); ++i) {
        // Calls parentCleanup then cleanUp then clears all the shared pointers:
        stampedNetworks[i].clearNoThrow();
    }
    stampedNetworks.clear();

    // Notify the startup coordinator only after all placement-owned GPU tensors
    // have actually been destroyed. A waiting model may retry immediately after
    // this reset returns.
    deviceModelResidencyLease.reset();
}

std::vector<Event> PlacedNetwork::getSynchronizeEvents() const {
    std::vector<Event> events;
    for (const ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        std::vector<Event> stampEvents = stampedNetwork.getSynchronizeEvents();
        events.insert(events.end(),
                      std::make_move_iterator(stampEvents.begin()),
                      std::make_move_iterator(stampEvents.end()));
    }
    return events;
}

void PlacedNetwork::synchronize() const {
    std::vector<Event> events = getSynchronizeEvents();
    for (Event& event : events) {
        event.synchronize();
    }
}

void PlacedNetwork::setTrainingDropoutEnabled(bool enabled) {
    // The physical layers record the execution choice used by each forward so
    // matching backward plans remain exact. Drain existing work before changing
    // the mode used by subsequent submissions.
    synchronize();
    for (ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        stampedNetwork.setTrainingDropoutEnabled(enabled);
    }
}

bool PlacedNetwork::isTrainingDropoutEnabled() const {
    for (const ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        if (!stampedNetwork.isTrainingDropoutEnabled()) {
            return false;
        }
    }
    return true;
}

uint32_t PlacedNetwork::getNumTrainingDropoutControllableLayers() const {
    if (stampedNetworks.empty()) {
        return 0;
    }
    const uint32_t count = stampedNetworks.front().getNumTrainingDropoutControllableLayers();
    for (const ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        THOR_THROW_IF_FALSE(stampedNetwork.getNumTrainingDropoutControllableLayers() == count);
    }
    return count;
}

void PlacedNetwork::releaseGpuResources() {
    if (stampedNetworks.empty()) {
        // A second release is a no-op. Resetting an already-empty lease also
        // makes partially constructed/test placements deterministic.
        deviceModelResidencyLease.reset();
        return;
    }

    // Do not use cudaDeviceSynchronize here. Every physical layer exposes the
    // streams/events owned by this placement, so unrelated models on the same
    // device can continue running while this placement drains.
    synchronize();

    std::exception_ptr firstCleanupFailure;
    for (ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        try {
            stampedNetwork.clear();
        } catch (...) {
            if (firstCleanupFailure == nullptr) {
                firstCleanupFailure = std::current_exception();
            }
        }
    }
    stampedNetworks.clear();

    // Wake a capacity waiter only after every placement-owned stamp has been
    // torn down. This is independent of the PlacedNetwork shared_ptr count.
    deviceModelResidencyLease.reset();

    if (firstCleanupFailure != nullptr) {
        std::rethrow_exception(firstCleanupFailure);
    }
}

void PlacedNetwork::synchronizeDevices() const {
    std::set<uint32_t> gpuNums;
    for (const ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        gpuNums.insert(stampedNetwork.getGpuNum());
    }
    for (uint32_t gpuNum : gpuNums) {
        Stream::deviceSynchronize(static_cast<int>(gpuNum));
    }
}

void PlacedNetwork::save(const std::string &directory, bool overwrite, bool saveOptimizerState) {
    network.save(stampedNetworks, directory, overwrite, saveOptimizerState);
}

std::map<std::string, ThorImplementation::Tensor> PlacedNetwork::infer(std::map<std::string, ThorImplementation::Tensor> batchInputs,
                                                                       uint64_t stampIndex) {
    if (!network.getExternalRaggedNetworkOutputs().empty()) {
        throw std::logic_error(
            "PlacedNetwork::infer returns only dense Tensor outputs; this network has RaggedNetworkOutput values. Use inferLogical().");
    }
    std::map<std::string, ThorImplementation::Tensor> batchOutputs;
    std::map<std::string, Event> outputReadyEvents;
    Event done = submitBatch(stampIndex, std::move(batchInputs), batchOutputs, outputReadyEvents, true);
    done.synchronize();
    return batchOutputs;
}

std::map<std::string, ThorImplementation::Tensor> PlacedNetwork::infer(const Batch& batchInputs, uint64_t stampIndex) {
    if (!network.getExternalRaggedNetworkOutputs().empty()) {
        throw std::logic_error(
            "PlacedNetwork::infer returns only dense Tensor outputs; this network has RaggedNetworkOutput values. Use inferLogical().");
    }
    std::map<std::string, ThorImplementation::Tensor> batchOutputs;
    std::map<std::string, Event> outputReadyEvents;
    Event done = submitBatch(stampIndex, batchInputs, batchOutputs, outputReadyEvents, true);
    done.synchronize();
    return batchOutputs;
}

std::map<std::string, InferenceOutputValue> PlacedNetwork::inferLogical(const Batch& batchInputs, uint64_t stampIndex) {
    std::map<std::string, ThorImplementation::Tensor> physicalOutputs;
    std::map<std::string, Event> outputReadyEvents;
    Event done = submitBatch(stampIndex, batchInputs, physicalOutputs, outputReadyEvents, true);
    done.synchronize();

    std::map<std::string, InferenceOutputValue> logicalOutputs;

    // Inference placement may prune training-only outputs whose upstream inputs are
    // unavailable (for example a loss driven by labels).  The physical outputs
    // returned by the stamped network are therefore the authoritative set of live
    // outputs for this placement; the original Network's external declarations may
    // contain outputs that were intentionally pruned.
    const std::vector<RaggedNetworkOutputReference> raggedOutputs = network.getExternalRaggedNetworkOutputs();
    std::set<std::string> raggedComponentNames;
    for (const RaggedNetworkOutputReference& output : raggedOutputs) {
        raggedComponentNames.insert(output.valuesOutputName);
    }
    // Pre-RP7 archives may still contain the old hidden offsets NetworkOutput.
    // Keep it out of the logical result without advertising it through the new
    // public RaggedNetworkOutputReference surface.
    for (const auto& [name, record] : network.raggedNetworkOutputs) {
        (void)name;
        if (record.legacyOffsetsOutputName.has_value()) {
            raggedComponentNames.insert(record.legacyOffsetsOutputName.value());
        }
    }

    for (const auto& [name, tensor] : physicalOutputs) {
        if (raggedComponentNames.contains(name)) {
            continue;
        }
        if (!logicalOutputs.emplace(name, tensor).second) {
            throw std::runtime_error("PlacedNetwork::inferLogical found duplicate logical output name '" + name + "'.");
        }
    }

    for (const RaggedNetworkOutputReference& output : raggedOutputs) {
        auto valuesIt = physicalOutputs.find(output.valuesOutputName);
        if (valuesIt == physicalOutputs.end()) {
            // Inference placement may prune training-only logical outputs.
            continue;
        }
        if (logicalOutputs.contains(output.name)) {
            throw std::runtime_error("PlacedNetwork::inferLogical found duplicate logical output name '" + output.name + "'.");
        }
        const auto bindingIt = stampedNetworks.at(stampIndex).raggedOutputByValuesOutputName.find(output.valuesOutputName);
        THOR_THROW_IF_FALSE(bindingIt != stampedNetworks.at(stampIndex).raggedOutputByValuesOutputName.end());
        const ThorImplementation::RowPartitionDescriptor rowDescriptor = bindingIt->second.descriptor;
        ThorImplementation::Tensor partitionCarrier = valuesIt->second;
        if (!ThorImplementation::RowPartitionRuntime::hasPublishedHostState(partitionCarrier)) {
            auto recordIt = network.raggedNetworkOutputs.find(output.name);
            if (recordIt != network.raggedNetworkOutputs.end() &&
                recordIt->second.legacyOffsetsOutputName.has_value()) {
                auto legacyOffsetsIt = physicalOutputs.find(recordIt->second.legacyOffsetsOutputName.value());
                if (legacyOffsetsIt != physicalOutputs.end() &&
                    ThorImplementation::RowPartitionRuntime::hasPublishedHostState(legacyOffsetsIt->second)) {
                    partitionCarrier = legacyOffsetsIt->second;
                }
            }
        }
        if (!ThorImplementation::RowPartitionRuntime::hasPublishedHostState(partitionCarrier)) {
            throw std::runtime_error(
                "PlacedNetwork::inferLogical ragged output has no authoritative host row partition bound for this batch.");
        }
        ThorImplementation::RowPartitionRuntime semanticPartition =
            ThorImplementation::RowPartitionRuntime::fromHostStateCarrier(partitionCarrier, rowDescriptor);
        const std::vector<uint64_t> hostOffsets = semanticPartition.requireHostOffsets();

        // The graph no longer has an offsets NetworkOutput, but the public runtime
        // RaggedTensor compatibility surface still exposes .offsets. Materialize
        // that view from already-authoritative host state (CPU fill / optional H2D),
        // never by reading structural bytes back from the device.
        ThorImplementation::Tensor logicalOffsets = materializeLogicalRaggedOffsets(
            valuesIt->second.getPlacement(), rowDescriptor, hostOffsets);
        ThorImplementation::RowPartitionRuntime rowPartition =
            ThorImplementation::RowPartitionRuntime::fromOffsetsAndHostState(
                logicalOffsets, rowDescriptor, semanticPartition.getRowPartitionId(), hostOffsets);
        logicalOutputs.emplace(output.name, ThorImplementation::RaggedTensor(valuesIt->second, rowPartition));
    }

    return logicalOutputs;
}

Event PlacedNetwork::submitBatch(uint64_t stampIndex,
                                 std::map<std::string, ThorImplementation::Tensor> batchInputs,
                                 std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                                 std::map<std::string, Event>& outputReadyEvents,
                                 bool isInferenceOnly,
                                 Event* reusableProcessingFinishedEvent,
                                 bool waitForOutputsOnProcessingStream,
                                 ThorImplementation::BatchSubmissionTiming* submitTiming,
                                 std::optional<uint32_t> outputSlotIndex) {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    const auto totalStart = timingNow(submitTiming);
    if (!isInferenceOnly) {
        const auto activeRootsStart = timingNow(submitTiming);
        std::vector<Tensor> activeRawLossRoots = network.getRawLossTensorsForTrainingRoots(network.getLossRootTensors());
        const auto activeRootsFinish = timingNow(submitTiming);
        const auto setActiveRootsStart = timingNow(submitTiming);
        stampedNetworks[stampIndex].setActiveTrainingLossRoots(activeRawLossRoots);
        const auto setActiveRootsFinish = timingNow(submitTiming);
        if (submitTiming != nullptr) {
            submitTiming->activeObjectiveRootsMicros += elapsedMicros(activeRootsStart, activeRootsFinish);
            submitTiming->setActiveObjectiveRootsMicros += elapsedMicros(setActiveRootsStart, setActiveRootsFinish);
            submitTiming->activeObjectiveRootCount += activeRawLossRoots.size();
        }
    }
    const auto sendBatchStart = timingNow(submitTiming);
    Event processingFinishedEvent = stampedNetworks[stampIndex].sendBatch(std::move(batchInputs),
                                                                           batchOutputs,
                                                                           outputReadyEvents,
                                                                           isInferenceOnly,
                                                                           reusableProcessingFinishedEvent,
                                                                           waitForOutputsOnProcessingStream,
                                                                           submitTiming,
                                                                           outputSlotIndex);
    const auto sendBatchFinish = timingNow(submitTiming);
    if (submitTiming != nullptr) {
        submitTiming->sendBatchMicros += elapsedMicros(sendBatchStart, sendBatchFinish);
        submitTiming->totalMicros += elapsedMicros(totalStart, sendBatchFinish);
    }
    return processingFinishedEvent;
}

Event PlacedNetwork::submitBatch(uint64_t stampIndex,
                                 std::map<std::string, ThorImplementation::Tensor> batchInputs,
                                 const std::map<std::string, Event>& inputReadyEvents,
                                 std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                                 std::map<std::string, Event>& outputReadyEvents,
                                 bool isInferenceOnly,
                                 Event* reusableProcessingFinishedEvent,
                                 bool waitForOutputsOnProcessingStream,
                                 ThorImplementation::BatchSubmissionTiming* submitTiming,
                                 std::optional<uint32_t> outputSlotIndex) {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    const auto totalStart = timingNow(submitTiming);
    if (!isInferenceOnly) {
        const auto activeRootsStart = timingNow(submitTiming);
        std::vector<Tensor> activeRawLossRoots = network.getRawLossTensorsForTrainingRoots(network.getLossRootTensors());
        const auto activeRootsFinish = timingNow(submitTiming);
        const auto setActiveRootsStart = timingNow(submitTiming);
        stampedNetworks[stampIndex].setActiveTrainingLossRoots(activeRawLossRoots);
        const auto setActiveRootsFinish = timingNow(submitTiming);
        if (submitTiming != nullptr) {
            submitTiming->activeObjectiveRootsMicros += elapsedMicros(activeRootsStart, activeRootsFinish);
            submitTiming->setActiveObjectiveRootsMicros += elapsedMicros(setActiveRootsStart, setActiveRootsFinish);
            submitTiming->activeObjectiveRootCount += activeRawLossRoots.size();
        }
    }
    const auto sendBatchStart = timingNow(submitTiming);
    Event processingFinishedEvent = stampedNetworks[stampIndex].sendBatch(std::move(batchInputs),
                                                                           inputReadyEvents,
                                                                           batchOutputs,
                                                                           outputReadyEvents,
                                                                           isInferenceOnly,
                                                                           reusableProcessingFinishedEvent,
                                                                           waitForOutputsOnProcessingStream,
                                                                           submitTiming,
                                                                           outputSlotIndex);
    const auto sendBatchFinish = timingNow(submitTiming);
    if (submitTiming != nullptr) {
        submitTiming->sendBatchMicros += elapsedMicros(sendBatchStart, sendBatchFinish);
        submitTiming->totalMicros += elapsedMicros(totalStart, sendBatchFinish);
    }
    return processingFinishedEvent;
}

Event PlacedNetwork::submitBatch(uint64_t stampIndex,
                                 std::map<std::string, ThorImplementation::Tensor> batchInputs,
                                 std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                                 std::map<std::string, Event>& outputReadyEvents,
                                 bool isInferenceOnly,
                                 const std::vector<Tensor>& activeTrainingLossRoots,
                                 Event* reusableProcessingFinishedEvent,
                                 bool waitForOutputsOnProcessingStream,
                                 ThorImplementation::BatchSubmissionTiming* submitTiming,
                                 std::optional<uint32_t> outputSlotIndex) {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    const auto totalStart = timingNow(submitTiming);
    if (!isInferenceOnly) {
        const auto activeRootsStart = timingNow(submitTiming);
        std::vector<Tensor> activeRawLossRoots = network.getRawLossTensorsForTrainingRoots(activeTrainingLossRoots);
        const auto activeRootsFinish = timingNow(submitTiming);
        const auto setActiveRootsStart = timingNow(submitTiming);
        stampedNetworks[stampIndex].setActiveTrainingLossRoots(activeRawLossRoots);
        const auto setActiveRootsFinish = timingNow(submitTiming);
        if (submitTiming != nullptr) {
            submitTiming->activeObjectiveRootsMicros += elapsedMicros(activeRootsStart, activeRootsFinish);
            submitTiming->setActiveObjectiveRootsMicros += elapsedMicros(setActiveRootsStart, setActiveRootsFinish);
            submitTiming->activeObjectiveRootCount += activeRawLossRoots.size();
        }
    }
    const auto sendBatchStart = timingNow(submitTiming);
    Event processingFinishedEvent = stampedNetworks[stampIndex].sendBatch(std::move(batchInputs),
                                                                           batchOutputs,
                                                                           outputReadyEvents,
                                                                           isInferenceOnly,
                                                                           reusableProcessingFinishedEvent,
                                                                           waitForOutputsOnProcessingStream,
                                                                           submitTiming,
                                                                           outputSlotIndex);
    const auto sendBatchFinish = timingNow(submitTiming);
    if (submitTiming != nullptr) {
        submitTiming->sendBatchMicros += elapsedMicros(sendBatchStart, sendBatchFinish);
        submitTiming->totalMicros += elapsedMicros(totalStart, sendBatchFinish);
    }
    return processingFinishedEvent;
}

Event PlacedNetwork::submitBatch(uint64_t stampIndex,
                                 const Batch& batchInputs,
                                 std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                                 std::map<std::string, Event>& outputReadyEvents,
                                 bool isInferenceOnly,
                                 Event* reusableProcessingFinishedEvent,
                                 bool waitForOutputsOnProcessingStream,
                                 ThorImplementation::BatchSubmissionTiming* submitTiming,
                                 std::optional<uint32_t> outputSlotIndex) {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    const auto totalStart = timingNow(submitTiming);
    if (!isInferenceOnly) {
        const auto activeRootsStart = timingNow(submitTiming);
        std::vector<Tensor> activeRawLossRoots = network.getRawLossTensorsForTrainingRoots(network.getLossRootTensors());
        const auto activeRootsFinish = timingNow(submitTiming);
        const auto setActiveRootsStart = timingNow(submitTiming);
        stampedNetworks[stampIndex].setActiveTrainingLossRoots(activeRawLossRoots);
        const auto setActiveRootsFinish = timingNow(submitTiming);
        if (submitTiming != nullptr) {
            submitTiming->activeObjectiveRootsMicros += elapsedMicros(activeRootsStart, activeRootsFinish);
            submitTiming->setActiveObjectiveRootsMicros += elapsedMicros(setActiveRootsStart, setActiveRootsFinish);
            submitTiming->activeObjectiveRootCount += activeRawLossRoots.size();
        }
    }
    const auto sendBatchStart = timingNow(submitTiming);
    Event processingFinishedEvent = stampedNetworks[stampIndex].sendBatch(batchInputs,
                                                                           batchOutputs,
                                                                           outputReadyEvents,
                                                                           isInferenceOnly,
                                                                           reusableProcessingFinishedEvent,
                                                                           waitForOutputsOnProcessingStream,
                                                                           submitTiming,
                                                                           outputSlotIndex);
    const auto sendBatchFinish = timingNow(submitTiming);
    if (submitTiming != nullptr) {
        submitTiming->sendBatchMicros += elapsedMicros(sendBatchStart, sendBatchFinish);
        submitTiming->totalMicros += elapsedMicros(totalStart, sendBatchFinish);
    }
    return processingFinishedEvent;
}

Event PlacedNetwork::submitBatch(uint64_t stampIndex,
                                 const Batch& batchInputs,
                                 std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                                 std::map<std::string, Event>& outputReadyEvents,
                                 bool isInferenceOnly,
                                 const std::vector<Tensor>& activeTrainingLossRoots,
                                 Event* reusableProcessingFinishedEvent,
                                 bool waitForOutputsOnProcessingStream,
                                 ThorImplementation::BatchSubmissionTiming* submitTiming,
                                 std::optional<uint32_t> outputSlotIndex) {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    const auto totalStart = timingNow(submitTiming);
    if (!isInferenceOnly) {
        const auto activeRootsStart = timingNow(submitTiming);
        std::vector<Tensor> activeRawLossRoots = network.getRawLossTensorsForTrainingRoots(activeTrainingLossRoots);
        const auto activeRootsFinish = timingNow(submitTiming);
        const auto setActiveRootsStart = timingNow(submitTiming);
        stampedNetworks[stampIndex].setActiveTrainingLossRoots(activeRawLossRoots);
        const auto setActiveRootsFinish = timingNow(submitTiming);
        if (submitTiming != nullptr) {
            submitTiming->activeObjectiveRootsMicros += elapsedMicros(activeRootsStart, activeRootsFinish);
            submitTiming->setActiveObjectiveRootsMicros += elapsedMicros(setActiveRootsStart, setActiveRootsFinish);
            submitTiming->activeObjectiveRootCount += activeRawLossRoots.size();
        }
    }
    const auto sendBatchStart = timingNow(submitTiming);
    Event processingFinishedEvent = stampedNetworks[stampIndex].sendBatch(batchInputs,
                                                                           batchOutputs,
                                                                           outputReadyEvents,
                                                                           isInferenceOnly,
                                                                           reusableProcessingFinishedEvent,
                                                                           waitForOutputsOnProcessingStream,
                                                                           submitTiming,
                                                                           outputSlotIndex);
    const auto sendBatchFinish = timingNow(submitTiming);
    if (submitTiming != nullptr) {
        submitTiming->sendBatchMicros += elapsedMicros(sendBatchStart, sendBatchFinish);
        submitTiming->totalMicros += elapsedMicros(totalStart, sendBatchFinish);
    }
    return processingFinishedEvent;
}

std::vector<uint64_t> PlacedNetwork::getActiveTrainingRawLossOriginalIdsForDebug(uint64_t stampIndex) const {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    return stampedNetworks[stampIndex].getActiveTrainingRawLossOriginalIdsForDebug();
}

void PlacedNetwork::configureBatchInputSources(
    const std::map<std::string, BatchFieldSourceDescription> &sourcesByNetworkInput) {
    for (ThorImplementation::StampedNetwork &stampedNetwork : stampedNetworks) {
        for (const std::shared_ptr<ThorImplementation::NetworkInput> &input : stampedNetwork.getInputs()) {
            THOR_THROW_IF_FALSE(input != nullptr);
            if (input->isPassThrough()) {
                continue;
            }
            const auto source = sourcesByNetworkInput.find(input->getName());
            input->configureBatchInputSource(
                source == sourcesByNetworkInput.end()
                    ? BatchFieldSourceDescription::materialized()
                    : source->second);
        }
    }
}

void PlacedNetwork::configureBatchInputPlacements(
    const std::map<std::string, std::optional<ThorImplementation::TensorPlacement>> &placementsByNetworkInput) {
    std::map<std::string, BatchFieldSourceDescription> sources;
    for (const auto& [inputName, placement] : placementsByNetworkInput) {
        sources.emplace(inputName, BatchFieldSourceDescription::materialized(placement));
    }
    configureBatchInputSources(sources);
}

void PlacedNetwork::preallocateInputSlots(uint32_t numSlots) {
    THOR_THROW_IF_FALSE(numSlots >= 1);
    for (ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        stampedNetwork.preallocateInputSlots(numSlots);
    }
}

void PlacedNetwork::preallocateOutputSlots(uint32_t numSlots) {
    THOR_THROW_IF_FALSE(numSlots >= 1);
    for (ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        stampedNetwork.preallocateOutputSlots(numSlots);
    }
}

void PlacedNetwork::extendOutputWritableEvents(uint64_t stampIndex, Event event, std::optional<uint32_t> outputSlotIndex) {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    stampedNetworks[stampIndex].extendOutputWritableEvents(event, outputSlotIndex);
}

std::map<std::string, ThorImplementation::MetricBatchStatisticTensors>
PlacedNetwork::getMetricBatchStatisticTensorsForSlot(uint64_t stampIndex, uint32_t slotIndex) const {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    return stampedNetworks[stampIndex].getMetricBatchStatisticTensorsForSlot(slotIndex);
}

void PlacedNetwork::extendMetricStatisticWritableEvents(uint64_t stampIndex,
                                                        Event event,
                                                        std::optional<uint32_t> outputSlotIndex) {
    THOR_THROW_IF_FALSE(stampIndex < stampedNetworks.size());
    stampedNetworks[stampIndex].extendMetricStatisticWritableEvents(event, outputSlotIndex);
}

void PlacedNetwork::copyTrainingStateFrom(PlacedNetwork& source) {
    if (source.getNumStamps() != getNumStamps()) {
        throw std::runtime_error("Cannot copy placed-network training state between networks with different stamp counts.");
    }

    const std::vector<ParameterReference> parameterReferences = getTrainableParameterReferences(/*trainingEnabledOnly=*/false);
    if (parameterReferences.empty()) {
        return;
    }

    std::vector<Stream> copyStreams;
    for (uint64_t stampIndex = 0; stampIndex < stampedNetworks.size(); ++stampIndex) {
        ThorImplementation::StampedNetwork& destinationStamp = stampedNetworks[stampIndex];
        ThorImplementation::StampedNetwork& sourceStamp = source.getStampedNetwork(stampIndex);

        for (const ParameterReference& parameterReference : parameterReferences) {
            std::shared_ptr<ThorImplementation::PhysicalParameter> destinationParameter =
                getPhysicalParameter(destinationStamp, parameterReference);
            std::shared_ptr<ThorImplementation::PhysicalParameter> sourceParameter =
                getPhysicalParameter(sourceStamp, parameterReference);

            if (destinationParameter == nullptr || sourceParameter == nullptr) {
                throw std::runtime_error("Cannot copy placed-network training state for parameter '" +
                                         parameterReference.getParameterName() + "': missing physical parameter.");
            }
            if (!destinationParameter->getStorage().has_value() || !sourceParameter->getStorage().has_value()) {
                throw std::runtime_error("Cannot copy placed-network training state for parameter '" +
                                         parameterReference.getParameterName() + "': parameter storage is not initialized.");
            }

            const std::string description = "api layer " + std::to_string(parameterReference.getParameterizableId()) +
                                            " parameter '" + parameterReference.getParameterName() + "'";
            ThorImplementation::Tensor destinationStorage = destinationParameter->getStorage().value();
            Stream copyStream = Stream::getNextUploadStream(destinationStorage.getPlacement().getDeviceNum());
            copyTensorState(destinationStorage, sourceParameter->getStorage().value(), copyStream, description);

            if (!network.shouldInitializeOptimizerAsNew(parameterReference.getParameterizableId()) &&
                destinationParameter->hasOptimizer() && sourceParameter->hasOptimizer()) {
                copyOptimizerState(*destinationParameter->getOptimizer(),
                                   *sourceParameter->getOptimizer(),
                                   copyStream,
                                   description);
            }
            copyStreams.push_back(copyStream);
        }
    }

    for (Stream& copyStream : copyStreams) {
        copyStream.synchronize();
    }
}

void PlacedNetwork::copyMatchingTrainingStateFrom(PlacedNetwork& source) {
    if (source.getNumStamps() != getNumStamps()) {
        throw std::runtime_error("Cannot copy matching placed-network training state between networks with different stamp counts.");
    }

    const std::vector<ParameterReference> destinationParameterReferences =
        getTrainableParameterReferences(/*trainingEnabledOnly=*/false);
    if (destinationParameterReferences.empty()) {
        return;
    }

    std::unordered_map<std::string, ParameterReference> sourceParameterByStateKey;
    for (const ParameterReference& sourceReference : source.getTrainableParameterReferences(/*trainingEnabledOnly=*/false)) {
        const std::optional<std::string> sourceKey = stateMatchKeyForParameter(source.network, sourceReference);
        if (!sourceKey.has_value()) {
            continue;
        }
        auto insertResult = sourceParameterByStateKey.emplace(sourceKey.value(), sourceReference);
        if (!insertResult.second) {
            throw std::runtime_error("Cannot copy matching placed-network training state: duplicate clone-source parameter key '" +
                                     sourceKey.value() + "' in source network.");
        }
    }

    if (sourceParameterByStateKey.empty()) {
        throw std::runtime_error(
            "Cannot copy matching placed-network training state: source network has no clone-source keyed trainable parameters.");
    }

    std::vector<Stream> copyStreams;
    for (uint64_t stampIndex = 0; stampIndex < stampedNetworks.size(); ++stampIndex) {
        ThorImplementation::StampedNetwork& destinationStamp = stampedNetworks[stampIndex];
        ThorImplementation::StampedNetwork& sourceStamp = source.getStampedNetwork(stampIndex);

        for (const ParameterReference& destinationReference : destinationParameterReferences) {
            const std::optional<std::string> destinationKey = stateMatchKeyForParameter(network, destinationReference);
            if (!destinationKey.has_value()) {
                continue;
            }

            auto sourceIt = sourceParameterByStateKey.find(destinationKey.value());
            if (sourceIt == sourceParameterByStateKey.end()) {
                continue;
            }
            const std::string matchedKey = destinationKey.value();

            std::shared_ptr<ThorImplementation::PhysicalParameter> destinationParameter =
                getPhysicalParameter(destinationStamp, destinationReference);
            std::shared_ptr<ThorImplementation::PhysicalParameter> sourceParameter =
                getPhysicalParameter(sourceStamp, sourceIt->second);

            if (destinationParameter == nullptr || sourceParameter == nullptr) {
                throw std::runtime_error("Cannot copy matching placed-network training state for parameter '" +
                                         destinationReference.getParameterName() + "': missing physical parameter.");
            }
            if (!destinationParameter->getStorage().has_value() || !sourceParameter->getStorage().has_value()) {
                throw std::runtime_error("Cannot copy matching placed-network training state for parameter '" +
                                         destinationReference.getParameterName() + "': parameter storage is not initialized.");
            }

            const std::string description = "state key '" + matchedKey + "' parameter '" +
                                            destinationReference.getParameterName() + "'";
            ThorImplementation::Tensor destinationStorage = destinationParameter->getStorage().value();
            Stream copyStream = Stream::getNextUploadStream(destinationStorage.getPlacement().getDeviceNum());
            copyTensorState(destinationStorage, sourceParameter->getStorage().value(), copyStream, description);

            if (!network.shouldInitializeOptimizerAsNew(destinationReference.getParameterizableId()) &&
                destinationParameter->hasOptimizer() && sourceParameter->hasOptimizer()) {
                copyOptimizerState(*destinationParameter->getOptimizer(),
                                   *sourceParameter->getOptimizer(),
                                   copyStream,
                                   description);
            }
            copyStreams.push_back(copyStream);
        }
    }

    if (copyStreams.empty()) {
        throw std::runtime_error(
            "Cannot copy matching placed-network training state: no destination parameters matched clone-source keyed source parameters.");
    }

    for (Stream& copyStream : copyStreams) {
        copyStream.synchronize();
    }
}


void PlacedNetwork::loadTrainingStateFromSameNetworkArtifact(const std::string& artifactDirectory,
                                                                     const std::string& artifactNetworkName) {
    const std::vector<ParameterReference> destinationParameterReferences =
        getTrainableParameterReferences(/*trainingEnabledOnly=*/false);
    if (destinationParameterReferences.empty()) {
        return;
    }

    const PlacedNetworkArchiveSelection archiveSelection =
        selectArchiveForPlacedStateLoad(std::filesystem::path(artifactDirectory), artifactNetworkName);
    auto archiveReader = std::make_shared<thor_file::TarReader>(archiveSelection.archiveName, std::filesystem::path(artifactDirectory));
    const json modelJson = readModelJsonFromArchive(*archiveReader, archiveSelection.modelJsonFileName);
    const std::unordered_map<std::string, ArchiveParameterState> sourceParameterByStateKey =
        archiveParameterStateBySameNetworkKey(modelJson);
    if (sourceParameterByStateKey.empty()) {
        throw std::runtime_error(
            "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: artifact contains no trainable parameter state.");
    }

    uint64_t registeredStateLoads = 0;
    std::vector<StagedOptimizerStateRead> stagedOptimizerStateReads;
    for (uint64_t stampIndex = 0; stampIndex < stampedNetworks.size(); ++stampIndex) {
        ThorImplementation::StampedNetwork& destinationStamp = stampedNetworks[stampIndex];

        for (const ParameterReference& destinationReference : destinationParameterReferences) {
            const size_t destinationLayerIndex = sameNetworkLayerIndexForParameter(network, destinationReference);
            const std::string destinationKey = sameNetworkStateKeyForParameter(network, destinationReference);

            auto sourceIt = sourceParameterByStateKey.find(destinationKey);
            if (sourceIt == sourceParameterByStateKey.end()) {
                throw std::runtime_error(
                    "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: artifact has no saved state for stable layer-position parameter key '" +
                    destinationKey + "'.");
            }

            const std::shared_ptr<Layer> destinationLayer = network.getLayer(static_cast<uint32_t>(destinationLayerIndex));
            if (destinationLayer == nullptr) {
                throw std::runtime_error(
                    "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: destination layer at index " +
                    std::to_string(destinationLayerIndex) + " is null.");
            }
            // Compare against the destination's serialized architecture rather than getLayerType().
            // Serialized artifacts use canonical layer_type names such as "fully_connected", while
            // getLayerType() intentionally returns API-facing class names such as "FullyConnected".
            // Recovery must compare like-for-like serialization identities so an equivalent graph
            // reconstructed in a fresh process is not rejected merely because of naming convention.
            const json destinationArchitecture = destinationLayer->architectureJson();
            if (!sourceIt->second.layerType.empty()) {
                if (!destinationArchitecture.contains("layer_type") ||
                    !destinationArchitecture.at("layer_type").is_string()) {
                    throw std::runtime_error(
                        "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: destination layer at stable layer index " +
                        std::to_string(destinationLayerIndex) + " has no serialized layer_type for compatibility checking.");
                }
                const std::string destinationLayerType = destinationArchitecture.at("layer_type").get<std::string>();
                if (sourceIt->second.layerType != destinationLayerType) {
                    throw std::runtime_error(
                        "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: layer type mismatch at stable layer index " +
                        std::to_string(destinationLayerIndex) + " (artifact='" + sourceIt->second.layerType +
                        "', destination='" + destinationLayerType + "').");
                }
            }
            if (!sourceIt->second.layerVersion.empty() &&
                destinationArchitecture.contains("version") &&
                destinationArchitecture.at("version").is_string()) {
                const std::string destinationVersion = destinationArchitecture.at("version").get<std::string>();
                if (destinationVersion != sourceIt->second.layerVersion) {
                    throw std::runtime_error(
                        "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: layer version mismatch at stable layer index " +
                        std::to_string(destinationLayerIndex) + " (artifact='" + sourceIt->second.layerVersion +
                        "', destination='" + destinationVersion + "').");
                }
            }

            std::shared_ptr<ThorImplementation::PhysicalParameter> destinationParameter =
                getPhysicalParameter(destinationStamp, destinationReference);
            if (destinationParameter == nullptr) {
                throw std::runtime_error("Cannot load same-network placed-network training state for parameter '" +
                                         destinationReference.getParameterName() + "': missing destination physical parameter.");
            }
            if (!destinationParameter->getStorage().has_value()) {
                throw std::runtime_error("Cannot load same-network placed-network training state for parameter '" +
                                         destinationReference.getParameterName() + "': destination parameter storage is not initialized.");
            }

            const std::string description = "stable layer-position state key '" + destinationKey + "' parameter '" +
                                            destinationReference.getParameterName() + "'";
            ThorImplementation::Tensor destinationStorage = destinationParameter->getStorage().value();
            registerArchiveTensorReadWithSizeCheck(*archiveReader,
                                                   sourceIt->second.storageFile,
                                                   destinationStorage,
                                                   description);
            ++registeredStateLoads;

            if (!network.shouldInitializeOptimizerAsNew(destinationReference.getParameterizableId()) &&
                destinationParameter->hasOptimizer()) {
                registerOptimizerStateReadRequests(*archiveReader,
                                                   sourceIt->second.optimizerJson,
                                                   *destinationParameter->getOptimizer(),
                                                   description,
                                                   stagedOptimizerStateReads);
            }
        }
    }

    if (registeredStateLoads == 0) {
        throw std::runtime_error(
            "PlacedNetwork::loadTrainingStateFromSameNetworkArtifact: no destination parameters were loaded from artifact.");
    }

    archiveReader->executeReadRequests();
    finishStagedOptimizerStateReads(stagedOptimizerStateReads);
}

void PlacedNetwork::loadMatchingTrainingStateFromArtifact(const std::string& artifactDirectory,
                                                          const std::string& artifactNetworkName) {
    const std::vector<ParameterReference> destinationParameterReferences =
        getTrainableParameterReferences(/*trainingEnabledOnly=*/false);
    if (destinationParameterReferences.empty()) {
        return;
    }

    const PlacedNetworkArchiveSelection archiveSelection =
        selectArchiveForPlacedStateLoad(std::filesystem::path(artifactDirectory), artifactNetworkName);
    auto archiveReader = std::make_shared<thor_file::TarReader>(archiveSelection.archiveName, std::filesystem::path(artifactDirectory));
    const json modelJson = readModelJsonFromArchive(*archiveReader, archiveSelection.modelJsonFileName);
    const std::unordered_map<std::string, ArchiveParameterState> sourceParameterByStateKey =
        archiveParameterStateByKey(modelJson);
    if (sourceParameterByStateKey.empty()) {
        throw std::runtime_error(
            "PlacedNetwork::loadMatchingTrainingStateFromArtifact: artifact contains no clone-source keyed trainable parameter state.");
    }

    uint64_t registeredStateLoads = 0;
    std::vector<StagedOptimizerStateRead> stagedOptimizerStateReads;
    for (uint64_t stampIndex = 0; stampIndex < stampedNetworks.size(); ++stampIndex) {
        ThorImplementation::StampedNetwork& destinationStamp = stampedNetworks[stampIndex];

        for (const ParameterReference& destinationReference : destinationParameterReferences) {
            const std::optional<std::string> destinationKey = stateMatchKeyForParameter(network, destinationReference);
            if (!destinationKey.has_value()) {
                continue;
            }

            auto sourceIt = sourceParameterByStateKey.find(destinationKey.value());
            if (sourceIt == sourceParameterByStateKey.end()) {
                continue;
            }
            const std::string matchedKey = destinationKey.value();

            std::shared_ptr<ThorImplementation::PhysicalParameter> destinationParameter =
                getPhysicalParameter(destinationStamp, destinationReference);
            if (destinationParameter == nullptr) {
                throw std::runtime_error("Cannot load matching placed-network training state for parameter '" +
                                         destinationReference.getParameterName() + "': missing destination physical parameter.");
            }
            if (!destinationParameter->getStorage().has_value()) {
                throw std::runtime_error("Cannot load matching placed-network training state for parameter '" +
                                         destinationReference.getParameterName() + "': destination parameter storage is not initialized.");
            }

            const std::string description = "state key '" + matchedKey + "' parameter '" +
                                            destinationReference.getParameterName() + "'";
            ThorImplementation::Tensor destinationStorage = destinationParameter->getStorage().value();
            registerArchiveTensorReadWithSizeCheck(*archiveReader,
                                                   sourceIt->second.storageFile,
                                                   destinationStorage,
                                                   description);
            ++registeredStateLoads;

            if (!network.shouldInitializeOptimizerAsNew(destinationReference.getParameterizableId()) &&
                destinationParameter->hasOptimizer()) {
                registerOptimizerStateReadRequests(*archiveReader,
                                                   sourceIt->second.optimizerJson,
                                                   *destinationParameter->getOptimizer(),
                                                   description,
                                                   stagedOptimizerStateReads);
            }
        }
    }

    if (registeredStateLoads == 0) {
        throw std::runtime_error(
            "PlacedNetwork::loadMatchingTrainingStateFromArtifact: no destination parameters matched clone-source keyed artifact parameters.");
    }

    archiveReader->executeReadRequests();
    finishStagedOptimizerStateReads(stagedOptimizerStateReads);
}

std::vector<ParameterReference> PlacedNetwork::getTrainableParameterReferences(bool trainingEnabledOnly) {
    return network.getTrainableParameterReferences(trainingEnabledOnly);
}

BoundParameter PlacedNetwork::resolveParameterReference(const ParameterReference& parameterReference) {
    return network.resolveParameterReference(this, parameterReference);
}

std::vector<BoundParameter> PlacedNetwork::resolveParameterReferences(const std::vector<ParameterReference>& parameterReferences) {
    return network.resolveParameterReferences(this, parameterReferences);
}

bool PlacedNetwork::hasApiTensor(const Tensor& tensor) {
    return tensor.isInitialized() && network.hasApiTensorByOriginalId(tensor.getOriginalId());
}

Tensor PlacedNetwork::resolveApiTensor(const Tensor& tensor) {
    if (!tensor.isInitialized()) {
        throw std::runtime_error("Cannot resolve an uninitialized Tensor against a placed network.");
    }
    return network.resolveApiTensorByOriginalId(tensor.getOriginalId());
}

std::vector<Tensor> PlacedNetwork::resolveApiTensors(const std::vector<Tensor>& tensors) {
    std::vector<Tensor> resolved;
    resolved.reserve(tensors.size());
    for (const Tensor& tensor : tensors) {
        resolved.push_back(resolveApiTensor(tensor));
    }
    return resolved;
}

bool PlacedNetwork::hasNetworkInput(const std::string& name) {
    if (stampedNetworks.empty()) {
        return false;
    }
    if (stampedNetworks[0].raggedInputNamedShared.count(name) != 0) {
        return true;
    }
    for (const auto& [raggedName, binding] : stampedNetworks[0].raggedInputNamedShared) {
        (void)raggedName;
        if (name == binding.valuesInputName) {
            return false;
        }
    }
    return stampedNetworks[0].inputNamedShared.count(name) != 0;
}

std::vector<std::string> PlacedNetwork::getNetworkInputNames(uint64_t stampIndex) {
    if (stampIndex >= stampedNetworks.size()) {
        throw std::runtime_error("PlacedNetwork stamp index out of range while listing network inputs.");
    }
    std::set<std::string> raggedPhysicalNames;
    for (const auto& [name, binding] : stampedNetworks[stampIndex].raggedInputNamedShared) {
        (void)name;
        raggedPhysicalNames.insert(binding.valuesInputName);
    }

    std::vector<std::string> names;
    names.reserve(stampedNetworks[stampIndex].inputNamedShared.size() + stampedNetworks[stampIndex].raggedInputNamedShared.size());
    for (const auto& [name, input] : stampedNetworks[stampIndex].inputNamedShared) {
        (void)input;
        if (raggedPhysicalNames.count(name) == 0) {
            names.push_back(name);
        }
    }
    for (const auto& [name, binding] : stampedNetworks[stampIndex].raggedInputNamedShared) {
        (void)binding;
        names.push_back(name);
    }
    return names;
}

}  // namespace Thor

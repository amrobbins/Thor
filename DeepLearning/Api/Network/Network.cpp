#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Layers/TrainingDropoutControllable.h"
#include "Utilities/Expression/CudaKernelSecurity.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include <optional>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <set>
#include <string_view>
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Api/Layers/Loss/MultiInputCustomLoss.h"
#include "DeepLearning/Api/Layers/Loss/QuantileLoss.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "DeepLearning/Api/Layers/Utility/RaggedSequenceSlice.h"
#include "DeepLearning/Api/Layers/Utility/RaggedSequenceConcatenate.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Activations/Softmax.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Parameter/ParameterSpecification.h"
#include "DeepLearning/Api/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Training/DeviceStartupCoordinator.h"
#include "Utilities/Random/SeedDerivation.h"
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <unordered_set>

using namespace std;
using json = nlohmann::json;

using ThorImplementation::TensorPlacement;

namespace {

json cudaKernelOutOfBandKeysFileJson(const std::string& networkName,
                                      const std::vector<ThorImplementation::CudaKernelOutOfBandKeys>& cudaKernelKeys,
                                      const std::string& status) {
    json j;
    j["type"] = "thor.cuda_kernel_expression_out_of_band_keys";
    j["schema_version"] = 1;
    j["network_name"] = networkName;
    j["status"] = status;
    j["warning"] =
        "Keep this file outside the saved model archive. A Thor model containing CudaKernelExpression CUDA source cannot be loaded "
        "or compiled from the saved artifact unless the Ed25519 public key and AES-256-GCM source decryption key are preserved out of band.";
    j["loaded_model_safety_disclaimer"] = ThorImplementation::cudaKernelLoadedModelSafetyDisclaimer();
    j["keys"] = json::array();
    for (const ThorImplementation::CudaKernelOutOfBandKeys& keys : cudaKernelKeys) {
        j["keys"].push_back(json{{"signing_public_key", keys.signing_public_key},
                                  {"source_decryption_key", keys.source_decryption_key}});
    }
    return j;
}

void writeJsonFile(const std::filesystem::path& path, const json& j) {
    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to open CudaKernelExpression save-key capture file for writing: " + path.string());
    }
    out << j.dump(4) << "\n";
    if (!out) {
        throw std::runtime_error("Failed while writing CudaKernelExpression save-key capture file: " + path.string());
    }
}


bool hasArchiveShard0(const std::filesystem::path& directory, const std::string& archiveName) {
    return std::filesystem::exists(directory / (archiveName + ".thor.tar")) ||
           std::filesystem::exists(directory / (archiveName + ".000000.thor.tar"));
}


struct NetworkArchiveSelection {
    std::string archiveName;
    std::string modelJsonFileName;
};

NetworkArchiveSelection selectNetworkArchiveForLoad(const std::filesystem::path& directory, const std::string& archiveName) {
    if (archiveName.empty()) {
        throw std::runtime_error("Network::load requires a non-empty network/archive name.");
    }
    std::error_code errorCode;
    if (!std::filesystem::exists(directory, errorCode)) {
        throw std::runtime_error("Network::load: directory does not exist: " + directory.string());
    }
    if (errorCode) {
        throw std::runtime_error("Network::load: failed to inspect directory '" + directory.string() + "': " + errorCode.message());
    }
    if (!std::filesystem::is_directory(directory, errorCode)) {
        throw std::runtime_error("Network::load: expected a directory containing archive '" + archiveName +
                                 ".thor.tar', got: " + directory.string());
    }
    if (errorCode) {
        throw std::runtime_error("Network::load: failed to inspect directory '" + directory.string() + "': " + errorCode.message());
    }
    if (!hasArchiveShard0(directory, archiveName)) {
        throw std::runtime_error("Network::load: expected archive '" + archiveName + ".thor.tar' or sharded archive '" +
                                 archiveName + ".000000.thor.tar' in directory " + directory.string() + ".");
    }

    auto reader = std::make_shared<thor_file::TarReader>(archiveName, directory);
    const std::string modelJsonFileName = archiveName + ".thor.json";
    if (!reader->containsFile(modelJsonFileName)) {
        throw std::runtime_error("Network::load: archive '" + archiveName + "' in " + directory.string() +
                                 " is missing expected model file '" + modelJsonFileName + "'.");
    }
    return {archiveName, modelJsonFileName};
}

void printCudaKernelOutOfBandKeys(const std::vector<ThorImplementation::CudaKernelOutOfBandKeys>& cudaKernelKeys) {
    if (cudaKernelKeys.empty()) {
        return;
    }
    std::cout << "\nThor saved a model containing CudaKernelExpression custom CUDA source.\n";
    std::cout << ThorImplementation::cudaKernelLoadedModelSafetyDisclaimer() << "\n";
    std::cout << "The serialized model stores encrypted CUDA source and records only key fingerprints, not keys. "
              << "Persist the out-of-band keys below separately if this saved model should be loadable.\n";
    std::cout << "The Ed25519 public key verifies the signed encrypted CUDA manifest. The AES-256-GCM source decryption key "
              << "decrypts the CUDA source after signature verification. Provide both keys to the load API; enable compilation only "
              << "after inspecting the decrypted CUDA source and applying your own security policy.\n";
    for (const ThorImplementation::CudaKernelOutOfBandKeys& keys : cudaKernelKeys) {
        std::cout << "CudaKernelExpression Ed25519 public key: " << keys.signing_public_key << "\n";
        std::cout << "CudaKernelExpression AES-256-GCM source decryption key: " << keys.source_decryption_key << "\n";
    }
    std::cout << std::endl;
}


bool isSerializedApiTensorJson(const json& value) {
    return value.is_object() && value.contains("version") && value.contains("id") && value.contains("dimensions") &&
           value.contains("data_type");
}

uint64_t allocateApiTensorOriginalIdForClone(const json& tensorJson) {
    std::vector<uint64_t> dimensions = tensorJson.at("dimensions").get<std::vector<uint64_t>>();
    Thor::DataType dataType = tensorJson.at("data_type").get<Thor::DataType>();
    Thor::Tensor placeholder(dataType, dimensions);
    return placeholder.getOriginalId();
}

void rewriteApiTensorIdsForClone(json& value,
                                 const std::set<uint64_t>& cloneGraphTensorOriginalIds,
                                 const std::map<uint64_t, uint64_t>& sourceOriginalIdBySerializedTensorId,
                                 const std::set<uint64_t>& clonedLayerOutputOriginalIds,
                                 std::map<uint64_t, uint64_t>& destinationOriginalIdBySourceOriginalId,
                                 const std::string& layerContext) {
    if (isSerializedApiTensorJson(value)) {
        const uint64_t serializedTensorId = value.at("id").get<uint64_t>();

        // Tensor::architectureJson() serializes the live Tensor id.  For a freshly
        // constructed network that is the same value as originalId, but after
        // loading a saved artifact the live id is intentionally different from
        // the original id used by Network's API tensor indexes.  Cloning must
        // canonicalize the serialized id back to the source tensor's originalId
        // before consulting destinationOriginalIdBySourceOriginalId.
        auto sourceOriginalIt = sourceOriginalIdBySerializedTensorId.find(serializedTensorId);
        uint64_t sourceOriginalId = 0;
        if (sourceOriginalIt != sourceOriginalIdBySerializedTensorId.end()) {
            sourceOriginalId = sourceOriginalIt->second;
        } else if (cloneGraphTensorOriginalIds.count(serializedTensorId) != 0) {
            // Be tolerant of older/manual layer JSON that stored the API tensor
            // originalId directly instead of Tensor::architectureJson()'s live id.
            sourceOriginalId = serializedTensorId;
        } else {
            // Some layer JSON contains non-API tensor-shaped metadata, such as
            // saved parameter storage descriptors.  Only rewrite tensors that
            // are part of the source API subgraph being cloned.
            return;
        }

        auto mappedIt = destinationOriginalIdBySourceOriginalId.find(sourceOriginalId);
        if (mappedIt == destinationOriginalIdBySourceOriginalId.end()) {
            if (clonedLayerOutputOriginalIds.count(sourceOriginalId) == 0) {
                throw std::runtime_error("cloneSubgraphInto: layer '" + layerContext +
                                         "' references source API tensor " + std::to_string(sourceOriginalId) +
                                         " (serialized id " + std::to_string(serializedTensorId) +
                                         ") before that tensor has been remapped or cloned.");
            }
            mappedIt = destinationOriginalIdBySourceOriginalId.emplace(sourceOriginalId, allocateApiTensorOriginalIdForClone(value)).first;
        }
        value["id"] = mappedIt->second;
        return;
    }

    if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            rewriteApiTensorIdsForClone(it.value(),
                                        cloneGraphTensorOriginalIds,
                                        sourceOriginalIdBySerializedTensorId,
                                        clonedLayerOutputOriginalIds,
                                        destinationOriginalIdBySourceOriginalId,
                                        layerContext);
        }
        return;
    }

    if (value.is_array()) {
        for (json& element : value) {
            rewriteApiTensorIdsForClone(element,
                                        cloneGraphTensorOriginalIds,
                                        sourceOriginalIdBySerializedTensorId,
                                        clonedLayerOutputOriginalIds,
                                        destinationOriginalIdBySourceOriginalId,
                                        layerContext);
        }
    }
}


void rewriteAlreadyMappedApiTensorIdsForClone(json& value,
                                             const std::map<uint64_t, uint64_t>& destinationOriginalIdBySourceOriginalId) {
    if (value.is_object()) {
        auto idIt = value.find("id");
        if (idIt != value.end() && idIt->is_number_unsigned()) {
            const uint64_t sourceOriginalId = idIt->get<uint64_t>();
            auto mappedIt = destinationOriginalIdBySourceOriginalId.find(sourceOriginalId);
            if (mappedIt != destinationOriginalIdBySourceOriginalId.end()) {
                *idIt = mappedIt->second;
            }
        }
        for (auto it = value.begin(); it != value.end(); ++it) {
            rewriteAlreadyMappedApiTensorIdsForClone(it.value(), destinationOriginalIdBySourceOriginalId);
        }
        return;
    }

    if (value.is_array()) {
        for (json& element : value) {
            rewriteAlreadyMappedApiTensorIdsForClone(element, destinationOriginalIdBySourceOriginalId);
        }
    }
}

std::string sourceLayerContext(const std::shared_ptr<Thor::Layer>& layer) {
    if (layer == nullptr) {
        return "<null>";
    }
    return layer->getLayerType() + "#" + std::to_string(layer->getId());
}

void prefixLayerNamesForClone(json& layerJson, const std::string& namePrefix) {
    if (namePrefix.empty()) {
        return;
    }
    if (layerJson.contains("layer_name") && layerJson.at("layer_name").is_string()) {
        layerJson["layer_name"] = namePrefix + layerJson.at("layer_name").get<std::string>();
    }
}

bool hasModelSpecificParameters(const std::shared_ptr<Thor::Layer>& layer) {
    std::shared_ptr<Thor::Parameterizable> parameterizable = std::dynamic_pointer_cast<Thor::Parameterizable>(layer);
    return parameterizable != nullptr && !parameterizable->getParameters().empty();
}

}  // namespace

namespace Thor {
string Network::statusCodeToString(StatusCode statusCode) {
    if (statusCode == StatusCode::SUCCESS)
        return "SUCCESS";
    else if (statusCode == StatusCode::FLOATING_INPUT)
        return "FLOATING INPUT";
    else if (statusCode == StatusCode::DANGLING_OUTPUT)
        return "DANGLING OUTPUT";
    else if (statusCode == StatusCode::GPU_OUT_OF_MEMORY)
        return "GPU OUT OF MEMORY";
    else if (statusCode == StatusCode::DUPLICATE_NAMED_NETWORK_INPUT)
        return "DUPLICATE NAMED NETWORK INPUT";
    else if (statusCode == StatusCode::DUPLICATE_NAMED_NETWORK_OUTPUT)
        return "DUPLICATE NAMED NETWORK OUTPUT";
    else if (statusCode == StatusCode::DEADLOCK_CYCLE)
        return "DEADLOCK CYCLE";
    THOR_UNREACHABLE();
}

string Network::getLastGraphValidationError() const {
    if (!lastGraphValidationIssue.has_value()) {
        return "";
    }

    const GraphValidationIssue& issue = lastGraphValidationIssue.value();
    ostringstream message;
    message << "Thor graph validation failed: " << const_cast<Network*>(this)->statusCodeToString(issue.status) << "\n"
            << "Network: \"" << networkName << "\"\n"
            << "Graph mode: " << (graphValidationInferenceOnly ? "inference" : "training") << "\n"
            << issue.summary;
    if (!issue.detail.empty()) {
        message << "\n" << issue.detail;
    }
    return message.str();
}

void Network::setGraphValidationIssue(StatusCode status, string summary, string detail) {
    lastGraphValidationIssue = GraphValidationIssue{status, std::move(summary), std::move(detail)};
}

string Network::graphValidationFailureMessage(StatusCode status) const {
    if (lastGraphValidationIssue.has_value() && lastGraphValidationIssue->status == status) {
        return getLastGraphValidationError();
    }
    return const_cast<Network*>(this)->statusCodeToString(status);
}

string Network::describeGraphTensor(const Tensor& tensor) const {
    ostringstream description;
    description << "tensor{id=" << tensor.getId() << ", original_id=" << tensor.getOriginalId()
                << ", descriptor=" << tensor.getDescriptorString() << "}";
    return description.str();
}

string Network::describeGraphLayer(const shared_ptr<Layer>& layer) const {
    if (layer == nullptr) {
        return "<null layer>";
    }

    ostringstream description;
    description << layer->getLayerType() << "#" << layer->getId();
    if (shared_ptr<NetworkInput> input = dynamic_pointer_cast<NetworkInput>(layer); input != nullptr) {
        description << "(name=\"" << input->getName() << "\")";
    } else if (shared_ptr<NetworkOutput> output = dynamic_pointer_cast<NetworkOutput>(layer); output != nullptr) {
        description << "(name=\"" << output->getName() << "\")";
    } else {
        try {
            const json layerArchitecture = layer->architectureJson();
            auto layerNameIt = layerArchitecture.find("layer_name");
            if (layerNameIt != layerArchitecture.end() && layerNameIt->is_string()) {
                description << "(name=\"" << layerNameIt->get<string>() << "\")";
            }
        } catch (...) {
            // Diagnostics must never hide the original graph error because a
            // best-effort layer name could not be produced.
        }
    }
    return description.str();
}

string Network::describeGraphInputPort(const shared_ptr<Layer>& layer, const Tensor& tensor) const {
    if (layer == nullptr) {
        return "input_port=<unknown>";
    }
    ostringstream description;
    auto inputsIt = apiLayerToApiInputTensors.find(layer);
    if (inputsIt != apiLayerToApiInputTensors.end()) {
        const vector<Tensor>& inputs = inputsIt->second;
        for (uint32_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i] == tensor) {
                description << "input_port=" << i;
                break;
            }
        }
    }
    const optional<string> portName = layer->getInputPortName(tensor);
    if (portName.has_value()) {
        if (!description.str().empty()) {
            description << " ";
        }
        description << "input_name=\"" << portName.value() << "\"";
    }
    if (description.str().empty()) {
        return "input_port=<unknown>";
    }
    return description.str();
}

string Network::describeGraphOutputPort(const shared_ptr<Layer>& layer, const Tensor& tensor) const {
    if (layer == nullptr) {
        return "output_port=<unknown>";
    }
    ostringstream description;
    auto outputsIt = apiLayerToApiOutputTensors.find(layer);
    if (outputsIt != apiLayerToApiOutputTensors.end()) {
        const vector<Tensor>& outputs = outputsIt->second;
        for (uint32_t i = 0; i < outputs.size(); ++i) {
            if (outputs[i] == tensor) {
                description << "output_port=" << i;
                break;
            }
        }
    }
    const optional<string> portName = layer->getOutputPortName(tensor);
    if (portName.has_value()) {
        if (!description.str().empty()) {
            description << " ";
        }
        description << "output_name=\"" << portName.value() << "\"";
    }
    if (description.str().empty()) {
        return "output_port=<unknown>";
    }
    return description.str();
}


void ApiTensorRemap::map(const Tensor& sourceTensor, const Tensor& destinationTensor) {
    THOR_THROW_IF_FALSE(sourceTensor.isInitialized());
    THOR_THROW_IF_FALSE(destinationTensor.isInitialized());
    if (sourceTensor.getDimensions() != destinationTensor.getDimensions()) {
        throw std::runtime_error("ApiTensorRemap shape mismatch: source " + sourceTensor.getDescriptorString() +
                                 " destination " + destinationTensor.getDescriptorString() + ".");
    }
    if (sourceTensor.getDataType() != destinationTensor.getDataType()) {
        throw std::runtime_error("ApiTensorRemap dtype mismatch: source " + sourceTensor.getDescriptorString() +
                                 " destination " + destinationTensor.getDescriptorString() + ".");
    }
    const uint64_t sourceOriginalId = sourceTensor.getOriginalId();
    auto [it, inserted] = destinationTensorBySourceOriginalId.emplace(sourceOriginalId, destinationTensor);
    if (!inserted && it->second != destinationTensor) {
        throw std::runtime_error("ApiTensorRemap source tensor " + std::to_string(sourceOriginalId) +
                                 " was mapped to two different destination tensors.");
    }
}

bool ApiTensorRemap::contains(const Tensor& sourceTensor) const {
    THOR_THROW_IF_FALSE(sourceTensor.isInitialized());
    return destinationTensorBySourceOriginalId.count(sourceTensor.getOriginalId()) != 0;
}

Tensor ApiTensorRemap::get(const Tensor& sourceTensor) const {
    THOR_THROW_IF_FALSE(sourceTensor.isInitialized());
    auto it = destinationTensorBySourceOriginalId.find(sourceTensor.getOriginalId());
    if (it == destinationTensorBySourceOriginalId.end()) {
        throw std::runtime_error("ApiTensorRemap has no destination tensor for source tensor " +
                                 std::to_string(sourceTensor.getOriginalId()) + ".");
    }
    return it->second;
}

ApiSubgraphCloneResult Network::cloneSubgraphInto(const Network& sourceNetworkConst,
                                                  const std::vector<std::string>& outputNames,
                                                  const ApiTensorRemap& initialRemap,
                                                  const ApiSubgraphCloneOptions& options) {
    if (outputNames.empty()) {
        throw std::runtime_error("cloneSubgraphInto requires at least one output name.");
    }
    if (!options.cloneTrainableParameters) {
        throw std::runtime_error("cloneSubgraphInto currently requires cloneTrainableParameters=true.");
    }

    Network& sourceNetwork = const_cast<Network&>(sourceNetworkConst);
    sourceNetwork.rebuildApiGraphIndexes(options.inferenceOnly);
    this->rebuildApiGraphIndexes(options.inferenceOnly);

    std::map<uint64_t, uint64_t> destinationOriginalIdBySourceOriginalId;
    std::map<uint64_t, uint64_t> sourceOriginalIdBySerializedTensorId;
    auto rememberSourceCloneGraphTensor = [&](const Tensor& tensor) {
        // Tensor JSON currently stores the live Tensor id.  Network indexes,
        // initial remaps, and clone results are keyed by originalId.
        sourceOriginalIdBySerializedTensorId[tensor.getId()] = tensor.getOriginalId();
    };

    ApiSubgraphCloneResult result;
    for (const auto& [sourceOriginalId, destinationTensor] : initialRemap.entriesBySourceOriginalId()) {
        if (!sourceNetwork.hasApiTensorByOriginalId(sourceOriginalId)) {
            throw std::runtime_error("cloneSubgraphInto initial remap source tensor " + std::to_string(sourceOriginalId) +
                                     " does not belong to source network '" + sourceNetwork.getNetworkName() + "'.");
        }
        Tensor sourceTensor = sourceNetwork.resolveApiTensorByOriginalId(sourceOriginalId);
        rememberSourceCloneGraphTensor(sourceTensor);
        if (sourceTensor.getDimensions() != destinationTensor.getDimensions() || sourceTensor.getDataType() != destinationTensor.getDataType()) {
            throw std::runtime_error("cloneSubgraphInto initial remap tensor descriptor mismatch for source tensor " +
                                     std::to_string(sourceOriginalId) + ".");
        }
        Tensor destinationCanonicalTensor = this->resolveApiTensorByOriginalId(destinationTensor.getOriginalId());
        destinationOriginalIdBySourceOriginalId[sourceOriginalId] = destinationCanonicalTensor.getOriginalId();
        result.clonedTensorBySourceOriginalId[sourceOriginalId] = destinationCanonicalTensor;
    }

    std::map<std::string, Tensor> sourceOutputTensorByName;
    for (const std::shared_ptr<Layer>& layer : sourceNetwork.allLayersInNetworkList) {
        std::shared_ptr<NetworkOutput> networkOutput = std::dynamic_pointer_cast<NetworkOutput>(layer);
        if (networkOutput == nullptr) {
            continue;
        }
        const std::string outputName = networkOutput->getName();
        sourceOutputTensorByName[outputName] = networkOutput->getFeatureInput().value();
    }

    std::vector<Tensor> requestedSourceOutputTensors;
    requestedSourceOutputTensors.reserve(outputNames.size());
    for (const std::string& outputName : outputNames) {
        auto outputIt = sourceOutputTensorByName.find(outputName);
        if (outputIt == sourceOutputTensorByName.end()) {
            throw std::runtime_error("cloneSubgraphInto could not find source NetworkOutput named '" + outputName +
                                     "' in network '" + sourceNetwork.getNetworkName() + "'.");
        }
        requestedSourceOutputTensors.push_back(outputIt->second);
    }

    std::set<uint64_t> requiredLayerIds;
    std::set<uint64_t> visitingLayerIds;
    std::vector<std::shared_ptr<Layer>> layersToClone;
    std::function<void(const Tensor&)> collectUpstream = [&](const Tensor& tensor) {
        if (destinationOriginalIdBySourceOriginalId.count(tensor.getOriginalId()) != 0) {
            return;
        }
        auto driverIt = sourceNetwork.apiTensorToApiDrivingLayer.find(tensor);
        if (driverIt == sourceNetwork.apiTensorToApiDrivingLayer.end()) {
            throw std::runtime_error("cloneSubgraphInto could not find a driving source layer for tensor " +
                                     std::to_string(tensor.getOriginalId()) + ".");
        }
        std::shared_ptr<Layer> driver = driverIt->second;
        if (std::dynamic_pointer_cast<NetworkInput>(driver) != nullptr) {
            throw std::runtime_error("cloneSubgraphInto output depends on source NetworkInput '" +
                                     std::dynamic_pointer_cast<NetworkInput>(driver)->getName() +
                                     "' that was not provided in the initial ApiTensorRemap.");
        }
        if (std::dynamic_pointer_cast<NetworkOutput>(driver) != nullptr) {
            throw std::runtime_error("cloneSubgraphInto encountered a NetworkOutput as a tensor driver; request the output's input tensor instead.");
        }

        const uint64_t driverId = driver->getId();
        if (requiredLayerIds.count(driverId) != 0) {
            return;
        }
        if (!visitingLayerIds.insert(driverId).second) {
            throw std::runtime_error("cloneSubgraphInto encountered a cycle while cloning " + sourceLayerContext(driver) + ".");
        }

        auto inputsIt = sourceNetwork.apiLayerToApiInputTensors.find(driver);
        if (inputsIt != sourceNetwork.apiLayerToApiInputTensors.end()) {
            for (const Tensor& inputTensor : inputsIt->second) {
                collectUpstream(inputTensor);
            }
        }

        visitingLayerIds.erase(driverId);
        requiredLayerIds.insert(driverId);
        layersToClone.push_back(driver);
    };

    for (const Tensor& outputTensor : requestedSourceOutputTensors) {
        collectUpstream(outputTensor);
    }

    std::set<uint64_t> cloneGraphTensorOriginalIds;
    auto rememberCloneGraphTensor = [&](const Tensor& tensor) {
        cloneGraphTensorOriginalIds.insert(tensor.getOriginalId());
        rememberSourceCloneGraphTensor(tensor);
    };
    for (const auto& [sourceOriginalId, _] : initialRemap.entriesBySourceOriginalId()) {
        Tensor sourceTensor = sourceNetwork.resolveApiTensorByOriginalId(sourceOriginalId);
        rememberCloneGraphTensor(sourceTensor);
    }
    for (const Tensor& outputTensor : requestedSourceOutputTensors) {
        rememberCloneGraphTensor(outputTensor);
    }
    for (const std::shared_ptr<Layer>& layer : layersToClone) {
        auto inputIt = sourceNetwork.apiLayerToApiInputTensors.find(layer);
        if (inputIt != sourceNetwork.apiLayerToApiInputTensors.end()) {
            for (const Tensor& inputTensor : inputIt->second) {
                rememberCloneGraphTensor(inputTensor);
            }
        }
        auto outputIt = sourceNetwork.apiLayerToApiOutputTensors.find(layer);
        if (outputIt != sourceNetwork.apiLayerToApiOutputTensors.end()) {
            for (const Tensor& outputTensor : outputIt->second) {
                rememberCloneGraphTensor(outputTensor);
            }
        }
    }

    std::shared_ptr<thor_file::TarReader> sourceArchiveReader = sourceNetwork.archiveReader;
    if (sourceArchiveReader != nullptr) {
        cloneInitializationArchiveReaders.push_back(sourceArchiveReader);
    }

    for (const std::shared_ptr<Layer>& layer : layersToClone) {
        std::set<uint64_t> clonedLayerOutputOriginalIds;
        auto outputIt = sourceNetwork.apiLayerToApiOutputTensors.find(layer);
        if (outputIt != sourceNetwork.apiLayerToApiOutputTensors.end()) {
            for (const Tensor& outputTensor : outputIt->second) {
                clonedLayerOutputOriginalIds.insert(outputTensor.getOriginalId());
            }
        }

        json layerJson = layer->architectureJson();
        if (sourceArchiveReader != nullptr && layerJson.contains("parameters")) {
            std::shared_ptr<Parameterizable> parameterizableLayer = std::dynamic_pointer_cast<Parameterizable>(layer);
            if (parameterizableLayer != nullptr) {
                layerJson["parameters"] = parameterizableLayer->getParametersArchitectureJson(
                    /*includeArchiveStorageFiles=*/true)["parameters"];
            }
        }
        prefixLayerNamesForClone(layerJson, options.namePrefix);
        rewriteApiTensorIdsForClone(layerJson,
                                    cloneGraphTensorOriginalIds,
                                    sourceOriginalIdBySerializedTensorId,
                                    clonedLayerOutputOriginalIds,
                                    destinationOriginalIdBySourceOriginalId,
                                    sourceLayerContext(layer));
        rewriteAlreadyMappedApiTensorIdsForClone(layerJson, destinationOriginalIdBySourceOriginalId);

        const size_t previousLayerCount = this->allLayersInNetworkList.size();
        try {
            Layer::deserialize(sourceArchiveReader, layerJson, this);
        } catch (const std::exception& e) {
            throw std::runtime_error("cloneSubgraphInto failed to deserialize cloned " + sourceLayerContext(layer) +
                                     " into network '" + this->getNetworkName() + "': " + e.what());
        }
        if (this->allLayersInNetworkList.size() <= previousLayerCount) {
            throw std::runtime_error("cloneSubgraphInto did not add a cloned layer for " + sourceLayerContext(layer) + ".");
        }

        const std::string cloneSourceKey = options.namePrefix + sourceLayerContext(layer);
        for (size_t clonedLayerIndex = previousLayerCount; clonedLayerIndex < this->allLayersInNetworkList.size(); ++clonedLayerIndex) {
            const std::shared_ptr<Layer>& clonedLayer = this->allLayersInNetworkList[clonedLayerIndex];
            if (clonedLayer != nullptr) {
                cloneSourceKeyByLayerId[clonedLayer->getId()] = cloneSourceKey;
                if (sourceNetwork.isOptimizerResetPending()) {
                    optimizerResetLayerIds.insert(clonedLayer->getId());
                }
            }
        }

        for (uint64_t sourceOutputOriginalId : clonedLayerOutputOriginalIds) {
            auto mappedIt = destinationOriginalIdBySourceOriginalId.find(sourceOutputOriginalId);
            if (mappedIt == destinationOriginalIdBySourceOriginalId.end()) {
                throw std::runtime_error("cloneSubgraphInto did not allocate a destination tensor for output tensor " +
                                         std::to_string(sourceOutputOriginalId) + " of " + sourceLayerContext(layer) + ".");
            }
            Tensor destinationTensor = this->resolveApiTensorByOriginalId(mappedIt->second);
            result.clonedTensorBySourceOriginalId[sourceOutputOriginalId] = destinationTensor;
        }
    }

    for (size_t i = 0; i < outputNames.size(); ++i) {
        const Tensor& sourceOutputTensor = requestedSourceOutputTensors[i];
        auto mappedIt = destinationOriginalIdBySourceOriginalId.find(sourceOutputTensor.getOriginalId());
        if (mappedIt == destinationOriginalIdBySourceOriginalId.end()) {
            throw std::runtime_error("cloneSubgraphInto did not produce a destination tensor for output '" + outputNames[i] + "'.");
        }
        result.outputTensorsByName[outputNames[i]] = this->resolveApiTensorByOriginalId(mappedIt->second);
    }

    this->rebuildApiGraphIndexes(options.inferenceOnly);

    // 1170: a composed network tunes its reductions at the deepest depth set on any network it was cloned from.
    if (const auto sourceDepth = sourceNetworkConst.reductionTuningDepth) {
        if (!reductionTuningDepth || ThorImplementation::reductionTuningDepthRank(*sourceDepth) >
                                         ThorImplementation::reductionTuningDepthRank(*reductionTuningDepth)) {
            reductionTuningDepth = sourceDepth;
        }
    }

    return result;
}

std::optional<std::string> Network::getCloneSourceKeyForLayerId(uint64_t layerId) const {
    auto it = cloneSourceKeyByLayerId.find(layerId);
    if (it == cloneSourceKeyByLayerId.end()) {
        return std::nullopt;
    }
    return it->second;
}

bool Network::hasCudaKernelExpressions() const {
    json modelJson = architectureJson();
    std::vector<ThorImplementation::CudaKernelSourceInspection> cudaKernelSources =
        ThorImplementation::collectCudaKernelSourceInfo(modelJson);
    return !cudaKernelSources.empty();
}

void Network::captureCudaKernelSaveKeysToFile(const std::string& path, bool overwrite) {
    if (path.empty()) {
        throw std::invalid_argument("CudaKernelExpression save-key capture file path cannot be empty.");
    }

    const std::filesystem::path capturePath = std::filesystem::absolute(std::filesystem::path(path));
    if (std::filesystem::exists(capturePath) && !overwrite) {
        throw std::runtime_error("CudaKernelExpression save-key capture file already exists: " + capturePath.string() +
                                 ". Pass overwrite=true or choose a different file before training.");
    }

    cudaKernelSaveKeyCaptureFile_ = capturePath.string();
    writeJsonFile(capturePath, cudaKernelOutOfBandKeysFileJson(networkName, {}, "pending"));
}

void Network::clearCudaKernelSaveKeyCapture() {
    cudaKernelSaveKeyCaptureFile_.reset();
}

void Network::enforceCudaKernelSaveKeyCaptureForTraining() const {
    if (!hasCudaKernelExpressions()) {
        return;
    }
    if (cudaKernelSaveKeyCaptureFile_.has_value()) {
        return;
    }

    throw std::runtime_error(
        "Refusing to place a training network that contains CudaKernelExpression CUDA source without configured save-key capture. "
        "CudaKernelExpression source is encrypted and signed when the model is saved; the saved model stores only key fingerprints. "
        "Configure captureCudaKernelSaveKeysToFile(...) before training so the out-of-band Ed25519 public key and AES-256-GCM "
        "source decryption key produced by save() are persisted. Otherwise a long training run could produce a model that cannot "
        "be loaded or compiled.");
}

void Network::requireCudaKernelSaveKeyCaptureForKeys(
    const std::vector<ThorImplementation::CudaKernelOutOfBandKeys>& cudaKernelKeys) const {
    if (cudaKernelKeys.empty()) {
        return;
    }
    if (cudaKernelSaveKeyCaptureFile_.has_value()) {
        return;
    }

    throw std::runtime_error(
        "Refusing to save a model containing CudaKernelExpression CUDA source without configured save-key capture. The saved model "
        "would contain encrypted CUDA source and key fingerprints but not the out-of-band keys needed to load it. Configure "
        "captureCudaKernelSaveKeysToFile(...) before training or before save(), then save again.");
}

void Network::writeCudaKernelSaveKeysToCaptureFile(
    const std::vector<ThorImplementation::CudaKernelOutOfBandKeys>& cudaKernelKeys) const {
    if (cudaKernelKeys.empty()) {
        return;
    }
    requireCudaKernelSaveKeyCaptureForKeys(cudaKernelKeys);
    writeJsonFile(std::filesystem::path(cudaKernelSaveKeyCaptureFile_.value()),
                  cudaKernelOutOfBandKeysFileJson(networkName, cudaKernelKeys, "complete"));
}

// Records the layers in sorted DAG order.
// The graph is computed once, at the first placement. A loaded artifact first placed for inference has its losses and
// label inputs pruned from it, so a training placement would stamp no loss.
void Network::throwTrainingPlacementOfPrunedGraph() const {
    throw std::logic_error("Network '" + networkName +
                           "' was loaded from an archive and first placed for inference, which pruned its losses and label "
                           "inputs from its graph; it cannot then be placed for training. Load the archive into another "
                           "Network to train it.");
}

Network::StatusCode Network::createDagAndFreeze(bool inferenceOnly) {
    if (!frozen) {
        StatusCode status = evaluateGraph(inferenceOnly);
        if (status != StatusCode::SUCCESS)
            return status;
        topologicalSort();
        frozen = true;
        frozenWithPrunedTrainingGraph = prunedTrainingGraphForInference;
    } else if (!inferenceOnly && frozenWithPrunedTrainingGraph) {
        throwTrainingPlacementOfPrunedGraph();
    }

    return StatusCode::SUCCESS;
}

// Calls preomptimize on each layer, one at a time, in DAG order.
void Network::preOptimize(uint32_t gpuNum, uint32_t batchSize) {
    for (auto it = orderedNetwork.begin(); it != orderedNetwork.end(); ++it) {
        std::optional<Tensor> inputTensor = it->first;
        shared_ptr<Layer> layer = it->second;

        if (inputTensor.has_value()) {
            layer->preOptimize(inputTensor.value(), batchSize, Stream::getNextUploadStream(gpuNum));
        }
    }
}

// Returns 0 on success, returns an error code (i.e. out of memory) on failure
Network::StatusCode Network::stampNetwork(uint32_t gpuNum,
                                          vector<Event> &initDoneEvents,
                                          uint32_t batchSize,
                                          vector<ThorImplementation::StampedNetwork> &stampedNetworks,
                                          const shared_ptr<GradientUpdateStreamPool>& gradientUpdateStreamPool,
                                          const bool inferenceOnly,
                                          bool networkOutputsOnGpu) {
    ThorImplementation::StampedNetwork stampedNetwork;
    stampedNetwork.gpuNum = gpuNum;
    stampedNetwork.floatingPointOperationsPerExampleForward = 0;
    stampedNetwork.floatingPointOperationsPerExampleBackward = 0;

    // For the layers' random seeds (stampLayer, and the initializers below).
    currentStampIndex = stampedNetworks.size();
    layerOrdinalById.clear();
    for (uint64_t ordinal = 0; ordinal < allLayersInNetworkList.size(); ++ordinal)
        layerOrdinalById[allLayersInNetworkList[ordinal]->getId()] = ordinal;

    // FIXME: check for non-first instance to use shared weights
    // FIXME: support other gpus
    firstInstanceBytes = computeFirstInstanceMemRequirements(batchSize, TensorPlacement(TensorPlacement::MemDevices::GPU, gpuNum));
    nonFirstInstanceBytes = computeNonFirstInstanceMemRequirements(batchSize, TensorPlacement(TensorPlacement::MemDevices::GPU, gpuNum));
    stampedNetwork.bytesRequired = firstInstanceBytes;
    stampedNetwork.batchSize = batchSize;

    // The API-layer byte estimate is intentionally conservative and is not an
    // allocation plan. In particular, expression-backed training layers account
    // for backward/error storage using logical input sizes, while the physical
    // graph may alias, reuse, or otherwise lower that storage differently. Do
    // not reject a placement because this estimate exceeds currently-free GPU
    // memory: the serialized device-startup transaction is the authoritative
    // admission mechanism. It stamps/compiles/autotunes the real physical graph,
    // preallocates the training slots, executes a real first batch, and then
    // enforces DEVICE_STARTUP_SAFETY_RESERVE_BYTES on actual remaining memory.
    //
    // Keep the estimate for reporting/scheduling metadata, and surface how it
    // would have behaved under the former coarse gate when memory diagnostics are
    // enabled. A device that does not even have the required safety reserve free
    // before stamping can still be rejected immediately: no successful startup
    // transaction could satisfy the same reserve without first releasing another
    // resident model.
    const uint64_t freeMemBytes = MachineEvaluator::instance().getFreeMemBytes(gpuNum);
    if (ThorImplementation::gpuMemoryDiagnosticsEnabled()) {
        const uint64_t reserveBytes = ThorImplementation::DEVICE_STARTUP_SAFETY_RESERVE_BYTES;
        const uint64_t legacyBudgetBytes = freeMemBytes > reserveBytes ? freeMemBytes - reserveBytes : 0;
        std::printf(
            "INFO Thor API memory estimate: gpu=%u batch_size=%u first_instance=%s non_first_instance=%s free=%s "
            "startup_reserve=%s legacy_estimate_gate_would_reject=%s\n",
            gpuNum,
            batchSize,
            ThorImplementation::formatGpuMemoryBytes(firstInstanceBytes).c_str(),
            ThorImplementation::formatGpuMemoryBytes(nonFirstInstanceBytes).c_str(),
            ThorImplementation::formatGpuMemoryBytes(freeMemBytes).c_str(),
            ThorImplementation::formatGpuMemoryBytes(reserveBytes).c_str(),
            firstInstanceBytes > legacyBudgetBytes ? "yes" : "no");
        std::fflush(stdout);
    }
    if (freeMemBytes <= ThorImplementation::DEVICE_STARTUP_SAFETY_RESERVE_BYTES) {
        return StatusCode::GPU_OUT_OF_MEMORY;
    }

    // 1. Stamp (i.e. construct) all layers
    // 2. At the moment, I connect the layers upon stamping them, I think I should change that and stamp everything first,
    //    then for the next phase, connect them
    stampedNetwork.clear();
    THOR_THROW_IF_FALSE(gradientUpdateStreamPool != nullptr);
    THOR_THROW_IF_FALSE(gradientUpdateStreamPool->getDeviceNum() == gpuNum);
    stampedNetwork.gradientUpdateStreamPool = gradientUpdateStreamPool;
    try {
        // FIXME: need to throw GPU_OUT_OF_MEMORY when stamping and run out of memory

        for (const shared_ptr<Layer>& layer : network) {
            if (layer != nullptr) {
                layer->resetGraphTraversalState();
            }
        }

        // Logical row partitions are routing tokens. Aggregate placement-facing
        // requirements before stamping, then materialize only the physical
        // representations actually requested. Internal partition creators use
        // the same managed [1]/[B+1] machinery as external partitions.
        auto aggregateRequirements = [&](const Tensor& logicalPartitionToken) {
            ThorImplementation::RaggedPartitionRequirement requirements =
                ThorImplementation::RaggedPartitionRequirement::NONE;
            auto loadingLayersIt = apiTensorToApiLoadingLayers.find(logicalPartitionToken);
            if (loadingLayersIt != apiTensorToApiLoadingLayers.end()) {
                for (const shared_ptr<Layer>& loadingLayer : loadingLayersIt->second) {
                    THOR_THROW_IF_FALSE(loadingLayer != nullptr);
                    requirements |= loadingLayer->getRaggedPartitionRequirementForPlacement(
                        logicalPartitionToken, inferenceOnly);
                    // Pre-RP7 archives may contain the former hidden offsets
                    // NetworkOutput. Keep those archives executable by treating
                    // that compatibility layer as an explicit DEVICE_OFFSETS
                    // consumer; new graphs never create it.
                    if (auto legacyOutput = std::dynamic_pointer_cast<NetworkOutput>(loadingLayer)) {
                        for (const auto& [outputName, outputRecord] : raggedNetworkOutputs) {
                            (void)outputName;
                            if (outputRecord.legacyOffsetsOutputName.has_value() &&
                                outputRecord.legacyOffsetsOutputName.value() == legacyOutput->getName()) {
                                requirements |= ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS;
                            }
                        }
                    }
                }
            }
            return requirements;
        };

        auto createManagedRepresentation = [&](ThorImplementation::StampedNetwork::RowPartitionPhysicalization& physicalization,
                                               const std::string& suffix,
                                               const std::vector<uint64_t>& dimensions,
                                               std::shared_ptr<ThorImplementation::NetworkInput>& inputOut,
                                               std::shared_ptr<ThorImplementation::Layer>& driverOut) {
            auto managedInput = std::make_shared<ThorImplementation::NetworkInput>(
                ThorImplementation::TensorPlacement(TensorPlacement::MemDevices::GPU, gpuNum),
                physicalization.descriptor.getOffsetsDataType(),
                dimensions);
            managedInput->setName(
                "__thor_partition_" + std::to_string(physicalization.rowPartitionId) + "." + suffix);
            managedInput->setConstructForInferenceOnly(inferenceOnly);

            auto fanout = std::make_shared<ThorImplementation::TensorFanout>();
            fanout->setConstructForInferenceOnly(inferenceOnly);
            fanout->setRowPartitionDescriptorForStamp(physicalization.descriptor);
            Layer::connectTwoLayers(managedInput, fanout, nullptr, nullptr, physicalization.logicalPartitionToken);

            stampedNetwork.managedPartitionInputsShared.push_back(managedInput);
            stampedNetwork.managedPartitionInputs.push_back(managedInput.get());
            stampedNetwork.otherLayersShared.push_back(fanout);
            stampedNetwork.otherLayers.push_back(fanout.get());
            inputOut = std::move(managedInput);
            driverOut = std::move(fanout);
        };

        auto materializeRequirements = [&](ThorImplementation::StampedNetwork::RowPartitionPhysicalization& physicalization) {
            if (ThorImplementation::hasRaggedPartitionRequirement(
                    physicalization.requirements, ThorImplementation::RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT)) {
                createManagedRepresentation(
                    physicalization, "active_count", {1}, physicalization.activeCountInput, physicalization.activeCountDrivingLayer);
            }
            if (ThorImplementation::hasRaggedPartitionRequirement(
                    physicalization.requirements, ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS)) {
                createManagedRepresentation(physicalization,
                                            "offsets",
                                            physicalization.descriptor.getOffsetsDescriptor().getDimensions(),
                                            physicalization.offsetsInput,
                                            physicalization.offsetsDrivingLayer);
            }
        };

        // Register internally-created partitions before stamping so downstream
        // structural edges can already be routed to the correct representation.
        for (const shared_ptr<Layer>& apiLayer : network) {
            if (apiLayer == nullptr) continue;
            if (auto slice = dynamic_pointer_cast<RaggedSequenceSlice>(apiLayer)) {
                const RaggedTensor output = slice->getRaggedFeatureOutput();
                ThorImplementation::StampedNetwork::InternalRowPartitionPhysicalization physicalization;
                physicalization.rowPartitionId = output.getRowPartitionId();
                physicalization.descriptor = output.getDescriptorForPlacement(batchSize).getRowPartition();
                physicalization.logicalPartitionToken = output.getRowPartitionToken();
                physicalization.logicalValuesTensor = output.getValues();
                physicalization.requirements = aggregateRequirements(output.getRowPartitionToken()) |
                    ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS;
                physicalization.derivationKind =
                    ThorImplementation::StampedNetwork::InternalRowPartitionPhysicalization::DerivationKind::SEQUENCE_SLICE;
                physicalization.sourceRowPartitionIds = {slice->getRaggedFeatureInput().getRowPartitionId()};
                physicalization.sliceStart = slice->getStart();
                physicalization.sliceLength = slice->getLength();
                materializeRequirements(physicalization);
                THOR_THROW_IF_FALSE(stampedNetwork.internalRowPartitionByLogicalPartitionToken
                    .emplace(physicalization.logicalPartitionToken, physicalization.rowPartitionId).second);
                THOR_THROW_IF_FALSE(stampedNetwork.internalRowPartitions
                    .emplace(physicalization.rowPartitionId, std::move(physicalization)).second);
            } else if (auto concatenate = dynamic_pointer_cast<RaggedSequenceConcatenate>(apiLayer)) {
                const RaggedTensor output = concatenate->getRaggedFeatureOutput();
                ThorImplementation::StampedNetwork::InternalRowPartitionPhysicalization physicalization;
                physicalization.rowPartitionId = output.getRowPartitionId();
                physicalization.descriptor = output.getDescriptorForPlacement(batchSize).getRowPartition();
                physicalization.logicalPartitionToken = output.getRowPartitionToken();
                physicalization.logicalValuesTensor = output.getValues();
                physicalization.requirements = aggregateRequirements(output.getRowPartitionToken());
                physicalization.derivationKind =
                    ThorImplementation::StampedNetwork::InternalRowPartitionPhysicalization::DerivationKind::SEQUENCE_CONCATENATE;
                for (const RaggedTensor& input : concatenate->getRaggedFeatureInputs())
                    physicalization.sourceRowPartitionIds.push_back(input.getRowPartitionId());
                materializeRequirements(physicalization);
                THOR_THROW_IF_FALSE(stampedNetwork.internalRowPartitionByLogicalPartitionToken
                    .emplace(physicalization.logicalPartitionToken, physicalization.rowPartitionId).second);
                THOR_THROW_IF_FALSE(stampedNetwork.internalRowPartitions
                    .emplace(physicalization.rowPartitionId, std::move(physicalization)).second);
            }
        }

        std::set<std::string> logicalPartitionTokenInputNames;
        for (const auto& [name, record] : raggedNetworkInputs) {
            (void)name;
            if (record.partitionInputName.has_value()) continue;

            const ThorImplementation::RowPartitionId rowPartitionId = record.raggedTensor.getRowPartitionId();
            THOR_THROW_IF_FALSE(rowPartitionId != 0);
            const ThorImplementation::RowPartitionDescriptor descriptor =
                record.raggedTensor.getDescriptorForPlacement(batchSize).getRowPartition();
            const Tensor logicalPartitionToken = record.raggedTensor.getRowPartitionToken();

            ThorImplementation::StampedNetwork::ExternalRowPartitionPhysicalization physicalization;
            physicalization.rowPartitionId = rowPartitionId;
            physicalization.descriptor = descriptor;
            physicalization.logicalPartitionToken = logicalPartitionToken;
            physicalization.valuesInputName = record.valuesInputName;
            physicalization.requirements = aggregateRequirements(logicalPartitionToken);
            materializeRequirements(physicalization);

            THOR_THROW_IF_FALSE(
                stampedNetwork.externalRowPartitions.emplace(rowPartitionId, std::move(physicalization)).second);
            THOR_THROW_IF_FALSE(
                stampedNetwork.externalRowPartitionByLogicalPartitionToken.emplace(logicalPartitionToken, rowPartitionId).second);
            THOR_THROW_IF_FALSE(
                stampedNetwork.externalRowPartitionByValuesInputName.emplace(record.valuesInputName, rowPartitionId).second);
            logicalPartitionTokenInputNames.insert(record.partitionTokenInputName);
        }

        uint64_t orderedIndex = 0;
        for (auto it = orderedNetwork.begin(); it != orderedNetwork.end(); ++it, ++orderedIndex) {
            std::optional<Tensor> inputTensor = it->first;
            shared_ptr<Layer> layer = it->second;

            const shared_ptr<NetworkInput> networkInput = dynamic_pointer_cast<NetworkInput>(layer);
            if (networkInput) {
                if (logicalPartitionTokenInputNames.count(networkInput->getName()) != 0) {
                    // This API input remains discoverable as the logical partition
                    // boundary, but its execution representation is the hidden
                    // Thor-managed input created above.
                    continue;
                }
                std::optional<std::vector<uint64_t>> raggedPhysicalDimensions;
                for (const auto& [raggedName, raggedRecord] : raggedNetworkInputs) {
                    (void)raggedName;
                    if (raggedRecord.valuesInputName != networkInput->getName()) continue;
                    raggedPhysicalDimensions =
                        raggedRecord.raggedTensor.getDescriptorForPlacement(batchSize).getValuesDimensions();
                    break;
                }
                stampNetworkInput(networkInput, gpuNum, batchSize, stampedNetwork, raggedPhysicalDimensions);

                auto partitionValuesIt =
                    stampedNetwork.externalRowPartitionByValuesInputName.find(networkInput->getName());
                if (partitionValuesIt != stampedNetwork.externalRowPartitionByValuesInputName.end()) {
                    auto physicalizationIt = stampedNetwork.externalRowPartitions.find(partitionValuesIt->second);
                    THOR_THROW_IF_FALSE(physicalizationIt != stampedNetwork.externalRowPartitions.end());
                    auto& physicalization = physicalizationIt->second;
                    auto ownerInputIt = stampedNetwork.inputNamedShared.find(networkInput->getName());
                    THOR_THROW_IF_FALSE(ownerInputIt != stampedNetwork.inputNamedShared.end());
                    physicalization.ownerValuesInput = ownerInputIt->second;

                    if (ThorImplementation::hasRaggedPartitionRequirement(
                            physicalization.requirements,
                            ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT)) {
                        const Tensor valuesTensor = networkInput->getFeatureOutput().value();
                        auto driverIt = stampedNetwork.apiTensorToPhysicalDrivingLayerShared.find(valuesTensor);
                        THOR_THROW_IF_FALSE(driverIt != stampedNetwork.apiTensorToPhysicalDrivingLayerShared.end());
                        auto valuesFanout = std::dynamic_pointer_cast<ThorImplementation::TensorFanout>(driverIt->second);
                        if (valuesFanout == nullptr) {
                            valuesFanout = std::make_shared<ThorImplementation::TensorFanout>();
                            valuesFanout->setConstructForInferenceOnly(inferenceOnly);
                            Layer::connectTwoLayers(
                                driverIt->second, valuesFanout, networkInput, nullptr, valuesTensor);
                            stampedNetwork.otherLayersShared.push_back(valuesFanout);
                            stampedNetwork.otherLayers.push_back(valuesFanout.get());
                            stampedNetwork.apiTensorToPhysicalDrivingLayerShared[valuesTensor] = valuesFanout;
                            stampedNetwork.apiTensorToPhysicalDrivingLayer[valuesTensor] = valuesFanout.get();
                        }
                        // HOST_EXTENT is a structural dependency routed over
                        // the canonical packed-values carrier, not necessarily
                        // a tensor with this consumer's trailing dimensions.
                        // Propagate the known runtime partition metadata so
                        // consumers do not infer B from another layer's shape.
                        valuesFanout->setRowPartitionDescriptorForStamp(physicalization.descriptor);
                        physicalization.hostCarrierDrivingLayer = valuesFanout;
                    }
                }
                continue;
            }

            THOR_THROW_IF_FALSE(inputTensor.has_value());
            const shared_ptr<NetworkOutput> networkOutput = dynamic_pointer_cast<NetworkOutput>(layer);
            if (networkOutput) {
                stampNetworkOutput(inputTensor.value(), networkOutput, gpuNum, batchSize, stampedNetwork, inferenceOnly, networkOutputsOnGpu);
                continue;
            }

            stampLayer(inputTensor.value(), layer, gpuNum, batchSize, stampedNetwork, inferenceOnly);
        }

        // RP6B production closure: verify that requirement aggregation and the
        // concrete hidden-input registry agree before compilation. This catches
        // accidental reintroduction of unconditional offsets/scalar allocation
        // and guarantees managed partition inputs remain outside the public API.
        stampedNetwork.auditRowPartitionPhysicalizations();

        for (const auto& [name, record] : raggedNetworkInputs) {
            const ThorImplementation::RaggedTensorDescriptor descriptor =
                record.raggedTensor.getDescriptorForPlacement(batchSize);
            ThorImplementation::StampedNetwork::RaggedInputBinding binding{
                record.valuesInputName,
                record.partitionInputName,
                descriptor,
                record.raggedTensor.getRowPartitionId()};
            stampedNetwork.raggedInputNamedShared[name] = binding;
            stampedNetwork.raggedInputNamed[name] = binding;
        }

        // RaggedNetworkOutput is a logical boundary, not a physical partition
        // consumer. Record the output's RowPartitionId so StampedNetwork can attach
        // authoritative batch-local host state directly to the output slot without
        // forcing HOST_EXTENT through the producer graph.
        for (const auto& [name, record] : raggedNetworkOutputs) {
            (void)name;
            THOR_THROW_IF_FALSE(record.raggedTensor.getRowPartitionId() != 0);
            ThorImplementation::StampedNetwork::RaggedOutputBinding binding{
                record.raggedTensor.getDescriptorForPlacement(batchSize).getRowPartition(),
                record.raggedTensor.getRowPartitionId()};
            THOR_THROW_IF_FALSE(
                stampedNetwork.raggedOutputByValuesOutputName.emplace(record.valuesOutputName, std::move(binding)).second);
        }

        // 3. Now that all layers have been constructed and connected, compile all layers.
        // Trainable layers already have this model's lazy three-stream pool;
        // training-enabled layers request their stream during stamping because
        // CustomLayer may prepare optimizer expressions during connection.
        //
        // Some physical layers are inserted by stamping and do not have a corresponding API layer.
        // TensorFanout is the important case: it can fuse or prune a single live backward edge during
        // compile by calling replaceErrorInput() on the previous physical layer.  That must happen
        // before API-layer compile, otherwise a trainable layer can compile its backward application
        // against the unfused fanout scratch tensor and never receive the downstream loss gradient.
        // The API layers this stamp may hold: the network's, then the Softmax layers that produce the probabilities
        // outputs of pruned losses (inference placements of loaded artifacts; graph indexes only, not in the layer list).
        // Appended, so the layers' ordinals (initializer seeds) are those of the network list.
        std::vector<shared_ptr<Layer>> stampedApiLayers = allLayersInNetworkList;
        stampedApiLayers.insert(stampedApiLayers.end(), lossProbabilitiesSoftmaxLayers.begin(), lossProbabilitiesSoftmaxLayers.end());

        std::unordered_set<ThorImplementation::Layer *> apiImplementationLayers;
        for (const auto &apiPhysicalLayer : stampedNetwork.apiLayerToPhysicalLayerShared) {
            if (apiPhysicalLayer.second != nullptr)
                apiImplementationLayers.insert(apiPhysicalLayer.second.get());
        }

        for (const shared_ptr<ThorImplementation::NetworkInput>& managedInput :
             stampedNetwork.managedPartitionInputsShared) {
            THOR_THROW_IF_FALSE(managedInput != nullptr);
            managedInput->compile();
            stampedNetwork.floatingPointOperationsPerExampleForward +=
                managedInput->floatingPointOperationsPerExampleForward();
            stampedNetwork.floatingPointOperationsPerExampleBackward +=
                managedInput->floatingPointOperationsPerExampleBackward();
        }

        for (const shared_ptr<ThorImplementation::Layer> &implementationLayer : stampedNetwork.otherLayersShared) {
            if (implementationLayer == nullptr)
                continue;
            if (apiImplementationLayers.find(implementationLayer.get()) != apiImplementationLayers.end())
                continue;
            implementationLayer->compile();
            stampedNetwork.floatingPointOperationsPerExampleForward += implementationLayer->floatingPointOperationsPerExampleForward();
            stampedNetwork.floatingPointOperationsPerExampleBackward += implementationLayer->floatingPointOperationsPerExampleBackward();
        }

        // Every edge is connected and the inserted utility layers (TensorFanout) have fused or pruned theirs; the API
        // layers have not yet compiled against their error tensors. Pool those tensors now.
        if (!inferenceOnly)
            stampedNetwork.poolBackwardTensors("network=" + networkName);

        for (const shared_ptr<Layer> &apiLayer : stampedApiLayers) {
            // It is possible for an implementation layer to have no physical layer, for example a stub layer
            if (stampedNetwork.apiLayerToPhysicalLayerShared.count(apiLayer->getId()) == 0)
                continue;

            shared_ptr<ThorImplementation::Layer> implementationLayer = stampedNetwork.apiLayerToPhysicalLayerShared[apiLayer->getId()];
            apiLayer->compile(implementationLayer);
            stampedNetwork.floatingPointOperationsPerExampleForward += implementationLayer->floatingPointOperationsPerExampleForward();
            stampedNetwork.floatingPointOperationsPerExampleBackward += implementationLayer->floatingPointOperationsPerExampleBackward();
        }

        // Now that all layers are constructed, connected and compiled, initialize all layers
        // (that in turn initialize their optimizers)
        THOR_THROW_IF_FALSE(lastPlacementSeed.has_value());
        uint64_t layerOrdinal = 0;
        for (shared_ptr<Layer> layer : stampedApiLayers) {
            const uint64_t thisLayerOrdinal = layerOrdinal++;
            auto physicalLayerIt = stampedNetwork.apiLayerToPhysicalLayerShared.find(layer->getId());
            if (physicalLayerIt == stampedNetwork.apiLayerToPhysicalLayerShared.end() || physicalLayerIt->second == nullptr)
                continue;

            shared_ptr<ThorImplementation::Layer> implementationLayer = physicalLayerIt->second;
            shared_ptr<TrainableLayer> trainableLayer = dynamic_pointer_cast<TrainableLayer>(layer);
            if (trainableLayer != nullptr) {
                shared_ptr<ThorImplementation::TrainableLayer> implementationTrainableLayer =
                    dynamic_pointer_cast<ThorImplementation::TrainableLayer>(implementationLayer);
                THOR_THROW_IF_FALSE(implementationTrainableLayer != nullptr);
                // Each parameter's initializer seed: the placement's seed, the layer's position in the network and the
                // parameter's name (not the stamp, so every stamp starts from the same weights).
                const uint64_t layerSeed = ThorImplementation::deriveSeed(lastPlacementSeed.value(), thisLayerOrdinal);
                for (const std::string &parameterName : implementationTrainableLayer->listParameters()) {
                    shared_ptr<ThorImplementation::PhysicalParameter> parameter = implementationTrainableLayer->getParameter(parameterName);
                    if (parameter != nullptr && parameter->hasInitializer()) {
                        parameter->getInitializer()->setSeed(
                            ThorImplementation::deriveSeed(layerSeed, ThorImplementation::stableNameHash(parameterName)));
                    }
                }
                vector<Event> layerEvents = trainableLayer->initialize(implementationTrainableLayer, true, nullptr, std::nullopt);
                stampedNetwork.initializationDoneEvents.insert(stampedNetwork.initializationDoneEvents.end(),
                                                               layerEvents.begin(),
                                                               layerEvents.end());
                initDoneEvents.insert(initDoneEvents.end(), make_move_iterator(layerEvents.begin()), make_move_iterator(layerEvents.end()));
            } else {
                vector<Event> layerEvents = layer->initialize(implementationLayer);
                stampedNetwork.initializationDoneEvents.insert(stampedNetwork.initializationDoneEvents.end(),
                                                               layerEvents.begin(),
                                                               layerEvents.end());
                initDoneEvents.insert(initDoneEvents.end(), make_move_iterator(layerEvents.begin()), make_move_iterator(layerEvents.end()));
            }
        }

        for (const shared_ptr<ThorImplementation::NetworkInput>& managedInput :
             stampedNetwork.managedPartitionInputsShared) {
            THOR_THROW_IF_FALSE(managedInput != nullptr);
            managedInput->initialize();
        }

        for (const shared_ptr<ThorImplementation::Layer> &implementationLayer : stampedNetwork.otherLayersShared) {
            if (implementationLayer == nullptr)
                continue;
            if (apiImplementationLayers.find(implementationLayer.get()) != apiImplementationLayers.end())
                continue;
            implementationLayer->initialize();
        }

        stampedNetwork.initializeProcessingDataStreamJoin();

    } catch (const GpuOutOfMemoryError&) {
        // A failed stamp may already own tensors, CUDA handles, and auxiliary
        // allocations whose release lives in Layer::cleanup(), not solely in
        // C++ member destructors. Always tear the partial physical graph down
        // before reporting admission failure.
        stampedNetwork.clearNoThrow();
        return StatusCode::GPU_OUT_OF_MEMORY;
    } catch (...) {
        // CUDA_CHECK-based allocation failures and kernel-launch failures are
        // std::runtime_error, not GpuOutOfMemoryError. Without this catch, a
        // partial stamp can escape without Layer::cleanup(), retaining GPU
        // resources and causing later otherwise-valid models to OOM.
        const std::exception_ptr originalFailure = std::current_exception();
        stampedNetwork.clearNoThrow();
        std::rethrow_exception(originalFailure);
    }

    stampedNetworks.push_back(stampedNetwork);

    std::set<thor_file::TarReader*> executedArchiveReaders;
    if (archiveReader != nullptr) {
        archiveReader->executeReadRequests();
        executedArchiveReaders.insert(archiveReader.get());
    }
    for (const std::shared_ptr<thor_file::TarReader>& cloneArchiveReader : cloneInitializationArchiveReaders) {
        if (cloneArchiveReader != nullptr && executedArchiveReaders.insert(cloneArchiveReader.get()).second) {
            cloneArchiveReader->executeReadRequests();
        }
    }

    return StatusCode::SUCCESS;
}

Network::StatusCode Network::connect(bool inferenceOnly) {
    if (!inferenceOnly) {
        if (defaultOptimizer != nullptr)
            attachOptimizerToLayers(false);

        for (auto trainableLayer : allTrainableLayersInNetwork) {
            if (!trainableLayer->hasOptimizer()) {
                string message = "A layer of type ";
                message += trainableLayer->getLayerType();
                message += " does not have an optimizer assigned, but the network is being placed for training.";
                throw runtime_error(message);
            }
        }
    }

    StatusCode dagStatus = createDagAndFreeze(inferenceOnly);
    return dagStatus;
}

shared_ptr<PlacedNetwork> Network::place(uint32_t batchSize,
                                         vector<Event> &initDoneEvents,
                                         bool inferenceOnly,
                                         vector<int32_t> forcedDevices,
                                         uint32_t forcedNumStampsPerGpu,
                                         bool networkOutputsOnGpu) {
    if (networkOutputsOnGpu && !inferenceOnly) {
        throw invalid_argument("networkOutputsOnGpu is only supported for inference-only placement.");
    }
    if (!inferenceOnly) {
        enforceCudaKernelSaveKeyCaptureForTraining();
    }

    if (frozen && !inferenceOnly && frozenWithPrunedTrainingGraph) {
        throwTrainingPlacementOfPrunedGraph();
    }
    if (!frozen) {
        StatusCode dagStatus = connect(inferenceOnly);
        if (dagStatus != StatusCode::SUCCESS)
            throw logic_error("Network graph is invalid:\n" + graphValidationFailureMessage(dagStatus));
    }
    THOR_THROW_IF_FALSE(frozen);

    const bool initializeOptimizersAsNew =
        !inferenceOnly && (optimizerResetPending || !optimizerResetLayerIds.empty());

    // FIXME: multiple stamps, multiple gpus
    // FIXME: smart placement and stamping
    THOR_THROW_IF_FALSE(forcedNumStampsPerGpu == 0 || forcedNumStampsPerGpu == 1);
    vector<int32_t> gpu0 = {0};
    THOR_THROW_IF_FALSE(forcedDevices == gpu0 || forcedDevices.empty());

    vector<int32_t> devices;
    vector<uint32_t> numStampsPerDevice;
    if (forcedDevices.empty())
        devices = {0};
    else
        devices = forcedDevices;
    for (uint32_t i = 0; i < devices.size(); ++i) {
        if (forcedNumStampsPerGpu > 0) {
            numStampsPerDevice.push_back(forcedNumStampsPerGpu);
        } else {
            numStampsPerDevice.push_back(1);
        }
    }

    vector<ThorImplementation::StampedNetwork> stampedNetworks;
    ThorImplementation::GpuMemoryDiagnosticsPlacementSession memoryDiagnostics(
        "network=" + networkName + " batch_size=" + std::to_string(batchSize) +
            " mode=" + (inferenceOnly ? std::string("inference") : std::string("training")),
        devices);
    vector<shared_ptr<GradientUpdateStreamPool>> gradientUpdateStreamPools;
    gradientUpdateStreamPools.reserve(devices.size());
    for (int32_t device : devices) {
        THOR_THROW_IF_FALSE(device >= 0);
        gradientUpdateStreamPools.push_back(std::make_shared<GradientUpdateStreamPool>(static_cast<uint32_t>(device)));
    }

    // One seed for the whole placement, so every stamp draws the same values (see setSeed): a training run's
    // (setPlacementSeedOverride), else the network's, else one drawn now.
    lastPlacementSeed = placementSeedOverride.has_value() ? placementSeedOverride.value()
                        : seed.has_value()                ? seed.value()
                                                          : ThorImplementation::entropySeed();

    if (initializeOptimizersAsNew) {
        // connect() may have just distributed the default optimizer to parameters,
        // so mark the final logical optimizer set immediately before stamping.
        markOptimizersToInitializeAsNew();
    }

    try {
        // 1170: every reduction stamped by this placement (expressions, losses, metrics, optimizers) autotunes at the
        // network's depth. The scope is thread-local, so concurrent placements of different networks do not mix.
        ThorImplementation::ScopedReductionTuningDepth reductionTuningScope(getReductionTuningDepth());
        // FIXME: pull preOptimize into initialize
        for (uint32_t i = 0; i < devices.size(); ++i) {
            preOptimize(devices[i], batchSize);
        }
        for (uint32_t i = 0; i < devices.size(); ++i) {
            for (uint32_t j = 0; j < numStampsPerDevice[i]; ++j) {
                // FIXME: need to propagate inferenceOnly from here through to the API layer to the implementation layer
                StatusCode statusCode = stampNetwork(devices[i],
                                                     initDoneEvents,
                                                     batchSize,
                                                     stampedNetworks,
                                                     gradientUpdateStreamPools[i],
                                                     inferenceOnly,
                                                     networkOutputsOnGpu);
                if (statusCode != StatusCode::SUCCESS)
                    throw logic_error("Error when stamping network, error: " + statusCodeToString(statusCode));
            }
        }

        for (ThorImplementation::StampedNetwork &stampedNetwork : stampedNetworks)
            stampedNetwork.reportStreamScratch("network=" + networkName);

        auto placedNetwork = make_shared<PlacedNetwork>(networkName, *this, stampedNetworks);
        if (initializeOptimizersAsNew) {
            clearOptimizersInitializeAsNew();
        }
        return placedNetwork;
    } catch (...) {
        if (initializeOptimizersAsNew) {
            clearOptimizersInitializeAsNew();
        }
        throw;
    }
}

// Save the architecture only, does not use a stamped network so no state
void Network::save(const string &directory, const bool overwrite) {
    if (defaultOptimizer != nullptr)
        attachOptimizerToLayers(false);

    thor_file::TarWriter archiveWriter(networkName);

    // string modelJsonDump = architectureJsonString();
    json modelJson = architectureJson();
    const std::vector<ThorImplementation::CudaKernelOutOfBandKeys> cudaKernelKeys =
        ThorImplementation::cudaKernelGenerateAndAttachManifestSignatures(modelJson);
    requireCudaKernelSaveKeyCaptureForKeys(cudaKernelKeys);
    writeCudaKernelSaveKeysToCaptureFile(cudaKernelKeys);
    printCudaKernelOutOfBandKeys(cudaKernelKeys);
    string modelJsonDump = modelJson.dump(4);

    string qualifiedModelName = networkName + ".thor.json";
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor jsonTensorDescriptor(ThorImplementation::DataType::UINT8,
                                                              {modelJsonDump.size()});
    ThorImplementation::Tensor jsonDumpTensor(cpuPlacement, jsonTensorDescriptor);
    memcpy(jsonDumpTensor.getMemPtr<void>(), modelJsonDump.data(), modelJsonDump.size());
    archiveWriter.addArchiveFile(qualifiedModelName, jsonDumpTensor);

    archiveWriter.createArchive(directory, overwrite);
}

// Save the architecture and state - requires a stamped network.
void Network::save(vector<ThorImplementation::StampedNetwork> &stampedNetworks,
                   const string &directory,
                   const bool overwrite,
                   const bool saveOptimizerState) const {
    thor_file::TarWriter archiveWriter(networkName);

    // Snapshot only the streams owned by these stamps.  Training snapshot callers
    // stop batch submission before entering save(), so synchronizing these events
    // is sufficient to make parameter and optimizer state stable without draining
    // unrelated models that happen to share the same CUDA device.
    std::vector<Event> synchronizeEvents;
    for (ThorImplementation::StampedNetwork& stampedNetwork : stampedNetworks) {
        std::vector<Event> stampEvents = stampedNetwork.getSynchronizeEvents();
        synchronizeEvents.insert(synchronizeEvents.end(),
                                 std::make_move_iterator(stampEvents.begin()),
                                 std::make_move_iterator(stampEvents.end()));
    }
    for (Event& event : synchronizeEvents) {
        event.synchronize();
    }

    // Serialization-specific work must not queue behind unrelated users of the
    // process-wide download-stream pool. For the initial implementation, state
    // serialization is still forced through GPU 0.
    Stream stream(0);
    json modelJson;
    if (seed.has_value())
        modelJson["seed"] = seed.value();
    modelJson["layers"] = json::array();
    uint32_t stampIndex = 0;
    for (const shared_ptr<Layer> &layer : allLayersInNetworkList) {
        modelJson["layers"].push_back(layer->serialize(archiveWriter, stream, saveOptimizerState, stampedNetworks[stampIndex]));
        stampIndex += 1;
        if (stampIndex >= stampedNetworks.size())
            stampIndex = 0;
    }
    if (!cloneSourceKeyByLayerId.empty()) {
        modelJson["clone_source_keys"] = json::array();
        for (size_t layerIndex = 0; layerIndex < allLayersInNetworkList.size(); ++layerIndex) {
            const shared_ptr<Layer>& layer = allLayersInNetworkList[layerIndex];
            if (layer == nullptr) {
                continue;
            }
            auto keyIt = cloneSourceKeyByLayerId.find(layer->getId());
            if (keyIt != cloneSourceKeyByLayerId.end()) {
                modelJson["clone_source_keys"].push_back(json{{"layer_index", layerIndex}, {"key", keyIt->second}});
            }
        }
    }
    appendRaggedNetworkBoundaryJson(modelJson);
    if (defaultOptimizer != nullptr)
        modelJson["default_optimizer"] = defaultOptimizer->architectureJson();

    string qualifiedModelName = networkName + ".thor.json";
    const std::vector<ThorImplementation::CudaKernelOutOfBandKeys> cudaKernelKeys =
        ThorImplementation::cudaKernelGenerateAndAttachManifestSignatures(modelJson);
    requireCudaKernelSaveKeyCaptureForKeys(cudaKernelKeys);
    writeCudaKernelSaveKeysToCaptureFile(cudaKernelKeys);
    printCudaKernelOutOfBandKeys(cudaKernelKeys);

    string jsonDump = modelJson.dump(4);
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor jsonTensorDescriptor(ThorImplementation::DataType::UINT8, {jsonDump.size()});
    ThorImplementation::Tensor jsonDumpTensor(cpuPlacement, jsonTensorDescriptor);
    memcpy(jsonDumpTensor.getMemPtr<void>(), jsonDump.data(), jsonDump.size());
    archiveWriter.addArchiveFile(qualifiedModelName, jsonDumpTensor);

    archiveWriter.createArchive(directory, overwrite);
}


void Network::registerRaggedNetworkInput(const std::string& name,
                                         const RaggedTensor& raggedTensor,
                                         const std::string& valuesInputName,
                                         std::optional<std::string> partitionInputName) {
    THOR_THROW_IF_FALSE(!name.empty());
    THOR_THROW_IF_FALSE(raggedTensor.isInitialized());
    // A network boundary is a logical per-example tensor. Archived physical
    // dimensions must have been normalized by its original source owner before
    // registration; there is no fixed-batch boundary variant.
    THOR_THROW_IF_FALSE(raggedTensor.hasMaxValuesPerRow());
    THOR_THROW_IF_FALSE(raggedTensor.getValuesDimensions().front() == raggedTensor.getMaxValuesPerRow());
    THOR_THROW_IF_FALSE(raggedTensor.getOffsetsDimensions() == std::vector<uint64_t>{1});
    // Verify that the logical dtype and M support a physical descriptor at
    // placement time. The [1] token is structural, never archived [B+1] offsets.
    (void)raggedTensor.getDescriptorForPlacement(1);
    THOR_THROW_IF_FALSE(!valuesInputName.empty());
    THOR_THROW_IF_FALSE(raggedNetworkInputs.count(name) == 0);

    const Tensor partitionToken = raggedTensor.getRowPartitionToken();

    // Ragged boundary registration runs while the API graph is still being
    // constructed. apiTensorToApiDrivingLayer is a derived/lazy index and may
    // not have been rebuilt since the hidden row-partition NetworkInput was
    // added. Resolve ownership from the authoritative layer list instead of
    // requiring a graph-index rebuild merely to register the logical boundary.
    std::shared_ptr<NetworkInput> partitionTokenInput;
    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        const std::shared_ptr<NetworkInput> candidate = std::dynamic_pointer_cast<NetworkInput>(layer);
        if (candidate == nullptr || !candidate->getFeatureOutput().has_value()) continue;
        if (candidate->getFeatureOutput().value() != partitionToken) continue;
        THOR_THROW_IF_FALSE(partitionTokenInput == nullptr);
        partitionTokenInput = candidate;
    }
    THOR_THROW_IF_FALSE(partitionTokenInput != nullptr);
    const std::string partitionTokenInputName = partitionTokenInput->getName();
    THOR_THROW_IF_FALSE(!partitionTokenInputName.empty());
    THOR_THROW_IF_FALSE(partitionTokenInputName != valuesInputName);

    if (partitionInputName.has_value()) {
        THOR_THROW_IF_FALSE(!partitionInputName->empty());
        THOR_THROW_IF_FALSE(partitionInputName.value() != name);
        auto sourceIt = raggedNetworkInputs.find(partitionInputName.value());
        THOR_THROW_IF_FALSE(sourceIt != raggedNetworkInputs.end());
        // Partition references are canonicalized to the owning boundary. Shared
        // values reuse the exact logical token; they never manufacture a second
        // symbolic or physical offsets input.
        THOR_THROW_IF_FALSE(!sourceIt->second.partitionInputName.has_value());
        THOR_THROW_IF_FALSE(sourceIt->second.partitionTokenInputName == partitionTokenInputName);
        THOR_THROW_IF_FALSE(sourceIt->second.raggedTensor.sharesPartitionWith(raggedTensor));
        THOR_THROW_IF_FALSE(sourceIt->second.raggedTensor.getOffsetsDataType() == raggedTensor.getOffsetsDataType());
        THOR_THROW_IF_FALSE(sourceIt->second.raggedTensor.getMaxValuesPerRow() == raggedTensor.getMaxValuesPerRow());
    } else {
        for (const auto& [existingName, existing] : raggedNetworkInputs) {
            (void)existingName;
            THOR_THROW_IF_FALSE(existing.partitionTokenInputName != partitionTokenInputName);
        }
    }
    for (const auto& [existingName, existing] : raggedNetworkInputs) {
        (void)existingName;
        THOR_THROW_IF_FALSE(existing.valuesInputName != valuesInputName);
    }

    RaggedNetworkInputRecord record;
    record.name = name;
    record.valuesInputName = valuesInputName;
    record.partitionTokenInputName = partitionTokenInputName;
    record.partitionInputName = std::move(partitionInputName);
    record.raggedTensor = raggedTensor;
    raggedNetworkInputs[name] = std::move(record);
}

bool Network::hasRaggedNetworkInput(const std::string& name) const { return raggedNetworkInputs.count(name) != 0; }

bool Network::isRaggedPartitionTokenInputName(const std::string& inputName) const {
    for (const auto& [logicalName, record] : raggedNetworkInputs) {
        (void)logicalName;
        if (record.partitionTokenInputName == inputName) return true;
    }
    return false;
}

std::string Network::logicalExternalInputName(const std::string& physicalInputName) const {
    for (const auto& [logicalName, record] : raggedNetworkInputs) {
        if (physicalInputName == record.valuesInputName || physicalInputName == record.partitionTokenInputName) {
            return logicalName;
        }
    }
    return physicalInputName;
}

std::vector<RaggedNetworkInputReference> Network::getExternalRaggedNetworkInputs() const {
    std::vector<RaggedNetworkInputReference> inputs;
    inputs.reserve(raggedNetworkInputs.size());
    for (const auto& [name, record] : raggedNetworkInputs) {
        (void)name;
        inputs.push_back(RaggedNetworkInputReference{
            .name = record.name,
            .valuesInputName = record.valuesInputName,
            .partitionInputName = record.partitionInputName,
            .raggedTensor = record.raggedTensor});
    }
    return inputs;
}

void Network::registerRaggedNetworkOutput(const std::string& name,
                                          const RaggedTensor& raggedTensor,
                                          const std::string& valuesOutputName) {
    THOR_THROW_IF_FALSE(!name.empty());
    THOR_THROW_IF_FALSE(raggedTensor.isInitialized());
    THOR_THROW_IF_FALSE(!valuesOutputName.empty());
    THOR_THROW_IF_FALSE(raggedNetworkOutputs.count(name) == 0);

    RaggedNetworkOutputRecord record;
    record.name = name;
    record.valuesOutputName = valuesOutputName;
    record.raggedTensor = raggedTensor;

    // Pre-RP7 boundaries encoded the row-partition token through a second
    // NetworkOutput. That compatibility output consumes the logical partition
    // token, while the loading-layer index is derived/lazy during deserialization.
    // Discover the input relationship directly from the authoritative layer list.
    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        const std::shared_ptr<NetworkOutput> candidate = std::dynamic_pointer_cast<NetworkOutput>(layer);
        if (candidate == nullptr || !candidate->getFeatureInput().has_value()) continue;
        // An old offsets NetworkOutput may carry the archived partition as its
        // output tensor; earlier writers also used the input tensor directly.
        const bool ownsToken = candidate->getFeatureInput().value() == raggedTensor.getRowPartitionToken() ||
            (candidate->getFeatureOutput().has_value() &&
             candidate->getFeatureOutput().value() == raggedTensor.getRowPartitionToken());
        if (!ownsToken) continue;
        if (candidate->getName() == valuesOutputName) continue;
        THOR_THROW_IF_FALSE(!record.legacyOffsetsOutputName.has_value());
        record.legacyOffsetsOutputName = candidate->getName();
    }
    raggedNetworkOutputs[name] = std::move(record);
}

bool Network::hasRaggedNetworkOutput(const std::string& name) const { return raggedNetworkOutputs.count(name) != 0; }

std::vector<RaggedNetworkOutputReference> Network::getExternalRaggedNetworkOutputs() const {
    std::vector<RaggedNetworkOutputReference> outputs;
    outputs.reserve(raggedNetworkOutputs.size());
    for (const auto& [name, record] : raggedNetworkOutputs) {
        outputs.push_back(RaggedNetworkOutputReference{name, record.valuesOutputName, record.raggedTensor});
    }
    return outputs;
}

std::vector<std::string> Network::getExternalNetworkOutputNames() const {
    std::vector<std::string> names;
    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        const std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(layer);
        if (output != nullptr && output->isExternal()) {
            names.push_back(output->getName());
        }
    }
    return names;
}

void Network::appendRaggedNetworkBoundaryJson(json& modelJson) const {
    // RP7 serializes logical boundary topology without public offsets component
    // names. The graph-local row-partition token is still referenced by tensor id
    // so existing API layer schemas can reconstruct their structural edges; it is
    // a non-executing token, not a physical offsets promise.
    if (!raggedNetworkInputs.empty()) {
        modelJson["ragged_network_inputs"] = json::array();
        for (const auto& [name, record] : raggedNetworkInputs) {
            (void)name;
            // These version strings describe the RP7 boundary grammar, not a
            // fixed versus neutral execution mode. Historical JSON is parsed
            // into the same logical tensor irrespective of its old version.
            json entry{{"version", "1.3.0"},
                       {"name", record.name},
                       {"values_input_name", record.valuesInputName},
                       {"values_tensor_id", record.raggedTensor.getValues().getId()}};
            if (record.partitionInputName.has_value()) {
                entry["partition_input_name"] = record.partitionInputName.value();
            } else {
                entry["row_partition_token_tensor_id"] = record.raggedTensor.getRowPartitionToken().getId();
                if (record.raggedTensor.hasMaxValuesPerRow())
                    entry["max_values_per_row"] = record.raggedTensor.getMaxValuesPerRow();
            }
            modelJson["ragged_network_inputs"].push_back(std::move(entry));
        }
    }

    if (!raggedNetworkOutputs.empty()) {
        modelJson["ragged_network_outputs"] = json::array();
        for (const auto& [name, record] : raggedNetworkOutputs) {
            (void)name;
            // Schema version identifies the partition-token grammar only.
            json entry{{"version", "1.2.0"},
                       {"name", record.name},
                       {"values_output_name", record.valuesOutputName},
                       {"values_tensor_id", record.raggedTensor.getValues().getId()},
                       {"row_partition_token_tensor_id", record.raggedTensor.getRowPartitionToken().getId()}};
            if (record.raggedTensor.hasMaxValuesPerRow())
                entry["max_values_per_row"] = record.raggedTensor.getMaxValuesPerRow();
            modelJson["ragged_network_outputs"].push_back(std::move(entry));
        }
    }
}

json Network::architectureJson() const {
    json modelJson;
    if (seed.has_value())
        modelJson["seed"] = seed.value();
    modelJson["layers"] = json::array();
    uint32_t layerIndex = 0;
    for (const shared_ptr<Layer> &layer : allLayersInNetworkList) {
        modelJson["layers"].push_back(layer->architectureJson());
        ++layerIndex;
    }
    appendRaggedNetworkBoundaryJson(modelJson);
    if (!cloneSourceKeyByLayerId.empty()) {
        modelJson["clone_source_keys"] = json::array();
        for (size_t layerIndex = 0; layerIndex < allLayersInNetworkList.size(); ++layerIndex) {
            const std::shared_ptr<Layer>& layer = allLayersInNetworkList[layerIndex];
            if (layer == nullptr) {
                continue;
            }
            auto keyIt = cloneSourceKeyByLayerId.find(layer->getId());
            if (keyIt != cloneSourceKeyByLayerId.end()) {
                modelJson["clone_source_keys"].push_back(json{{"layer_index", layerIndex}, {"key", keyIt->second}});
            }
        }
    }
    if (defaultOptimizer != nullptr) {
        modelJson["default_optimizer"] = defaultOptimizer->architectureJson();
    }
    return modelJson;
}

string Network::architectureJsonString() const {
    json modelJson = architectureJson();
    (void)ThorImplementation::cudaKernelGenerateAndAttachManifestSignatures(modelJson);
    return modelJson.dump(4);
}

std::vector<std::string> Network::cudaKernelSigningPublicKeys() const {
    json modelJson = architectureJson();
    (void)ThorImplementation::cudaKernelGenerateAndAttachManifestSignatures(modelJson);
    return ThorImplementation::collectCudaKernelSigningPublicKeys(modelJson);
}

std::vector<ThorImplementation::CudaKernelOutOfBandKeys> Network::cudaKernelOutOfBandKeys() const {
    json modelJson = architectureJson();
    return ThorImplementation::cudaKernelGenerateAndAttachManifestSignatures(modelJson);
}

std::vector<ThorImplementation::CudaKernelSourceInspection> Network::cudaKernelSourceInfo() const {
    return ThorImplementation::collectCudaKernelSourceInfo(architectureJson());
}

std::vector<std::string> Network::cudaKernelSources() const {
    std::vector<std::string> sources;
    for (const ThorImplementation::CudaKernelSourceInspection& info : cudaKernelSourceInfo()) {
        sources.push_back(info.source);
    }
    return sources;
}

std::string Network::cudaKernelSourceInfoJsonString() const {
    return ThorImplementation::cudaKernelSourceInspectionListToJson(cudaKernelSourceInfo()).dump(4);
}

// This index is for load-time source ownership only. Historical boundary
// declarations can supply a trustworthy semantic per-row M even though the
// nested NetworkInput tensors were saved with a physical [B*M,...] shape.
// Identify those source tensor IDs before deserializing any API layers.
std::optional<std::vector<uint64_t>> Network::logicalBoundaryDimensionsOnLoad(uint64_t originalTensorId) const {
    const auto found = loadingLogicalBoundaryDimensions_.find(originalTensorId);
    if (found == loadingLogicalBoundaryDimensions_.end()) return std::nullopt;
    return found->second;
}

Tensor Network::deserializeBoundarySourceTensor(const json& tensorJson) const {
    Tensor restored = Tensor::deserialize(tensorJson);
    if (auto logical = logicalBoundaryDimensionsOnLoad(restored.getOriginalId())) {
        restored.dimensions = *logical;  // Network owns the archived source reconstruction.
    }
    return restored;
}

void Network::indexRaggedBoundarySourceGeometry(const json& modelJson) {
    loadingLogicalBoundaryDimensions_.clear();
    if (!modelJson.contains("ragged_network_inputs") && !modelJson.contains("ragged_network_outputs")) return;

    const json& layers = modelJson.at("layers");
    std::map<std::string, const json*> inputsByName;
    std::map<std::string, const json*> outputsByName;
    std::map<uint64_t, const json*> inputsByOutputId;
    for (const json& layer : layers) {
        const std::string type = layer.value("layer_type", std::string{});
        if (type != "network_input" && type != "network_output") continue;
        const std::string name = layer.at("name").get<std::string>();
        if (type == "network_input") {
            if (!inputsByName.emplace(name, &layer).second)
                throw std::runtime_error("Duplicate archived NetworkInput name: " + name);
            const uint64_t id = layer.at("feature_output").at("id").get<uint64_t>();
            // A pass-through NetworkInput names an already-owned API tensor.
            // Multiple member-scoped aliases may legitimately share its ID;
            // only real sources are candidates for boundary token ownership.
            if (layer.contains("pass_through_source")) {
                const uint64_t sourceId = layer.at("pass_through_source").at("id").get<uint64_t>();
                if (id != sourceId ||
                    layer.at("feature_input").at("id").get<uint64_t>() != sourceId)
                    throw std::runtime_error("Invalid archived pass-through NetworkInput tensor alias: " + name);
                continue;
            }
            if (!inputsByOutputId.emplace(id, &layer).second)
                throw std::runtime_error("Duplicate archived NetworkInput tensor ID");
        } else {
            if (!outputsByName.emplace(name, &layer).second)
                throw std::runtime_error("Duplicate archived NetworkOutput name: " + name);
        }
    }
    auto recordDimensions = [this](uint64_t tensorId, const std::vector<uint64_t>& dimensions) {
        if (dimensions.empty() || std::any_of(dimensions.begin(), dimensions.end(), [](uint64_t v) { return v == 0; }))
            throw std::runtime_error("Ragged boundary has invalid semantic dimensions");
        const auto [it, inserted] = loadingLogicalBoundaryDimensions_.emplace(tensorId, dimensions);
        if (!inserted && it->second != dimensions)
            throw std::runtime_error("Conflicting logical dimensions for archived ragged tensor ID " + std::to_string(tensorId));
    };
    auto sourceLayer = [](const std::map<std::string, const json*>& byName, const std::string& name,
                          const char* kind) -> const json& {
        auto it = byName.find(name);
        if (it == byName.end()) throw std::runtime_error(std::string("Ragged boundary missing archived ") + kind + " '" + name + "'");
        return *it->second;
    };
    auto logicalDimensions = [](const json& layer, uint64_t M) {
        const auto archived = layer.at("feature_output").at("dimensions").get<std::vector<uint64_t>>();
        if (archived.empty()) throw std::runtime_error("Ragged values source has no trailing dimensions");
        std::vector<uint64_t> logical = archived;
        logical.front() = M;
        return logical;
    };
    auto markSource = [&](const json& layer, uint64_t archivedOutputId, const std::vector<uint64_t>& logical) {
        if (layer.at("feature_output").at("id").get<uint64_t>() != archivedOutputId)
            throw std::runtime_error("Ragged boundary references the wrong original source tensor ID");
        if (layer.contains("pass_through_source"))
            throw std::runtime_error("Ragged boundary source unexpectedly aliases another NetworkInput");
        if (layer.at("feature_input").at("dimensions").get<std::vector<uint64_t>>() !=
                layer.at("feature_output").at("dimensions").get<std::vector<uint64_t>>() ||
            layer.at("dimensions").get<std::vector<uint64_t>>() !=
                layer.at("feature_output").at("dimensions").get<std::vector<uint64_t>>() ||
            layer.at("feature_input").at("data_type") != layer.at("feature_output").at("data_type") ||
            layer.at("data_type") != layer.at("feature_output").at("data_type"))
            throw std::runtime_error("Inconsistent archived ragged NetworkInput source");
        recordDimensions(layer.at("feature_input").at("id").get<uint64_t>(), logical);
        recordDimensions(archivedOutputId, logical);
    };

    std::map<std::string, const json*> boundaries;
    std::map<uint64_t, uint64_t> MByCanonicalTokenId;
    if (modelJson.contains("ragged_network_inputs")) {
        const json& entries = modelJson.at("ragged_network_inputs");
        if (!entries.is_array()) throw std::runtime_error("ragged_network_inputs must be an array");
        for (const json& entry : entries) {
            const std::string name = entry.at("name").get<std::string>();
            if (!boundaries.emplace(name, &entry).second)
                throw std::runtime_error("Duplicate archived ragged boundary: " + name);
        }
    }
    std::map<std::string, uint64_t> MByBoundary;
    std::set<std::string> resolving;
    std::function<uint64_t(const std::string&)> resolveM = [&](const std::string& name) -> uint64_t {
        if (auto known = MByBoundary.find(name); known != MByBoundary.end()) return known->second;
        auto it = boundaries.find(name);
        if (it == boundaries.end()) throw std::runtime_error("Missing shared ragged partition owner: " + name);
        if (!resolving.insert(name).second) throw std::runtime_error("Cycle in shared ragged partition ownership: " + name);
        const json& entry = *it->second;
        uint64_t M = 0;
        if (entry.contains("partition_input_name")) {
            M = resolveM(entry.at("partition_input_name").get<std::string>());
            if (entry.contains("max_values_per_row") && entry.at("max_values_per_row").get<uint64_t>() != M)
                throw std::runtime_error("Shared ragged boundary disagrees with canonical semantic M: " + name);
        } else {
            if (!entry.contains("max_values_per_row"))
                throw std::runtime_error("Unrecoverable historical ragged boundary '" + name +
                    "': no independently serialized semantic max_values_per_row (M)");
            M = entry.at("max_values_per_row").get<uint64_t>();
        }
        if (M == 0) throw std::runtime_error("Invalid semantic M for ragged boundary: " + name);
        resolving.erase(name);
        MByBoundary[name] = M;
        return M;
    };
    for (const auto& [name, entry] : boundaries) {
        const uint64_t M = resolveM(name);
        const std::string valuesName = entry->at("values_input_name").get<std::string>();
        const uint64_t valuesId = entry->at("values_tensor_id").get<uint64_t>();
        const json& valuesLayer = sourceLayer(inputsByName, valuesName, "values NetworkInput");
        markSource(valuesLayer, valuesId, logicalDimensions(valuesLayer, M));
        if (!entry->contains("partition_input_name")) {
            const bool token = entry->contains("row_partition_token_tensor_id");
            const uint64_t tokenId = entry->at(token ? "row_partition_token_tensor_id" : "offsets_tensor_id").get<uint64_t>();
            auto tokenSource = inputsByOutputId.find(tokenId);
            if (tokenSource == inputsByOutputId.end())
                throw std::runtime_error("Missing archived row-partition token source for " + name);
            const json& tokenLayer = *tokenSource->second;
            const auto archived = tokenLayer.at("feature_output").at("dimensions").get<std::vector<uint64_t>>();
            if (archived.size() != 1)
                throw std::runtime_error("Invalid archived row-partition token rank for " + name);
            markSource(tokenLayer, tokenId, {1});
            MByCanonicalTokenId[tokenId] = M;
        }
    }

    // The external logical output may have been saved as a packed NetworkOutput
    // too. Output semantic M is either explicit or inherited from its already
    // identified source tensor. Never derive it from archived B or total capacity.
    if (modelJson.contains("ragged_network_outputs")) {
        const json& entries = modelJson.at("ragged_network_outputs");
        if (!entries.is_array()) throw std::runtime_error("ragged_network_outputs must be an array");
        for (const json& entry : entries) {
            const std::string name = entry.at("name").get<std::string>();
            const std::string outputName = entry.at("values_output_name").get<std::string>();
            const json& layer = sourceLayer(outputsByName, outputName, "values NetworkOutput");
            const uint64_t id = entry.at("values_tensor_id").get<uint64_t>();
            if (layer.at("feature_output").at("id").get<uint64_t>() != id)
                throw std::runtime_error("Ragged output has inconsistent original tensor ID: " + name);
            const uint64_t inputId = layer.at("feature_input").at("id").get<uint64_t>();
            const auto inherited = logicalBoundaryDimensionsOnLoad(inputId);
            uint64_t M = 0;
            if (entry.contains("max_values_per_row")) M = entry.at("max_values_per_row").get<uint64_t>();
            else if (inherited.has_value()) M = inherited->at(0);
            else {
                uint64_t canonicalTokenId = 0;
                if (entry.contains("row_partition_token_tensor_id")) {
                    canonicalTokenId = entry.at("row_partition_token_tensor_id").get<uint64_t>();
                } else if (entry.contains("offsets_output_name")) {
                    const json& offsetsLayer = sourceLayer(outputsByName,
                        entry.at("offsets_output_name").get<std::string>(), "offsets NetworkOutput");
                    canonicalTokenId = offsetsLayer.at("feature_input").at("id").get<uint64_t>();
                }
                if (auto tokenIt = MByCanonicalTokenId.find(canonicalTokenId); tokenIt != MByCanonicalTokenId.end())
                    M = tokenIt->second;
            }
            if (M == 0) throw std::runtime_error("Unrecoverable historical ragged output '" + name +
                "': no independently recoverable semantic M");
            if (M == 0 || (inherited.has_value() && inherited->at(0) != M))
                throw std::runtime_error("Ragged output disagrees with the logical source M: " + name);
            recordDimensions(id, logicalDimensions(layer, M));
            // Pre-RP7 archives materialized an obsolete offsets NetworkOutput.
            // Its original tensor ID remains an alias of the canonical token.
            if (entry.contains("offsets_output_name")) {
                const json& offsetsLayer = sourceLayer(outputsByName,
                    entry.at("offsets_output_name").get<std::string>(), "offsets NetworkOutput");
                const uint64_t offsetsId = entry.at("offsets_tensor_id").get<uint64_t>();
                if (offsetsLayer.at("feature_output").at("id").get<uint64_t>() != offsetsId)
                    throw std::runtime_error("Ragged output has inconsistent offsets tensor ID: " + name);
                recordDimensions(offsetsId, {1});
            }
        }
    }
}

void Network::load(const string &directory) { load(directory, false, "", ""); }

void Network::load(const string &directory, bool allowUnsafeLoadedCudaKernelSource) { load(directory, allowUnsafeLoadedCudaKernelSource, "", ""); }

void Network::load(const string &directory, bool allowUnsafeLoadedCudaKernelSource, const string &trustedCudaKernelPublicKey) {
    load(directory, allowUnsafeLoadedCudaKernelSource, trustedCudaKernelPublicKey, "");
}

void Network::load(const string &directory,
                   bool allowUnsafeLoadedCudaKernelSource,
                   const string &trustedCudaKernelPublicKey,
                   const string &trustedCudaKernelSourceDecryptionKey) {
    allowUnsafeLoadedCudaKernelSourceCompilation_ = allowUnsafeLoadedCudaKernelSource;
    trustedLoadedCudaKernelPublicKey_ = trustedCudaKernelPublicKey;
    trustedLoadedCudaKernelSourceDecryptionKey_ = trustedCudaKernelSourceDecryptionKey;
    // Read the model JSON from the exact archive matching this Network name.
    // Thor intentionally does not fall back to "whatever unique model" is in
    // the directory; callers must name the artifact they intend to load.
    const NetworkArchiveSelection archiveSelection = selectNetworkArchiveForLoad(directory, networkName);
    archiveReader = make_shared<thor_file::TarReader>(archiveSelection.archiveName, directory);
    const string& modelJsonFileName = archiveSelection.modelJsonFileName;
    uint32_t modelJsonNumBytes = archiveReader->getFileSize(modelJsonFileName);
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    ThorImplementation::TensorDescriptor modelJsonTensorDescriptor(ThorImplementation::DataType::UINT8,
                                                                   {modelJsonNumBytes});
    ThorImplementation::Tensor modelJsonStrTensor(cpuPlacement, modelJsonTensorDescriptor);
    archiveReader->registerReadRequest(modelJsonFileName, modelJsonStrTensor);
    archiveReader->executeReadRequests();

    char *jsonStr = modelJsonStrTensor.getMemPtr<char>();  // Not null terminated.
    json modelJson = json::parse(jsonStr, jsonStr + modelJsonNumBytes);
    if (modelJson.contains("seed"))
        seed = modelJson.at("seed").get<uint64_t>();
    const json layers = modelJson["layers"];
    if (!layers.is_array()) {
        throw runtime_error("\"layers\" is not a JSON array");
    }
    // Resolve semantic boundary ownership before importing any NetworkInput or
    // NetworkOutput JSON; later layers must see [M,...] and a [1] token.
    indexRaggedBoundarySourceGeometry(modelJson);
    if (modelJson.contains("default_optimizer"))
        defaultOptimizer = Optimizer::deserialize(archiveReader, modelJson["default_optimizer"], this);

    const size_t firstLoadedLayerIndex = allLayersInNetworkList.size();
    for (const json &layerJson : layers) {
        // printf("%s\n", layerJson.dump(4).c_str());
        Layer::deserialize(archiveReader, layerJson, this);
    }
    cloneSourceKeyByLayerId.clear();
    if (modelJson.contains("clone_source_keys")) {
        const json cloneSourceKeys = modelJson.at("clone_source_keys");
        if (!cloneSourceKeys.is_array()) {
            throw runtime_error("\"clone_source_keys\" is not a JSON array");
        }
        for (const json& entry : cloneSourceKeys) {
            const size_t layerIndex = entry.at("layer_index").get<size_t>();
            const string key = entry.at("key").get<string>();
            const size_t absoluteLayerIndex = firstLoadedLayerIndex + layerIndex;
            if (absoluteLayerIndex >= allLayersInNetworkList.size() || allLayersInNetworkList[absoluteLayerIndex] == nullptr) {
                throw runtime_error("clone_source_keys entry references invalid layer_index " + to_string(layerIndex));
            }
            cloneSourceKeyByLayerId[allLayersInNetworkList[absoluteLayerIndex]->getId()] = key;
        }
    }
    loadedFromArchive = true;

    raggedNetworkInputs.clear();
    if (modelJson.contains("ragged_network_inputs")) {
        const json raggedInputs = modelJson["ragged_network_inputs"];
        if (!raggedInputs.is_array()) {
            throw runtime_error("\"ragged_network_inputs\" is not a JSON array");
        }
        auto loadRaggedInput = [this](const json& raggedInputJson, bool sharedPartition) {
            const string raggedInputVersion = raggedInputJson.at("version").get<string>();
            if (raggedInputVersion != "1.0.0" && raggedInputVersion != "1.1.0" &&
                raggedInputVersion != "1.2.0" && raggedInputVersion != "1.3.0" &&
                raggedInputVersion != "1.4.0") {
                throw runtime_error("Unsupported ragged_network_inputs version: " + raggedInputVersion);
            }
            const bool hasPartitionSource = raggedInputJson.contains("partition_input_name");
            if (hasPartitionSource != sharedPartition) return;
            const string name = raggedInputJson.at("name").get<string>();
            const string valuesInputName = raggedInputJson.at("values_input_name").get<string>();
            const uint64_t valuesTensorId = raggedInputJson.at("values_tensor_id").get<uint64_t>();
            Tensor values = getApiTensorByOriginalId(valuesTensorId);
            if (hasPartitionSource) {
                const string partitionInputName = raggedInputJson.at("partition_input_name").get<string>();
                auto sourceIt = raggedNetworkInputs.find(partitionInputName);
                if (sourceIt == raggedNetworkInputs.end()) {
                    throw runtime_error("Shared ragged input '" + name + "' references missing partition input '" +
                                        partitionInputName + "'.");
                }
                // Old geometry_mode was a writer-side marker, not model state.
                // Shared partition identity is resolved from the canonical owner.
                RaggedTensor raggedTensor = sourceIt->second.raggedTensor.withValues(values);
                registerRaggedNetworkInput(name, raggedTensor, valuesInputName, partitionInputName);
            } else {
                // Both version strings use the same RP7 partition-token grammar.
                // Neither selects an execution-time batch geometry.
                const bool rp7Boundary = raggedInputVersion == "1.3.0" || raggedInputVersion == "1.4.0";
                const uint64_t partitionTokenTensorId = rp7Boundary
                    ? raggedInputJson.at("row_partition_token_tensor_id").get<uint64_t>()
                    : raggedInputJson.at("offsets_tensor_id").get<uint64_t>();
                Tensor partitionToken = getApiTensorByOriginalId(partitionTokenTensorId);
                // Old versions are alternate syntaxes, never fixed model modes.
                // Source tensor dimensions were normalized before any layer load.
                if (!raggedInputJson.contains("max_values_per_row")) {
                    throw runtime_error("Unrecoverable historical ragged input: missing semantic M");
                }
                RaggedTensor raggedTensor = RaggedTensor::logical(
                    values, partitionToken, raggedInputJson.at("max_values_per_row").get<uint64_t>());
                // For pre-RP7 archives partitionToken is the old public .offsets
                // NetworkInput. registerRaggedNetworkInput discovers its owning input layer and
                // treats it as a topology token; placement deliberately does not stamp it.
                registerRaggedNetworkInput(name, raggedTensor, valuesInputName);
            }
        };
        for (const json& raggedInputJson : raggedInputs) loadRaggedInput(raggedInputJson, /*sharedPartition=*/false);
        for (const json& raggedInputJson : raggedInputs) loadRaggedInput(raggedInputJson, /*sharedPartition=*/true);
    }

    raggedNetworkOutputs.clear();
    if (modelJson.contains("ragged_network_outputs")) {
        const json raggedOutputs = modelJson["ragged_network_outputs"];
        if (!raggedOutputs.is_array()) {
            throw runtime_error("\"ragged_network_outputs\" is not a JSON array");
        }
        for (const json& raggedOutputJson : raggedOutputs) {
            const string raggedOutputVersion = raggedOutputJson.at("version").get<string>();
            if (raggedOutputVersion != "1.0.0" && raggedOutputVersion != "1.1.0" &&
                raggedOutputVersion != "1.2.0" && raggedOutputVersion != "1.3.0") {
                throw runtime_error("Unsupported ragged_network_outputs version: " + raggedOutputVersion);
            }
            const string name = raggedOutputJson.at("name").get<string>();
            const string valuesOutputName = raggedOutputJson.at("values_output_name").get<string>();
            const uint64_t valuesTensorId = raggedOutputJson.at("values_tensor_id").get<uint64_t>();
            Tensor values = getApiTensorByOriginalId(valuesTensorId);

            if (raggedOutputVersion == "1.2.0" || raggedOutputVersion == "1.3.0") {
                const uint64_t partitionTokenTensorId =
                    raggedOutputJson.at("row_partition_token_tensor_id").get<uint64_t>();
                Tensor partitionToken = getApiTensorByOriginalId(partitionTokenTensorId);
                RaggedTensor raggedTensor = RaggedTensor::logical(
                    values, partitionToken, values.getDimensions().at(0));
                if (raggedOutputJson.contains("max_values_per_row") &&
                    raggedOutputJson.at("max_values_per_row").get<uint64_t>() != raggedTensor.getMaxValuesPerRow()) {
                    throw runtime_error("Ragged output semantic M does not match its logical values tensor");
                }
                registerRaggedNetworkOutput(name, raggedTensor, valuesOutputName);
            } else {
                const string offsetsOutputName = raggedOutputJson.at("offsets_output_name").get<string>();
                const uint64_t offsetsTensorId = raggedOutputJson.at("offsets_tensor_id").get<uint64_t>();
                Tensor offsets = getApiTensorByOriginalId(offsetsTensorId);
                RaggedTensor raggedTensor = RaggedTensor::logical(
                    values, offsets, values.getDimensions().at(0));
                if (raggedOutputJson.contains("max_values_per_row") &&
                    raggedOutputJson.at("max_values_per_row").get<uint64_t>() != raggedTensor.getMaxValuesPerRow()) {
                    throw runtime_error("Ragged output semantic M does not match its logical values tensor");
                }
                registerRaggedNetworkOutput(name, raggedTensor, valuesOutputName);
                THOR_THROW_IF_FALSE(raggedNetworkOutputs.at(name).legacyOffsetsOutputName == offsetsOutputName);
            }
        }
    }
    loadingLogicalBoundaryDimensions_.clear();
}



std::vector<std::shared_ptr<NetworkInput>> Network::getExternalNetworkInputs() const {
    std::vector<std::shared_ptr<NetworkInput>> inputs;
    inputs.reserve(allLayersInNetworkList.size());
    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(layer);
        if (input == nullptr || !input->isExternal() || input->hasPassThroughSource() ||
            isRaggedPartitionTokenInputName(input->getName())) {
            continue;
        }
        inputs.push_back(std::move(input));
    }
    return inputs;
}

std::vector<std::string> Network::getExternalNetworkInputNames() const {
    std::vector<std::string> names;
    std::set<std::string> emittedNames;
    for (const std::shared_ptr<NetworkInput>& input : getExternalNetworkInputs()) {
        const std::string logicalName = logicalExternalInputName(input->getName());
        if (emittedNames.insert(logicalName).second) {
            names.push_back(logicalName);
        }
    }
    return names;
}

std::vector<std::string> Network::getInferenceNetworkInputNames() {
    // Build the same inference-only graph view used by place(..., inferenceOnly=true).
    // For saved training artifacts this prunes loss roots and label-only inputs, so
    // deployable ensemble manifests do not advertise labels as inference inputs.
    const StatusCode status = evaluateGraph(/*inferenceOnly=*/true);
    if (status != StatusCode::SUCCESS) {
        throw std::runtime_error("Unable to evaluate inference graph while collecting network input names:\n" +
                                 graphValidationFailureMessage(status));
    }

    std::vector<std::string> names;
    std::set<std::string> emittedNames;
    const uint32_t numLayers = getNumLayers();
    names.reserve(numLayers);
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(getLayer(i));
        if (input == nullptr || !input->getFeatureOutput().has_value()) {
            continue;
        }
        const Tensor outputTensor = input->getFeatureOutput().value();
        if (allTensors.count(outputTensor) == 0) {
            continue;
        }
        auto driverIt = apiTensorToApiDrivingLayer.find(outputTensor);
        if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second != input) {
            continue;
        }
        auto loadingIt = apiTensorToApiLoadingLayers.find(outputTensor);
        if (loadingIt == apiTensorToApiLoadingLayers.end() || loadingIt->second.empty()) {
            continue;
        }
        const std::string logicalName = logicalExternalInputName(input->getName());
        if (emittedNames.insert(logicalName).second) {
            names.push_back(logicalName);
        }
    }
    return names;
}

std::vector<std::string> Network::getRequiredNetworkInputNamesForOutputs(
    const std::vector<std::string>& outputNames,
    bool inferenceOnly) {
    if (outputNames.empty()) {
        return {};
    }

    // Public boundary queries remain fail-fast: validate the requested graph mode
    // before consulting the graph indexes. Internal report discovery validates once
    // and reuses the same indexes for every exposed report.
    const StatusCode status = evaluateGraph(inferenceOnly);
    if (status != StatusCode::SUCCESS) {
        throw std::runtime_error("Unable to evaluate " + std::string(inferenceOnly ? "inference" : "training") +
                                 " graph while collecting required network input names for outputs:\n" +
                                 graphValidationFailureMessage(status));
    }

    return collectRequiredNetworkInputNamesForOutputsFromCurrentGraph(outputNames);
}

std::vector<std::string> Network::collectRequiredNetworkInputNamesForOutputsFromCurrentGraph(
    const std::vector<std::string>& outputNames,
    ReportDiscoveryTraversalCache* traversalCache) {
    if (outputNames.empty()) {
        return {};
    }

    ReportDiscoveryTraversalCache localTraversalCache;
    if (traversalCache == nullptr) {
        traversalCache = &localTraversalCache;
    }

    std::map<std::string, Tensor> outputTensorByName;
    const uint32_t numLayers = getNumLayers();
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(getLayer(i));
        if (output == nullptr || !output->getFeatureInput().has_value()) {
            continue;
        }
        outputTensorByName[output->getName()] = output->getFeatureInput().value();
    }

    std::set<Tensor> visitingTensors;
    std::function<const std::set<std::string>&(const Tensor&)> requiredInputsForTensor =
        [&](const Tensor& tensor) -> const std::set<std::string>& {
        auto memoIt = traversalCache->requiredInputNamesByTensor.find(tensor);
        if (memoIt != traversalCache->requiredInputNamesByTensor.end()) {
            return memoIt->second;
        }
        if (!visitingTensors.insert(tensor).second) {
            throw std::runtime_error("Encountered a cycle while collecting required inputs for output-bounded subgraph.");
        }

        std::set<std::string> requiredInputNames;
        auto driverIt = apiTensorToApiDrivingLayer.find(tensor);
        if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second == nullptr) {
            throw std::runtime_error("Unable to find a driving layer while collecting required inputs for tensor " +
                                     std::to_string(tensor.getOriginalId()) + ".");
        }

        std::shared_ptr<Layer> driver = driverIt->second;
        std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(driver);
        if (input != nullptr) {
            requiredInputNames.insert(logicalExternalInputName(input->getName()));
        } else if (std::dynamic_pointer_cast<NetworkOutput>(driver) != nullptr) {
            throw std::runtime_error("Encountered a NetworkOutput as a tensor driver while collecting required inputs.");
        } else {
            auto inputsIt = apiLayerToApiInputTensors.find(driver);
            if (inputsIt != apiLayerToApiInputTensors.end()) {
                for (const Tensor& inputTensor : inputsIt->second) {
                    const std::set<std::string>& upstreamInputs = requiredInputsForTensor(inputTensor);
                    requiredInputNames.insert(upstreamInputs.begin(), upstreamInputs.end());
                }
            }
        }

        visitingTensors.erase(tensor);
        auto [insertedIt, inserted] = traversalCache->requiredInputNamesByTensor.emplace(tensor, std::move(requiredInputNames));
        (void)inserted;
        return insertedIt->second;
    };

    std::set<std::string> requiredInputNames;
    auto addRequiredInputsForTensor = [&](const Tensor& tensor) {
        const std::set<std::string>& tensorInputNames = requiredInputsForTensor(tensor);
        requiredInputNames.insert(tensorInputNames.begin(), tensorInputNames.end());
    };

    for (const std::string& outputName : outputNames) {
        auto raggedOutputIt = raggedNetworkOutputs.find(outputName);
        if (raggedOutputIt != raggedNetworkOutputs.end()) {
            auto valuesIt = outputTensorByName.find(raggedOutputIt->second.valuesOutputName);
            if (valuesIt == outputTensorByName.end()) {
                throw std::runtime_error("RaggedNetworkOutput '" + outputName +
                                         "' is missing its values NetworkOutput component.");
            }
            addRequiredInputsForTensor(valuesIt->second);
            continue;
        }

        auto outputIt = outputTensorByName.find(outputName);
        if (outputIt == outputTensorByName.end()) {
            throw std::runtime_error("Unable to find NetworkOutput '" + outputName +
                                     "' while collecting required input names for network '" + getNetworkName() + "'.");
        }
        addRequiredInputsForTensor(outputIt->second);
    }

    std::vector<std::string> names;
    names.reserve(requiredInputNames.size());
    std::set<std::string> emittedNames;
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(getLayer(i));
        if (input == nullptr) {
            continue;
        }
        const std::string logicalName = logicalExternalInputName(input->getName());
        if (requiredInputNames.count(logicalName) == 0 || !emittedNames.insert(logicalName).second) {
            continue;
        }
        names.push_back(logicalName);
    }
    return names;
}

std::vector<std::string> Network::getTrainingOnlyNetworkInputNames() {
    // Identify training-only inputs structurally instead of relying on archive-time
    // inference pruning.  The original in-memory training graph is not
    // loadedFromArchive, so evaluateGraph(inferenceOnly=true) intentionally leaves
    // loss roots in place there.  A training-only input is one whose value is used
    // only by loss/metric label-style inputs, possibly through pure transform layers
    // such as type conversions or reshapes.
    rebuildApiGraphIndexes(/*inferenceOnly=*/false);

    std::map<Tensor, bool> memo;
    std::set<Tensor> visiting;
    std::function<bool(const Tensor&)> tensorFeedsOnlyTrainingLabelConsumers = [&](const Tensor& tensor) -> bool {
        auto memoIt = memo.find(tensor);
        if (memoIt != memo.end()) {
            return memoIt->second;
        }
        if (visiting.count(tensor) != 0) {
            memo[tensor] = false;
            return false;
        }
        visiting.insert(tensor);

        auto loadingIt = apiTensorToApiLoadingLayers.find(tensor);
        if (loadingIt == apiTensorToApiLoadingLayers.end() || loadingIt->second.empty()) {
            visiting.erase(tensor);
            memo[tensor] = false;
            return false;
        }

        bool result = true;
        for (const std::shared_ptr<Layer>& consumer : loadingIt->second) {
            if (std::dynamic_pointer_cast<NetworkOutput>(consumer) != nullptr) {
                result = false;
                break;
            }

            std::shared_ptr<MultiInputCustomLoss> multiInputCustomLoss = std::dynamic_pointer_cast<MultiInputCustomLoss>(consumer);
            if (multiInputCustomLoss != nullptr) {
                bool isAuxiliaryLossInput = false;
                for (const MultiInputCustomLoss::InputSpec& inputSpec : multiInputCustomLoss->getInputs()) {
                    if (inputSpec.tensor == tensor) {
                        isAuxiliaryLossInput = !inputSpec.isDifferentiable();
                        break;
                    }
                }
                if (!isAuxiliaryLossInput) {
                    result = false;
                    break;
                }
                continue;
            }

            std::shared_ptr<Loss> loss = std::dynamic_pointer_cast<Loss>(consumer);
            if (loss != nullptr) {
                const int connectionType = loss->getConnectionType(tensor);
                if (connectionType != static_cast<int>(ThorImplementation::Loss::ConnectionType::LABELS)) {
                    result = false;
                    break;
                }
                continue;
            }

            std::shared_ptr<Metric> metric = std::dynamic_pointer_cast<Metric>(consumer);
            if (metric != nullptr) {
                const int connectionType = metric->getConnectionType(tensor);
                if (connectionType != static_cast<int>(ThorImplementation::Metric::ConnectionType::LABELS)) {
                    result = false;
                    break;
                }
                continue;
            }

            auto outputsIt = apiLayerToApiOutputTensors.find(consumer);
            if (outputsIt == apiLayerToApiOutputTensors.end() || outputsIt->second.empty()) {
                result = false;
                break;
            }
            for (const Tensor& outputTensor : outputsIt->second) {
                if (!tensorFeedsOnlyTrainingLabelConsumers(outputTensor)) {
                    result = false;
                    break;
                }
            }
            if (!result) {
                break;
            }
        }

        visiting.erase(tensor);
        memo[tensor] = result;
        return result;
    };

    std::vector<std::string> names;
    const uint32_t numLayers = getNumLayers();
    names.reserve(numLayers);
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(getLayer(i));
        if (input == nullptr || !input->getFeatureOutput().has_value()) {
            continue;
        }
        if (tensorFeedsOnlyTrainingLabelConsumers(input->getFeatureOutput().value())) {
            names.push_back(logicalExternalInputName(input->getName()));
        }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

NetworkTrainingValidationSnapshot Network::validateTrainingGraphAndCollectReports() {
    const auto reportValidationStart = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "INFO Thor training graph/report validation starting: network=%s layers=%u\n",
                 getNetworkName().c_str(),
                 getNumLayers());
    std::fflush(stderr);

    const auto graphValidationStart = std::chrono::steady_clock::now();
    const StatusCode validationStatus = evaluateGraph(/*inferenceOnly=*/false);
    if (validationStatus != StatusCode::SUCCESS) {
        throw std::runtime_error("Unable to evaluate training graph while collecting report metadata:\n" +
                                 graphValidationFailureMessage(validationStatus));
    }
    const double graphValidationElapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - graphValidationStart).count();
    std::fprintf(stderr,
                 "INFO Thor training graph validated: network=%s elapsed_ms=%.1f\n",
                 getNetworkName().c_str(),
                 graphValidationElapsedMs);
    std::fflush(stderr);

    NetworkTrainingValidationSnapshot snapshot;
    ReportDiscoveryTraversalCache traversalCache;

    const auto lossDiscoveryStart = std::chrono::steady_clock::now();
    snapshot.reportableLosses = collectReportableLossesFromCurrentGraph(&traversalCache);
    const double lossDiscoveryElapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lossDiscoveryStart).count();
    std::fprintf(stderr,
                 "INFO Thor reportable loss discovery completed: network=%s losses=%zu elapsed_ms=%.1f\n",
                 getNetworkName().c_str(),
                 snapshot.reportableLosses.size(),
                 lossDiscoveryElapsedMs);
    std::fflush(stderr);

    const auto metricDiscoveryStart = std::chrono::steady_clock::now();
    snapshot.reportableMetrics = collectReportableMetricsFromCurrentGraph(&traversalCache);
    const double metricDiscoveryElapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - metricDiscoveryStart).count();
    const double reportValidationElapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - reportValidationStart).count();
    std::fprintf(stderr,
                 "INFO Thor reportable metric discovery completed: network=%s metrics=%zu elapsed_ms=%.1f\n",
                 getNetworkName().c_str(),
                 snapshot.reportableMetrics.size(),
                 metricDiscoveryElapsedMs);
    std::fprintf(stderr,
                 "INFO Thor training graph/report validation completed: network=%s losses=%zu metrics=%zu elapsed_ms=%.1f\n",
                 getNetworkName().c_str(),
                 snapshot.reportableLosses.size(),
                 snapshot.reportableMetrics.size(),
                 reportValidationElapsedMs);
    std::fflush(stderr);
    return snapshot;
}

std::vector<NetworkLossReference> Network::getReportableLosses() {
    const StatusCode validationStatus = evaluateGraph(/*inferenceOnly=*/false);
    if (validationStatus != StatusCode::SUCCESS) {
        throw std::runtime_error("Unable to evaluate training graph while collecting reportable losses:\n" +
                                 graphValidationFailureMessage(validationStatus));
    }
    ReportDiscoveryTraversalCache traversalCache;
    return collectReportableLossesFromCurrentGraph(&traversalCache);
}

std::vector<NetworkLossReference> Network::collectReportableLossesFromCurrentGraph(
    ReportDiscoveryTraversalCache* traversalCache) {
    ReportDiscoveryTraversalCache localTraversalCache;
    if (traversalCache == nullptr) {
        traversalCache = &localTraversalCache;
    }
    // Reportable loss discovery is based on actual Loss layers that the user
    // explicitly exposes through NetworkOutput.  A loss can remain reportable
    // for the source network even when its prediction tensor is an internal
    // hidden/intermediate tensor that cannot be remapped in a composed ensemble
    // evaluator.  Composition-time reporting decides whether that loss exists
    // for that composition.
    auto dependsOnModelSpecificParameters = [&](const Tensor& tensor) -> bool {
        std::set<Tensor> visiting;
        std::function<bool(const Tensor&)> visit = [&](const Tensor& current) -> bool {
            auto memoIt = traversalCache->modelSpecificParameterDependencyByTensor.find(current);
            if (memoIt != traversalCache->modelSpecificParameterDependencyByTensor.end()) {
                return memoIt->second;
            }
            if (visiting.count(current) != 0) {
                return false;
            }
            visiting.insert(current);

            bool depends = false;
            auto driverIt = apiTensorToApiDrivingLayer.find(current);
            if (driverIt != apiTensorToApiDrivingLayer.end() && driverIt->second != nullptr) {
                std::shared_ptr<Layer> driver = driverIt->second;
                depends = hasModelSpecificParameters(driver);
                if (!depends) {
                    auto inputsIt = apiLayerToApiInputTensors.find(driver);
                    if (inputsIt != apiLayerToApiInputTensors.end()) {
                        for (const Tensor& upstream : inputsIt->second) {
                            if (visit(upstream)) {
                                depends = true;
                                break;
                            }
                        }
                    }
                }
            }

            visiting.erase(current);
            traversalCache->modelSpecificParameterDependencyByTensor[current] = depends;
            return depends;
        };
        return visit(tensor);
    };

    auto sourceNetworkInputName = [&](const Tensor& tensor) -> std::optional<std::string> {
        std::set<Tensor> visiting;
        std::function<std::optional<std::string>(const Tensor&)> visit = [&](const Tensor& current) -> std::optional<std::string> {
            auto memoIt = traversalCache->sourceNetworkInputNameByTensor.find(current);
            if (memoIt != traversalCache->sourceNetworkInputNameByTensor.end()) {
                return memoIt->second;
            }
            if (visiting.count(current) != 0) {
                return std::nullopt;
            }
            visiting.insert(current);

            if (dependsOnModelSpecificParameters(current)) {
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }

            std::optional<std::string> result;
            auto driverIt = apiTensorToApiDrivingLayer.find(current);
            if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second == nullptr) {
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }
            std::shared_ptr<Layer> driver = driverIt->second;
            std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(driver);
            if (input != nullptr) {
                result = logicalExternalInputName(input->getName());
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = result;
                return result;
            }
            if (hasModelSpecificParameters(driver)) {
                // A source-only report may clone pure input transforms from the
                // reference graph, but it must not silently use one member's model
                // parameters in place of an ensemble-averaged semantic source.
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }

            auto inputsIt = apiLayerToApiInputTensors.find(driver);
            if (inputsIt == apiLayerToApiInputTensors.end() || inputsIt->second.empty()) {
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }
            std::optional<std::string> found;
            for (const Tensor& upstream : inputsIt->second) {
                std::optional<std::string> candidate = visit(upstream);
                if (!candidate.has_value()) {
                    continue;
                }
                if (found.has_value() && found.value() != candidate.value()) {
                    visiting.erase(current);
                    traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                    return std::nullopt;
                }
                found = candidate;
            }
            visiting.erase(current);
            traversalCache->sourceNetworkInputNameByTensor[current] = found;
            return found;
        };
        return visit(tensor);
    };

    std::map<Tensor, std::vector<std::string>> outputNamesByTensor;
    const uint32_t numLayers = getNumLayers();
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(getLayer(i));
        if (output == nullptr || !output->isExternal()) {
            continue;
        }
        std::optional<Tensor> outputTensor = output->getFeatureInput();
        if (!outputTensor.has_value()) {
            outputTensor = output->getFeatureOutput();
        }
        if (!outputTensor.has_value()) {
            continue;
        }
        outputNamesByTensor[outputTensor.value()].push_back(output->getName());
    }

    auto addUniqueName = [](std::vector<std::string>& names, const std::string& name) {
        if (std::find(names.begin(), names.end(), name) == names.end()) {
            names.push_back(name);
        }
    };

    std::map<uint64_t, std::vector<std::string>> lossNamesByLayerId;
    std::map<Tensor, std::set<uint64_t>> reachableLossLayerIdsByTensor;
    std::set<Tensor> reachableLossVisiting;
    std::function<const std::set<uint64_t>&(const Tensor&)> reachableLossLayerIds =
        [&](const Tensor& current) -> const std::set<uint64_t>& {
        auto memoIt = reachableLossLayerIdsByTensor.find(current);
        if (memoIt != reachableLossLayerIdsByTensor.end()) {
            return memoIt->second;
        }
        if (!reachableLossVisiting.insert(current).second) {
            static const std::set<uint64_t> noLosses;
            return noLosses;
        }

        std::set<uint64_t> lossLayerIds;
        auto driverIt = apiTensorToApiDrivingLayer.find(current);
        if (driverIt != apiTensorToApiDrivingLayer.end() && driverIt->second != nullptr) {
            std::shared_ptr<Layer> driver = driverIt->second;
            std::shared_ptr<Loss> lossDriver = std::dynamic_pointer_cast<Loss>(driver);
            if (lossDriver != nullptr) {
                // A loss's probabilities output (the fused cross-entropy losses, where consumed) is a prediction, not a
                // report of that loss: an output of it names no loss.
                const std::optional<Tensor> probabilities = lossDriver->getProbabilitiesOutput();
                if (!probabilities.has_value() || current != probabilities.value()) lossLayerIds.insert(lossDriver->getId());
            } else {
                auto inputsIt = apiLayerToApiInputTensors.find(driver);
                if (inputsIt != apiLayerToApiInputTensors.end()) {
                    for (const Tensor& upstream : inputsIt->second) {
                        const std::set<uint64_t>& upstreamLosses = reachableLossLayerIds(upstream);
                        lossLayerIds.insert(upstreamLosses.begin(), upstreamLosses.end());
                    }
                }
            }
        }

        reachableLossVisiting.erase(current);
        auto [insertedIt, inserted] = reachableLossLayerIdsByTensor.emplace(current, std::move(lossLayerIds));
        (void)inserted;
        return insertedIt->second;
    };
    auto addLossOutputNameForTensor = [&](const Tensor& tensor, const std::string& outputName) {
        for (uint64_t lossLayerId : reachableLossLayerIds(tensor)) {
            addUniqueName(lossNamesByLayerId[lossLayerId], outputName);
        }
    };

    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(getLayer(i));
        if (output == nullptr || !output->isExternal()) {
            continue;
        }
        std::optional<Tensor> outputTensor = output->getFeatureInput();
        if (!outputTensor.has_value()) {
            outputTensor = output->getFeatureOutput();
        }
        if (!outputTensor.has_value()) {
            continue;
        }
        addLossOutputNameForTensor(outputTensor.value(), output->getName());
    }
    auto predictionOutputNamesForTensor = [&](const Tensor& tensor) -> std::vector<std::string> {
        std::set<Tensor> visiting;
        std::function<std::vector<std::string>(const Tensor&)> visit = [&](const Tensor& current) -> std::vector<std::string> {
            auto memoIt = traversalCache->predictionOutputNamesByTensor.find(current);
            if (memoIt != traversalCache->predictionOutputNamesByTensor.end()) {
                return memoIt->second;
            }
            if (visiting.count(current) != 0) {
                return {};
            }
            visiting.insert(current);

            std::vector<std::string> names;

            auto outputIt = outputNamesByTensor.find(current);
            if (outputIt != outputNamesByTensor.end()) {
                for (const std::string& outputName : outputIt->second) {
                    addUniqueName(names, outputName);
                }
                visiting.erase(current);
                traversalCache->predictionOutputNamesByTensor[current] = names;
                return names;
            }

            auto driverIt = apiTensorToApiDrivingLayer.find(current);
            if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second == nullptr) {
                visiting.erase(current);
                traversalCache->predictionOutputNamesByTensor[current] = names;
                return names;
            }
            std::shared_ptr<Layer> driver = driverIt->second;
            if (std::dynamic_pointer_cast<NetworkInput>(driver) != nullptr || std::dynamic_pointer_cast<Loss>(driver) != nullptr ||
                std::dynamic_pointer_cast<Metric>(driver) != nullptr) {
                visiting.erase(current);
                traversalCache->predictionOutputNamesByTensor[current] = names;
                return names;
            }

            auto inputsIt = apiLayerToApiInputTensors.find(driver);
            if (inputsIt != apiLayerToApiInputTensors.end()) {
                for (const Tensor& upstream : inputsIt->second) {
                    for (const std::string& outputName : visit(upstream)) {
                        addUniqueName(names, outputName);
                    }
                }
            }
            visiting.erase(current);
            traversalCache->predictionOutputNamesByTensor[current] = names;
            return names;
        };
        return visit(tensor);
    };

    std::vector<NetworkLossReference> references;
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<Loss> loss = std::dynamic_pointer_cast<Loss>(getLayer(i));
        if (loss == nullptr) {
            continue;
        }

        Tensor predictions;
        bool predictionsAreLossProbabilities = false;
        std::optional<Tensor> labels;
        std::optional<Tensor> exampleWeights;
        std::shared_ptr<MultiInputCustomLoss> multiInputCustomLoss = std::dynamic_pointer_cast<MultiInputCustomLoss>(loss);
        if (multiInputCustomLoss != nullptr) {
            try {
                predictions = multiInputCustomLoss->getPredictions();
            } catch (const std::exception&) {
                continue;
            }
            for (const MultiInputCustomLoss::InputSpec& input : multiInputCustomLoss->getInputs()) {
                if (input.isDifferentiable()) {
                    continue;
                }
                if (input.name == "labels") {
                    labels = input.tensor;
                } else if (input.name == "example_weights") {
                    exampleWeights = input.tensor;
                }
            }
            if (!labels.has_value()) {
                continue;
            }
        } else {
            try {
                // A loss on logits that stores their softmax (the fused cross-entropy losses): where that probabilities
                // output is exposed it is the cut point, so an ensemble averages the probabilities (a mixture of the
                // members; the predictions it reports) and rebuilds the loss on their log. Otherwise the cut is
                // upstream of the logits, as for any other loss.
                const std::optional<Tensor> probabilities = loss->getProbabilitiesOutput();
                if (probabilities.has_value() && outputNamesByTensor.count(probabilities.value()) != 0) {
                    predictions = probabilities.value();
                    predictionsAreLossProbabilities = true;
                } else {
                    predictions = probabilities.has_value() ? loss->getFeatureInput().value() : loss->getPredictions();
                }
                labels = loss->getLabels();
            } catch (const std::exception&) {
                continue;
            }
            exampleWeights = loss->getExampleWeights();
        }

        std::vector<std::string> lossNames;
        auto lossNamesIt = lossNamesByLayerId.find(loss->getId());
        if (lossNamesIt != lossNamesByLayerId.end()) {
            lossNames = lossNamesIt->second;
        }
        if (lossNames.empty()) {
            // Only user-exposed graph losses are reportable.  Do not synthesize
            // report names for unexposed Loss layers.
            continue;
        }

        const std::vector<std::string> predictionOutputNames = predictionOutputNamesForTensor(predictions);
        std::optional<std::string> labelInputName = sourceNetworkInputName(labels.value());
        if (!labelInputName.has_value()) {
            continue;
        }

        std::optional<std::string> weightInputName;
        if (exampleWeights.has_value()) {
            weightInputName = sourceNetworkInputName(exampleWeights.value());
        }

        const double lossWeight = static_cast<double>(loss->getLossWeight().value_or(1.0f));

        std::optional<double> quantile;
        std::shared_ptr<QuantileLoss> quantileLoss = std::dynamic_pointer_cast<QuantileLoss>(loss);
        if (quantileLoss != nullptr) {
            quantile = static_cast<double>(quantileLoss->getQuantile());
        }

        std::vector<std::string> predictionReportSources = predictionOutputNames;
        if (predictionReportSources.empty()) {
            // The loss itself is explicitly exposed, but its prediction side is
            // not an exposed NetworkOutput.  Keep it reportable for the source
            // network; composed ensemble evaluators will skip it because there is
            // no averaged prediction tensor to remap.
            predictionReportSources.push_back("");
        }

        for (const std::string& outputName : predictionReportSources) {
            for (const std::string& lossName : lossNames) {
                NetworkLossReference reference;
                reference.lossName = lossName;
                reference.predictionOutputName = outputName;
                reference.targetInputName = labelInputName.value();
                reference.weightInputName = weightInputName;
                reference.lossLayerType = loss->getLayerType();
                reference.lossWeight = lossWeight;
                reference.quantile = quantile;
                reference.predictionsAreLossProbabilities = predictionsAreLossProbabilities && !outputName.empty();
                references.push_back(std::move(reference));
            }
        }
    }

    std::map<std::string, std::vector<std::string>> requiredInputsByLossName;
    for (NetworkLossReference& reference : references) {
        auto [it, inserted] = requiredInputsByLossName.emplace(reference.lossName, std::vector<std::string>{});
        if (inserted) {
            it->second = collectRequiredNetworkInputNamesForOutputsFromCurrentGraph({reference.lossName}, traversalCache);
            std::sort(it->second.begin(), it->second.end());
        }
        reference.requiredInputNames = it->second;
    }

    std::sort(references.begin(), references.end(), [](const NetworkLossReference& lhs, const NetworkLossReference& rhs) {
        if (lhs.lossName != rhs.lossName) {
            return lhs.lossName < rhs.lossName;
        }
        if (lhs.predictionOutputName != rhs.predictionOutputName) {
            return lhs.predictionOutputName < rhs.predictionOutputName;
        }
        if (lhs.targetInputName != rhs.targetInputName) {
            return lhs.targetInputName < rhs.targetInputName;
        }
        if (lhs.lossLayerType != rhs.lossLayerType) {
            return lhs.lossLayerType < rhs.lossLayerType;
        }
        if (lhs.weightInputName != rhs.weightInputName) {
            return lhs.weightInputName < rhs.weightInputName;
        }
        if (lhs.requiredInputNames != rhs.requiredInputNames) {
            return lhs.requiredInputNames < rhs.requiredInputNames;
        }
        return lhs.quantile < rhs.quantile;
    });
    return references;
}

std::vector<NetworkMetricReference> Network::getReportableMetrics() {
    const StatusCode validationStatus = evaluateGraph(/*inferenceOnly=*/false);
    if (validationStatus != StatusCode::SUCCESS) {
        throw std::runtime_error("Unable to evaluate training graph while collecting reportable metrics:\n" +
                                 graphValidationFailureMessage(validationStatus));
    }
    ReportDiscoveryTraversalCache traversalCache;
    return collectReportableMetricsFromCurrentGraph(&traversalCache);
}

std::vector<NetworkMetricReference> Network::collectReportableMetricsFromCurrentGraph(
    ReportDiscoveryTraversalCache* traversalCache) {
    ReportDiscoveryTraversalCache localTraversalCache;
    if (traversalCache == nullptr) {
        traversalCache = &localTraversalCache;
    }
    auto dependsOnModelSpecificParameters = [&](const Tensor& tensor) -> bool {
        std::set<Tensor> visiting;
        std::function<bool(const Tensor&)> visit = [&](const Tensor& current) -> bool {
            auto memoIt = traversalCache->modelSpecificParameterDependencyByTensor.find(current);
            if (memoIt != traversalCache->modelSpecificParameterDependencyByTensor.end()) {
                return memoIt->second;
            }
            if (visiting.count(current) != 0) {
                return false;
            }
            visiting.insert(current);

            bool depends = false;
            auto driverIt = apiTensorToApiDrivingLayer.find(current);
            if (driverIt != apiTensorToApiDrivingLayer.end() && driverIt->second != nullptr) {
                std::shared_ptr<Layer> driver = driverIt->second;
                depends = hasModelSpecificParameters(driver);
                if (!depends) {
                    auto inputsIt = apiLayerToApiInputTensors.find(driver);
                    if (inputsIt != apiLayerToApiInputTensors.end()) {
                        for (const Tensor& upstream : inputsIt->second) {
                            if (visit(upstream)) {
                                depends = true;
                                break;
                            }
                        }
                    }
                }
            }

            visiting.erase(current);
            traversalCache->modelSpecificParameterDependencyByTensor[current] = depends;
            return depends;
        };
        return visit(tensor);
    };

    auto sourceNetworkInputName = [&](const Tensor& tensor) -> std::optional<std::string> {
        std::set<Tensor> visiting;
        std::function<std::optional<std::string>(const Tensor&)> visit = [&](const Tensor& current) -> std::optional<std::string> {
            auto memoIt = traversalCache->sourceNetworkInputNameByTensor.find(current);
            if (memoIt != traversalCache->sourceNetworkInputNameByTensor.end()) {
                return memoIt->second;
            }
            if (visiting.count(current) != 0) {
                return std::nullopt;
            }
            visiting.insert(current);

            if (dependsOnModelSpecificParameters(current)) {
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }

            auto driverIt = apiTensorToApiDrivingLayer.find(current);
            if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second == nullptr) {
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }
            std::shared_ptr<Layer> driver = driverIt->second;
            std::shared_ptr<NetworkInput> input = std::dynamic_pointer_cast<NetworkInput>(driver);
            if (input != nullptr) {
                const std::string name = logicalExternalInputName(input->getName());
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = name;
                return name;
            }
            if (hasModelSpecificParameters(driver)) {
                // A source-only report may clone pure input transforms from the
                // reference graph, but it must not silently use one member's model
                // parameters in place of an ensemble-averaged semantic source.
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }

            auto inputsIt = apiLayerToApiInputTensors.find(driver);
            if (inputsIt == apiLayerToApiInputTensors.end() || inputsIt->second.empty()) {
                visiting.erase(current);
                traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                return std::nullopt;
            }
            std::optional<std::string> found;
            for (const Tensor& upstream : inputsIt->second) {
                std::optional<std::string> candidate = visit(upstream);
                if (!candidate.has_value()) {
                    continue;
                }
                if (found.has_value() && found.value() != candidate.value()) {
                    visiting.erase(current);
                    traversalCache->sourceNetworkInputNameByTensor[current] = std::nullopt;
                    return std::nullopt;
                }
                found = candidate;
            }
            visiting.erase(current);
            traversalCache->sourceNetworkInputNameByTensor[current] = found;
            return found;
        };
        return visit(tensor);
    };

    std::map<Tensor, std::vector<std::string>> outputNamesByTensor;
    const uint32_t numLayers = getNumLayers();
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(getLayer(i));
        if (output == nullptr || !output->isExternal()) {
            continue;
        }
        std::optional<Tensor> outputTensor = output->getFeatureInput();
        if (!outputTensor.has_value()) {
            outputTensor = output->getFeatureOutput();
        }
        if (!outputTensor.has_value()) {
            continue;
        }
        outputNamesByTensor[outputTensor.value()].push_back(output->getName());
    }

    auto addUniqueName = [](std::vector<std::string>& names, const std::string& name) {
        if (std::find(names.begin(), names.end(), name) == names.end()) {
            names.push_back(name);
        }
    };

    std::map<uint64_t, std::vector<std::string>> metricNamesByLayerId;
    std::map<Tensor, std::set<uint64_t>> reachableMetricLayerIdsByTensor;
    std::set<Tensor> reachableMetricVisiting;
    std::function<const std::set<uint64_t>&(const Tensor&)> reachableMetricLayerIds =
        [&](const Tensor& current) -> const std::set<uint64_t>& {
        auto memoIt = reachableMetricLayerIdsByTensor.find(current);
        if (memoIt != reachableMetricLayerIdsByTensor.end()) {
            return memoIt->second;
        }
        if (!reachableMetricVisiting.insert(current).second) {
            static const std::set<uint64_t> noMetrics;
            return noMetrics;
        }

        std::set<uint64_t> metricLayerIds;
        auto driverIt = apiTensorToApiDrivingLayer.find(current);
        if (driverIt != apiTensorToApiDrivingLayer.end() && driverIt->second != nullptr) {
            std::shared_ptr<Layer> driver = driverIt->second;
            std::shared_ptr<Metric> metricDriver = std::dynamic_pointer_cast<Metric>(driver);
            if (metricDriver != nullptr) {
                metricLayerIds.insert(metricDriver->getId());
            } else {
                auto inputsIt = apiLayerToApiInputTensors.find(driver);
                if (inputsIt != apiLayerToApiInputTensors.end()) {
                    for (const Tensor& upstream : inputsIt->second) {
                        const std::set<uint64_t>& upstreamMetrics = reachableMetricLayerIds(upstream);
                        metricLayerIds.insert(upstreamMetrics.begin(), upstreamMetrics.end());
                    }
                }
            }
        }

        reachableMetricVisiting.erase(current);
        auto [insertedIt, inserted] = reachableMetricLayerIdsByTensor.emplace(current, std::move(metricLayerIds));
        (void)inserted;
        return insertedIt->second;
    };
    auto addMetricOutputNameForTensor = [&](const Tensor& tensor, const std::string& outputName) {
        for (uint64_t metricLayerId : reachableMetricLayerIds(tensor)) {
            addUniqueName(metricNamesByLayerId[metricLayerId], outputName);
        }
    };

    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(getLayer(i));
        if (output == nullptr || !output->isExternal()) {
            continue;
        }
        std::optional<Tensor> outputTensor = output->getFeatureInput();
        if (!outputTensor.has_value()) {
            outputTensor = output->getFeatureOutput();
        }
        if (!outputTensor.has_value()) {
            continue;
        }
        addMetricOutputNameForTensor(outputTensor.value(), output->getName());
    }

    auto predictionOutputNamesForTensor = [&](const Tensor& tensor) -> std::vector<std::string> {
        std::set<Tensor> visiting;
        std::function<std::vector<std::string>(const Tensor&)> visit = [&](const Tensor& current) -> std::vector<std::string> {
            auto memoIt = traversalCache->predictionOutputNamesByTensor.find(current);
            if (memoIt != traversalCache->predictionOutputNamesByTensor.end()) {
                return memoIt->second;
            }
            if (visiting.count(current) != 0) {
                return {};
            }
            visiting.insert(current);

            std::vector<std::string> names;

            auto outputIt = outputNamesByTensor.find(current);
            if (outputIt != outputNamesByTensor.end()) {
                for (const std::string& outputName : outputIt->second) {
                    addUniqueName(names, outputName);
                }
                visiting.erase(current);
                traversalCache->predictionOutputNamesByTensor[current] = names;
                return names;
            }

            auto driverIt = apiTensorToApiDrivingLayer.find(current);
            if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second == nullptr) {
                visiting.erase(current);
                traversalCache->predictionOutputNamesByTensor[current] = names;
                return names;
            }
            std::shared_ptr<Layer> driver = driverIt->second;
            if (std::dynamic_pointer_cast<NetworkInput>(driver) != nullptr || std::dynamic_pointer_cast<Loss>(driver) != nullptr ||
                std::dynamic_pointer_cast<Metric>(driver) != nullptr) {
                visiting.erase(current);
                traversalCache->predictionOutputNamesByTensor[current] = names;
                return names;
            }

            auto inputsIt = apiLayerToApiInputTensors.find(driver);
            if (inputsIt != apiLayerToApiInputTensors.end()) {
                for (const Tensor& upstream : inputsIt->second) {
                    for (const std::string& outputName : visit(upstream)) {
                        addUniqueName(names, outputName);
                    }
                }
            }
            visiting.erase(current);
            traversalCache->predictionOutputNamesByTensor[current] = names;
            return names;
        };
        return visit(tensor);
    };

    std::vector<NetworkMetricReference> references;
    for (uint32_t i = 0; i < numLayers; ++i) {
        std::shared_ptr<Metric> metric = std::dynamic_pointer_cast<Metric>(getLayer(i));
        if (metric == nullptr) {
            continue;
        }

        std::vector<std::string> metricNames;
        auto metricNamesIt = metricNamesByLayerId.find(metric->getId());
        if (metricNamesIt != metricNamesByLayerId.end()) {
            metricNames = metricNamesIt->second;
        }
        if (metricNames.empty()) {
            // A graph metric is reportable only when the user explicitly exposes it
            // through a NetworkOutput.  The metric's upstream source can be a
            // prediction, label, weight, feature, or any other API tensor.
            continue;
        }

        Tensor predictions;
        std::optional<Tensor> labels;
        try {
            predictions = metric->getPredictions();
            if (metric->requiresLabels()) {
                labels = metric->getLabels();
            }
        } catch (const std::exception&) {
            continue;
        }

        std::vector<std::string> predictionOutputNames = predictionOutputNamesForTensor(predictions);
        std::sort(predictionOutputNames.begin(), predictionOutputNames.end());
        std::optional<std::string> inputSourceName;
        if (predictionOutputNames.empty()) {
            // A metric explicitly exposed through NetworkOutput is reportable even
            // when its prediction/source tensor is hidden inside the graph.  The
            // composed ensemble evaluator later decides whether that metric is
            // valid for a particular composition based on which remapped tensors
            // are actually present.
            inputSourceName = sourceNetworkInputName(predictions);
        }
        std::optional<std::string> labelInputName;
        if (labels.has_value()) {
            labelInputName = sourceNetworkInputName(labels.value());
        }

        for (const std::string& metricName : metricNames) {
            NetworkMetricReference reference;
            reference.metricName = metricName;
            reference.predictionOutputNames = predictionOutputNames;
            if (predictionOutputNames.size() == 1) {
                reference.predictionOutputName = predictionOutputNames.front();
            }
            reference.targetInputName = labelInputName;
            reference.inputSourceName = inputSourceName;
            reference.metricLayerType = metric->getLayerType();
            reference.aggregation = metric->getAggregation();
            references.push_back(std::move(reference));
        }
    }

    std::map<std::string, std::vector<std::string>> requiredInputsByMetricName;
    for (NetworkMetricReference& reference : references) {
        auto [it, inserted] = requiredInputsByMetricName.emplace(reference.metricName, std::vector<std::string>{});
        if (inserted) {
            it->second = collectRequiredNetworkInputNamesForOutputsFromCurrentGraph({reference.metricName}, traversalCache);
            std::sort(it->second.begin(), it->second.end());
        }
        reference.requiredInputNames = it->second;
    }

    std::sort(references.begin(), references.end(), [](const NetworkMetricReference& lhs, const NetworkMetricReference& rhs) {
        if (lhs.metricName != rhs.metricName) {
            return lhs.metricName < rhs.metricName;
        }
        if (lhs.predictionOutputNames != rhs.predictionOutputNames) {
            return lhs.predictionOutputNames < rhs.predictionOutputNames;
        }
        if (lhs.targetInputName != rhs.targetInputName) {
            return lhs.targetInputName < rhs.targetInputName;
        }
        if (lhs.inputSourceName != rhs.inputSourceName) {
            return lhs.inputSourceName < rhs.inputSourceName;
        }
        if (lhs.requiredInputNames != rhs.requiredInputNames) {
            return lhs.requiredInputNames < rhs.requiredInputNames;
        }
        if (lhs.metricLayerType != rhs.metricLayerType) {
            return lhs.metricLayerType < rhs.metricLayerType;
        }
        return lhs.aggregation < rhs.aggregation;
    });
    return references;
}

void Network::pruneLoadedTrainingArtifactsForInference() {
    // Saved training artifacts often contain loss layers and label-only NetworkInputs.
    // When such an artifact is loaded and placed for inference, keep the graph rooted
    // at non-loss NetworkOutputs and prune the training-only loss/label subgraph.
    std::set<Tensor> rawLossOutputTensors;
    for (const std::shared_ptr<Layer>& layer : network) {
        std::shared_ptr<Loss> loss = std::dynamic_pointer_cast<Loss>(layer);
        if (loss) {
            rawLossOutputTensors.insert(loss->getRawLoss());
        }
    }
    if (rawLossOutputTensors.empty()) {
        return;
    }

    // A consumed probabilities output of a loss (its predictions) survives the loss: here a Softmax of the loss's
    // logits produces that same tensor, so the predictions keep their consumers (and their bits) without labels.
    for (const std::shared_ptr<Layer>& layer : network) {
        std::shared_ptr<Loss> loss = std::dynamic_pointer_cast<Loss>(layer);
        if (!loss || !loss->getProbabilitiesOutput().has_value()) continue;
        const Tensor probabilities = loss->getProbabilitiesOutput().value();
        auto driverIt = apiTensorToApiDrivingLayer.find(probabilities);
        if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second != loss) continue;
        const Tensor logits = loss->getFeatureInput().value();
        std::shared_ptr<Layer> softmax = Softmax::predictionsOfLogits(logits, probabilities);
        lossProbabilitiesSoftmaxLayers.push_back(softmax);
        driverIt->second = softmax;
        std::vector<Tensor>& lossOutputs = apiLayerToApiOutputTensors[loss];
        lossOutputs.erase(std::remove(lossOutputs.begin(), lossOutputs.end(), probabilities), lossOutputs.end());
        apiLayerToApiOutputTensors[softmax].push_back(probabilities);
        apiLayerToApiInputTensors[softmax].push_back(logits);
        apiTensorToApiLoadingLayers[logits].push_back(softmax);
    }

    std::set<std::shared_ptr<Layer>, Network::LayerComparator> liveLayers;
    std::set<Tensor> liveTensors;

    // Liveness is a tensor-port property, not merely a layer property. A multi-output
    // layer can feed both deployable inference outputs and training-only loss branches.
    // Retaining every sibling output whenever one output is live leaves loss-only
    // siblings in allTensors after their consumers are pruned, which then reports a
    // false DANGLING_OUTPUT. Keep only the exact output tensors reached from surviving
    // NetworkOutputs while retaining every input required to execute their driving layer.
    std::function<void(const Tensor&)> markLiveTensor = [&](const Tensor& tensor) {
        if (liveTensors.count(tensor) != 0) {
            return;
        }

        auto driverIt = apiTensorToApiDrivingLayer.find(tensor);
        if (driverIt == apiTensorToApiDrivingLayer.end()) {
            return;
        }

        const std::shared_ptr<Layer>& driver = driverIt->second;
        if (std::dynamic_pointer_cast<Loss>(driver)) {
            return;
        }

        liveTensors.insert(tensor);

        // A second live output from the same layer still needs to be recorded above,
        // but the layer inputs have already been traversed by the first live output.
        if (!liveLayers.insert(driver).second) {
            return;
        }

        auto inputsIt = apiLayerToApiInputTensors.find(driver);
        if (inputsIt == apiLayerToApiInputTensors.end()) {
            return;
        }
        for (const Tensor& inputTensor : inputsIt->second) {
            markLiveTensor(inputTensor);
        }
    };

    std::map<Tensor, bool> tensorDependsOnLossCache;
    std::function<bool(const Tensor&)> tensorDependsOnLoss = [&](const Tensor& tensor) -> bool {
        auto cacheIt = tensorDependsOnLossCache.find(tensor);
        if (cacheIt != tensorDependsOnLossCache.end()) {
            return cacheIt->second;
        }

        auto driverIt = apiTensorToApiDrivingLayer.find(tensor);
        if (driverIt == apiTensorToApiDrivingLayer.end()) {
            tensorDependsOnLossCache[tensor] = false;
            return false;
        }

        const std::shared_ptr<Layer>& driver = driverIt->second;
        if (std::dynamic_pointer_cast<Loss>(driver)) {
            tensorDependsOnLossCache[tensor] = true;
            return true;
        }

        auto inputsIt = apiLayerToApiInputTensors.find(driver);
        if (inputsIt != apiLayerToApiInputTensors.end()) {
            for (const Tensor& inputTensor : inputsIt->second) {
                if (tensorDependsOnLoss(inputTensor)) {
                    tensorDependsOnLossCache[tensor] = true;
                    return true;
                }
            }
        }

        tensorDependsOnLossCache[tensor] = false;
        return false;
    };

    for (const std::shared_ptr<Layer>& layer : network) {
        std::shared_ptr<NetworkOutput> networkOutput = std::dynamic_pointer_cast<NetworkOutput>(layer);
        if (!networkOutput) {
            continue;
        }
        Tensor inputTensor = networkOutput->getFeatureInput().value();
        if (rawLossOutputTensors.count(inputTensor) != 0 || tensorDependsOnLoss(inputTensor)) {
            continue;
        }
        liveLayers.insert(networkOutput);
        markLiveTensor(inputTensor);
    }

    // Preserve existing behavior for artifacts that only expose loss outputs. In
    // that case there is no prediction root to prune to, and keeping the loss
    // graph is more useful than producing a graph with no outputs.
    bool hasLiveNetworkOutput = false;
    for (const std::shared_ptr<Layer>& layer : liveLayers) {
        if (std::dynamic_pointer_cast<NetworkOutput>(layer)) {
            hasLiveNetworkOutput = true;
            break;
        }
    }
    if (!hasLiveNetworkOutput) {
        return;
    }

    for (auto it = apiTensorToApiDrivingLayer.begin(); it != apiTensorToApiDrivingLayer.end();) {
        if (liveTensors.count(it->first) == 0 || liveLayers.count(it->second) == 0) {
            it = apiTensorToApiDrivingLayer.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = apiTensorToApiLoadingLayers.begin(); it != apiTensorToApiLoadingLayers.end();) {
        if (liveTensors.count(it->first) == 0) {
            it = apiTensorToApiLoadingLayers.erase(it);
            continue;
        }
        std::vector<std::shared_ptr<Layer>> filtered;
        for (const std::shared_ptr<Layer>& loadingLayer : it->second) {
            if (liveLayers.count(loadingLayer) != 0) {
                filtered.push_back(loadingLayer);
            }
        }
        if (filtered.empty()) {
            it = apiTensorToApiLoadingLayers.erase(it);
        } else {
            it->second = std::move(filtered);
            ++it;
        }
    }

    for (auto it = apiLayerToApiInputTensors.begin(); it != apiLayerToApiInputTensors.end();) {
        if (liveLayers.count(it->first) == 0) {
            it = apiLayerToApiInputTensors.erase(it);
            continue;
        }
        std::vector<Tensor> filtered;
        for (const Tensor& tensor : it->second) {
            if (liveTensors.count(tensor) != 0) {
                filtered.push_back(tensor);
            }
        }
        it->second = std::move(filtered);
        ++it;
    }

    for (auto it = apiLayerToApiOutputTensors.begin(); it != apiLayerToApiOutputTensors.end();) {
        if (liveLayers.count(it->first) == 0) {
            it = apiLayerToApiOutputTensors.erase(it);
            continue;
        }
        std::vector<Tensor> filtered;
        for (const Tensor& tensor : it->second) {
            if (liveTensors.count(tensor) != 0) {
                filtered.push_back(tensor);
            }
        }
        it->second = std::move(filtered);
        ++it;
    }


    allTensors = std::move(liveTensors);
    prunedTrainingGraphForInference = true;
}

// Determine the graph structure
// Tensors are the edges that connect the Layers which are nodes.
void Network::rebuildApiGraphIndexes(bool inferenceOnly) {
    allTensors.clear();
    apiTensorToApiLoadingLayers.clear();
    apiTensorToApiDrivingLayer.clear();
    apiLayerToApiInputTensors.clear();
    apiLayerToApiOutputTensors.clear();
    lossProbabilitiesSoftmaxLayers.clear();
    prunedTrainingGraphForInference = false;

    for (auto it = network.begin(); it != network.end(); ++it) {
        shared_ptr<Layer> layer = *it;

        // Handle each class of layers
        shared_ptr<NetworkInput> networkInput = dynamic_pointer_cast<NetworkInput>(layer);
        if (networkInput) {
            if (networkInput->hasPassThroughSource()) {
                // API-level pass-through inputs are aliases for another API tensor.
                // They are intentionally invisible to the graph as source layers:
                // downstream layers consume the source tensor directly, so stamping
                // can fan it out without creating another external-load endpoint.
                continue;
            }
            Tensor outputTensor = networkInput->getFeatureOutput().value();
            allTensors.insert(outputTensor);
            THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(outputTensor) == 0);
            apiTensorToApiDrivingLayer[outputTensor] = networkInput;
            apiLayerToApiOutputTensors[networkInput].push_back(outputTensor);
            continue;
        }

        shared_ptr<NetworkOutput> networkOutput = dynamic_pointer_cast<NetworkOutput>(layer);
        if (networkOutput) {
            Tensor inputTensor = networkOutput->getFeatureInput().value();
            allTensors.insert(inputTensor);
            apiTensorToApiLoadingLayers[inputTensor].push_back(networkOutput);
            apiLayerToApiInputTensors[networkOutput].push_back(inputTensor);
            continue;
        }

        shared_ptr<Stub> stub = dynamic_pointer_cast<Stub>(layer);
        if (stub) {
            Tensor inputTensor = stub->getFeatureInput().value();
            allTensors.insert(inputTensor);
            apiTensorToApiLoadingLayers[inputTensor].push_back(stub);
            apiLayerToApiInputTensors[stub].push_back(inputTensor);
            continue;
        }

        shared_ptr<Loss> loss = dynamic_pointer_cast<Loss>(layer);
        if (loss) {
            // Loss inputs in, Loss out. Most losses expose predictions + labels, while multi-input losses expose
            // multiple differentiable operands.
            vector<Tensor> lossInputTensors = loss->getLossInputTensors();
            Tensor lossTensor = loss->getRawLoss();
            THOR_THROW_IF_FALSE(!lossInputTensors.empty());
            for (const Tensor& inputTensor : lossInputTensors) {
                allTensors.insert(inputTensor);
                apiTensorToApiLoadingLayers[inputTensor].push_back(loss);
                apiLayerToApiInputTensors[loss].push_back(inputTensor);
            }
            allTensors.insert(lossTensor);
            THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(lossTensor) == 0);
            apiTensorToApiDrivingLayer[lossTensor] = loss;
            apiLayerToApiOutputTensors[loss].push_back(lossTensor);
            continue;
        }

        shared_ptr<Metric> metric = dynamic_pointer_cast<Metric>(layer);
        if (metric) {
            const vector<Tensor> inputTensors = metric->getAllInputTensors();
            Tensor outputTensor = metric->getFeatureOutput().value();
            THOR_THROW_IF_FALSE(!inputTensors.empty());
            for (const Tensor& inputTensor : inputTensors) {
                allTensors.insert(inputTensor);
                apiTensorToApiLoadingLayers[inputTensor].push_back(metric);
                apiLayerToApiInputTensors[metric].push_back(inputTensor);
            }
            allTensors.insert(outputTensor);

            THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(outputTensor) == 0);
            apiTensorToApiDrivingLayer[outputTensor] = metric;
            apiLayerToApiOutputTensors[metric].push_back(outputTensor);
            continue;
        }

        shared_ptr<CustomLayer> customLayer = dynamic_pointer_cast<CustomLayer>(layer);
        if (customLayer) {
            vector<Tensor> inputTensors = customLayer->getFeatureInputs();
            vector<Tensor> outputTensors = customLayer->getFeatureOutputs();
            THOR_THROW_IF_FALSE(!inputTensors.empty());
            THOR_THROW_IF_FALSE(!outputTensors.empty());
            for (uint32_t i = 0; i < inputTensors.size(); ++i) {
                allTensors.insert(inputTensors[i]);
                apiTensorToApiLoadingLayers[inputTensors[i]].push_back(customLayer);
                apiLayerToApiInputTensors[customLayer].push_back(inputTensors[i]);
            }
            for (uint32_t i = 0; i < outputTensors.size(); ++i) {
                allTensors.insert(outputTensors[i]);
                THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(outputTensors[i]) == 0);
                apiTensorToApiDrivingLayer[outputTensors[i]] = customLayer;
                apiLayerToApiOutputTensors[customLayer].push_back(outputTensors[i]);
            }
            continue;
        }

        shared_ptr<Activation> activationLayer = dynamic_pointer_cast<Activation>(layer);
        if (activationLayer && activationLayer->mustConnectAllInputsToDriveOutput()) {
            vector<Tensor> inputTensors = activationLayer->getFeatureInputs();
            vector<Tensor> outputTensors = activationLayer->getFeatureOutputs();
            THOR_THROW_IF_FALSE(!inputTensors.empty());
            THOR_THROW_IF_FALSE(!outputTensors.empty());
            for (uint32_t i = 0; i < inputTensors.size(); ++i) {
                allTensors.insert(inputTensors[i]);
                apiTensorToApiLoadingLayers[inputTensors[i]].push_back(activationLayer);
                apiLayerToApiInputTensors[activationLayer].push_back(inputTensors[i]);
            }
            for (uint32_t i = 0; i < outputTensors.size(); ++i) {
                allTensors.insert(outputTensors[i]);
                THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(outputTensors[i]) == 0);
                apiTensorToApiDrivingLayer[outputTensors[i]] = activationLayer;
                apiLayerToApiOutputTensors[activationLayer].push_back(outputTensors[i]);
            }
            continue;
        }

        shared_ptr<MultiConnectionLayer> multiConnectionLayer = dynamic_pointer_cast<MultiConnectionLayer>(layer);
        if (multiConnectionLayer) {
            vector<Tensor> inputTensors = multiConnectionLayer->getFeatureInputs();
            vector<Tensor> outputTensors = multiConnectionLayer->getFeatureOutputs();
            THOR_THROW_IF_FALSE(!inputTensors.empty());
            THOR_THROW_IF_FALSE(!outputTensors.empty());
            for (uint32_t i = 0; i < inputTensors.size(); ++i) {
                allTensors.insert(inputTensors[i]);
                apiTensorToApiLoadingLayers[inputTensors[i]].push_back(multiConnectionLayer);
                apiLayerToApiInputTensors[multiConnectionLayer].push_back(inputTensors[i]);
            }
            for (uint32_t i = 0; i < outputTensors.size(); ++i) {
                allTensors.insert(outputTensors[i]);
                THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(outputTensors[i]) == 0);
                apiTensorToApiDrivingLayer[outputTensors[i]] = multiConnectionLayer;
                apiLayerToApiOutputTensors[multiConnectionLayer].push_back(outputTensors[i]);
            }
            continue;
        }

        // Direct Layer subclasses can also represent one logical input with multiple
        // physical/API tensors (for example ragged values + row offsets). Honor the
        // generic all-input contract instead of requiring every such layer to inherit
        // MultiConnectionLayer or be special-cased here.
        if (layer->mustConnectAllInputsToDriveOutput()) {
            vector<Tensor> inputTensors = layer->getAllInputTensors();
            vector<Tensor> outputTensors = layer->getAllOutputTensors();
            THOR_THROW_IF_FALSE(!inputTensors.empty());
            THOR_THROW_IF_FALSE(!outputTensors.empty());
            for (const Tensor& inputTensor : inputTensors) {
                allTensors.insert(inputTensor);
                apiTensorToApiLoadingLayers[inputTensor].push_back(layer);
                apiLayerToApiInputTensors[layer].push_back(inputTensor);
            }
            for (const Tensor& outputTensor : outputTensors) {
                allTensors.insert(outputTensor);
                THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(outputTensor) == 0);
                apiTensorToApiDrivingLayer[outputTensor] = layer;
                apiLayerToApiOutputTensors[layer].push_back(outputTensor);
            }
            continue;
        }

        // So it is a base single connection layer
        Tensor inputTensor = layer->getFeatureInput().value();
        Tensor outputTensor = layer->getFeatureOutput().value();
        allTensors.insert(inputTensor);
        allTensors.insert(outputTensor);
        THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(outputTensor) == 0);
        apiTensorToApiDrivingLayer[outputTensor] = layer;
        apiTensorToApiLoadingLayers[inputTensor].push_back(layer);
        apiLayerToApiInputTensors[layer].push_back(inputTensor);
        apiLayerToApiOutputTensors[layer].push_back(outputTensor);
    }

    // A loss's probabilities output (the fused cross-entropy losses) is an output of the graph only where something
    // consumes it: otherwise the loss does not write it, and it is no dangling output.
    for (const shared_ptr<Layer>& layer : network) {
        shared_ptr<Loss> loss = dynamic_pointer_cast<Loss>(layer);
        if (!loss || !loss->getProbabilitiesOutput().has_value()) continue;
        const Tensor probabilities = loss->getProbabilitiesOutput().value();
        auto loadersIt = apiTensorToApiLoadingLayers.find(probabilities);
        if (loadersIt == apiTensorToApiLoadingLayers.end() || loadersIt->second.empty()) continue;
        THOR_THROW_IF_FALSE(apiTensorToApiDrivingLayer.count(probabilities) == 0);
        allTensors.insert(probabilities);
        apiTensorToApiDrivingLayer[probabilities] = loss;
        apiLayerToApiOutputTensors[loss].push_back(probabilities);
    }

    if (inferenceOnly && loadedFromArchive) {
        pruneLoadedTrainingArtifactsForInference();
    }
}

Network::StatusCode Network::evaluateGraph(bool inferenceOnly) {
    lastGraphValidationIssue.reset();
    graphValidationInferenceOnly = inferenceOnly;

    constexpr size_t graphValidationProgressLogLayerThreshold = 100;
    const bool logValidationProgress = network.size() >= graphValidationProgressLogLayerThreshold;
    std::chrono::steady_clock::time_point stageStart;
    if (logValidationProgress) {
        std::cout << "INFO Thor API graph-index rebuild starting: network=" << networkName
                  << " layers=" << network.size() << std::endl;
        stageStart = std::chrono::steady_clock::now();
    }
    rebuildApiGraphIndexes(inferenceOnly);
    if (logValidationProgress) {
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stageStart).count();
        std::cout << "INFO Thor API graph-index rebuild completed: network=" << networkName
                  << " elapsed_ms=" << elapsedMs << std::endl;
    }

    StatusCode status;
    status = checkForDuplicateInOutPortNames();
    if (status != StatusCode::SUCCESS)
        return status;

    status = checkForFloatingInputs();
    if (status != StatusCode::SUCCESS)
        return status;

    status = checkForDanglingOutputs();
    if (status != StatusCode::SUCCESS)
        return status;

    if (logValidationProgress) {
        size_t candidateAnchors = 0;
        for (const shared_ptr<Layer>& layer : network) {
            if (layer != nullptr && layer->mustConnectAllInputsToDriveOutput()) {
                ++candidateAnchors;
            }
        }
        std::cout << "INFO Thor deadlock-cycle validation starting: network=" << networkName
                  << " candidate_anchors=" << candidateAnchors << std::endl;
        stageStart = std::chrono::steady_clock::now();
    }
    status = checkForDeadlockCycles();
    if (logValidationProgress) {
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stageStart).count();
        std::cout << "INFO Thor deadlock-cycle validation completed: network=" << networkName
                  << " elapsed_ms=" << elapsedMs << std::endl;
    }
    if (status != StatusCode::SUCCESS)
        return status;

    return StatusCode::SUCCESS;
}

Network::StatusCode Network::checkForDuplicateInOutPortNames() {
    map<string, vector<string>> inputOwnersByName;
    map<string, vector<string>> outputOwnersByName;

    for (const shared_ptr<Layer>& layer : network) {
        const shared_ptr<NetworkInput> networkInput = dynamic_pointer_cast<NetworkInput>(layer);
        if (networkInput != nullptr && !networkInput->hasPassThroughSource()) {
            inputOwnersByName[networkInput->getName()].push_back(describeGraphLayer(layer));
        }

        const shared_ptr<NetworkOutput> networkOutput = dynamic_pointer_cast<NetworkOutput>(layer);
        if (networkOutput != nullptr) {
            outputOwnersByName[networkOutput->getName()].push_back(describeGraphLayer(layer));
        }
    }

    for (const auto& [name, record] : raggedNetworkInputs) {
        (void)record;
        inputOwnersByName[name].push_back("RaggedNetworkInput(name=\"" + name + "\")");
    }
    for (const auto& [name, record] : raggedNetworkOutputs) {
        (void)record;
        outputOwnersByName[name].push_back("RaggedNetworkOutput(name=\"" + name + "\")");
    }

    ostringstream duplicateInputs;
    uint32_t numDuplicateInputNames = 0;
    for (const auto& [name, owners] : inputOwnersByName) {
        if (owners.size() < 2) {
            continue;
        }
        ++numDuplicateInputNames;
        duplicateInputs << "  name=\"" << name << "\" is declared by:\n";
        for (const string& owner : owners) {
            duplicateInputs << "    - " << owner << "\n";
        }
    }
    if (numDuplicateInputNames != 0) {
        duplicateInputs << "How to fix:\n"
                        << "  Give every external NetworkInput and ragged NetworkInput a unique name. These names are runtime feed keys.";
        setGraphValidationIssue(StatusCode::DUPLICATE_NAMED_NETWORK_INPUT,
                                "Found " + to_string(numDuplicateInputNames) + " duplicate network input name(s).",
                                duplicateInputs.str());
        return StatusCode::DUPLICATE_NAMED_NETWORK_INPUT;
    }

    ostringstream duplicateOutputs;
    uint32_t numDuplicateOutputNames = 0;
    for (const auto& [name, owners] : outputOwnersByName) {
        if (owners.size() < 2) {
            continue;
        }
        ++numDuplicateOutputNames;
        duplicateOutputs << "  name=\"" << name << "\" is declared by:\n";
        for (const string& owner : owners) {
            duplicateOutputs << "    - " << owner << "\n";
        }
    }
    if (numDuplicateOutputNames != 0) {
        duplicateOutputs << "How to fix:\n"
                         << "  Give every NetworkOutput a unique name. RaggedNetworkOutput names share the same runtime fetch-key namespace.";
        setGraphValidationIssue(StatusCode::DUPLICATE_NAMED_NETWORK_OUTPUT,
                                "Found " + to_string(numDuplicateOutputNames) + " duplicate network output name(s).",
                                duplicateOutputs.str());
        return StatusCode::DUPLICATE_NAMED_NETWORK_OUTPUT;
    }

    return StatusCode::SUCCESS;
}

/**
 * A tensor has a floating input when nothing is connected to write to it. -> No Driver.
 */
Network::StatusCode Network::checkForFloatingInputs() {
    vector<Tensor> floatingTensors;
    for (const Tensor& tensor : allTensors) {
        if (apiTensorToApiDrivingLayer.count(tensor) == 0) {
            floatingTensors.push_back(tensor);
        }
    }
    if (floatingTensors.empty()) {
        return StatusCode::SUCCESS;
    }

    constexpr size_t maxReportedTensors = 20;
    ostringstream detail;
    const size_t reportCount = min(maxReportedTensors, floatingTensors.size());
    for (size_t i = 0; i < reportCount; ++i) {
        const Tensor& tensor = floatingTensors[i];
        detail << "[" << (i + 1) << "] " << describeGraphTensor(tensor) << "\n"
               << "    produced_by: <none>\n";

        auto consumersIt = apiTensorToApiLoadingLayers.find(tensor);
        if (consumersIt == apiTensorToApiLoadingLayers.end() || consumersIt->second.empty()) {
            detail << "    consumed_by: <none; tensor is completely orphaned>\n";
        } else {
            detail << "    consumed_by:\n";
            for (const shared_ptr<Layer>& consumer : consumersIt->second) {
                detail << "      - " << describeGraphLayer(consumer) << " " << describeGraphInputPort(consumer, tensor) << "\n";
            }
        }
    }
    if (floatingTensors.size() > reportCount) {
        detail << "... " << (floatingTensors.size() - reportCount) << " additional floating tensor(s) omitted.\n";
    }
    detail << "Why this happens:\n"
           << "  A layer input references a tensor that no layer or NetworkInput produces in this graph.\n"
           << "How to fix:\n"
           << "  Connect the tensor to a NetworkInput or to the output of another layer. If this is a cloned/composed graph, make sure the "
              "source tensor was remapped into the destination graph.";

    setGraphValidationIssue(StatusCode::FLOATING_INPUT,
                            "Found " + to_string(floatingTensors.size()) + " tensor(s) with no driving layer.",
                            detail.str());
    return StatusCode::FLOATING_INPUT;
}

/**
 * A tensor has a dangling output when nothing is connected to read from it -> No consumer.
 */
Network::StatusCode Network::checkForDanglingOutputs() {
    // Row-partition tokens are graph topology, not user-visible physical values.
    // They may legitimately have no structural consumer: in that case placement
    // materializes no downstream partition representation (except a producer-
    // internal requirement such as Slice compaction). Ordinary tensor outputs
    // remain subject to the normal dangling-output rule.
    std::set<Tensor> unusedLogicalRaggedPartitionTokens;
    for (const auto& [name, record] : raggedNetworkInputs) {
        (void)name;
        unusedLogicalRaggedPartitionTokens.insert(record.raggedTensor.getRowPartitionToken());
    }
    for (const shared_ptr<Layer>& layer : allLayersInNetworkList) {
        if (layer == nullptr) continue;
        if (const auto slice = dynamic_pointer_cast<RaggedSequenceSlice>(layer)) {
            unusedLogicalRaggedPartitionTokens.insert(slice->getRaggedFeatureOutput().getRowPartitionToken());
        } else if (const auto concatenate = dynamic_pointer_cast<RaggedSequenceConcatenate>(layer)) {
            unusedLogicalRaggedPartitionTokens.insert(concatenate->getRaggedFeatureOutput().getRowPartitionToken());
        }
    }

    vector<Tensor> danglingTensors;
    for (const Tensor& tensor : allTensors) {
        auto consumersIt = apiTensorToApiLoadingLayers.find(tensor);
        if (consumersIt == apiTensorToApiLoadingLayers.end() || consumersIt->second.empty()) {
            if (unusedLogicalRaggedPartitionTokens.count(tensor) != 0) {
                continue;
            }
            danglingTensors.push_back(tensor);
        }
    }
    if (danglingTensors.empty()) {
        return StatusCode::SUCCESS;
    }

    constexpr size_t maxReportedTensors = 20;
    ostringstream detail;
    const size_t reportCount = min(maxReportedTensors, danglingTensors.size());
    for (size_t i = 0; i < reportCount; ++i) {
        const Tensor& tensor = danglingTensors[i];
        detail << "[" << (i + 1) << "] " << describeGraphTensor(tensor) << "\n";

        auto driverIt = apiTensorToApiDrivingLayer.find(tensor);
        if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second == nullptr) {
            detail << "    produced_by: <none>\n";
            continue;
        }

        const shared_ptr<Layer>& driver = driverIt->second;
        detail << "    produced_by: " << describeGraphLayer(driver) << " " << describeGraphOutputPort(driver, tensor) << "\n"
               << "    consumed_by: <none>\n";

        auto siblingIt = apiLayerToApiOutputTensors.find(driver);
        if (siblingIt != apiLayerToApiOutputTensors.end() && siblingIt->second.size() > 1) {
            detail << "    sibling_outputs:\n";
            const size_t siblingReportCount = min(maxReportedTensors, siblingIt->second.size());
            for (size_t siblingIndex = 0; siblingIndex < siblingReportCount; ++siblingIndex) {
                const Tensor& sibling = siblingIt->second[siblingIndex];
                auto siblingConsumersIt = apiTensorToApiLoadingLayers.find(sibling);
                const uint64_t numConsumers = siblingConsumersIt == apiTensorToApiLoadingLayers.end()
                                                  ? 0
                                                  : siblingConsumersIt->second.size();
                detail << "      - " << describeGraphOutputPort(driver, sibling)
                       << " " << describeGraphTensor(sibling)
                       << (numConsumers == 0 ? " unconsumed" : " consumers=" + to_string(numConsumers)) << "\n";
            }
            if (siblingIt->second.size() > siblingReportCount) {
                detail << "      ... " << (siblingIt->second.size() - siblingReportCount)
                       << " additional sibling output(s) omitted.\n";
            }
        }
    }
    if (danglingTensors.size() > reportCount) {
        detail << "... " << (danglingTensors.size() - reportCount) << " additional dangling tensor(s) omitted.\n";
    }
    detail << "Why this happens:\n"
           << "  The tensor is produced during the forward graph but no downstream layer reads it. Backward use does not count as a "
              "forward consumer.\n"
           << "How to fix:\n"
           << "  - Connect an intentionally exposed value to a downstream layer or NetworkOutput.\n"
           << "  - Connect an intentionally discarded value to Stub.\n"
           << "  - For a loss used only as a training objective, configure LossShape::NONE (LossShape.none in Python) instead of "
              "requesting a report.\n";
    if (graphValidationInferenceOnly) {
        detail << "  - For a loaded inference graph, verify that outputs used only by pruned training/loss branches are also removed from "
                  "the inference graph indexes.\n";
    }

    setGraphValidationIssue(StatusCode::DANGLING_OUTPUT,
                            "Found " + to_string(danglingTensors.size()) + " tensor output(s) with no forward consumer.",
                            detail.str());
    return StatusCode::DANGLING_OUTPUT;
}

/**
 * A deadlock cycle occurs when a layer that requires all of its input to arrive before it drives its output
 * is connected in a way where there is a path from its output to its input.
 */
Network::StatusCode Network::checkForDeadlockCycles() {
    using CycleStep = pair<Tensor, shared_ptr<Layer>>;
    function<bool(const Tensor&,
                  const shared_ptr<Layer>&,
                  vector<CycleStep>&,
                  unordered_set<uint64_t>&,
                  unordered_set<uint64_t>&)> findPathToLayer;
    findPathToLayer = [&](const Tensor& tensor,
                          const shared_ptr<Layer>& targetLayer,
                          vector<CycleStep>& path,
                          unordered_set<uint64_t>& tensorsOnPath,
                          unordered_set<uint64_t>& tensorsKnownNotToReachTarget) -> bool {
        const uint64_t tensorId = tensor.getId();
        if (tensorsKnownNotToReachTarget.count(tensorId) != 0) {
            return false;
        }
        if (!tensorsOnPath.insert(tensorId).second) {
            // We have reached a tensor that is already being explored on this DFS
            // path.  The owning invocation will finish exploring its remaining
            // outgoing edges, so revisiting it cannot reveal a new path to the
            // target layer.
            return false;
        }

        auto consumersIt = apiTensorToApiLoadingLayers.find(tensor);
        if (consumersIt != apiTensorToApiLoadingLayers.end()) {
            for (const shared_ptr<Layer>& consumer : consumersIt->second) {
                path.emplace_back(tensor, consumer);
                if (consumer == targetLayer) {
                    return true;
                }

                auto outputsIt = apiLayerToApiOutputTensors.find(consumer);
                if (outputsIt != apiLayerToApiOutputTensors.end()) {
                    for (const Tensor& output : outputsIt->second) {
                        if (findPathToLayer(output,
                                            targetLayer,
                                            path,
                                            tensorsOnPath,
                                            tensorsKnownNotToReachTarget)) {
                            return true;
                        }
                    }
                }
                path.pop_back();
            }
        }

        tensorsOnPath.erase(tensorId);
        // This tensor has now been completely explored for this particular
        // target layer.  On a reconvergent DAG, later paths can reuse that
        // negative reachability result instead of enumerating the same entire
        // downstream subgraph again.
        tensorsKnownNotToReachTarget.insert(tensorId);
        return false;
    };

    for (const shared_ptr<Layer>& layer : network) {
        if (!layer->mustConnectAllInputsToDriveOutput()) {
            continue;
        }

        auto outputsIt = apiLayerToApiOutputTensors.find(layer);
        if (outputsIt == apiLayerToApiOutputTensors.end()) {
            continue;
        }

        // Reachability is target-specific: cache tensors proven not to reach
        // this candidate anchor layer across all of the anchor's outputs.
        // This keeps cycle validation linear in the reachable DAG for each
        // anchor instead of proportional to the number of distinct paths.
        unordered_set<uint64_t> tensorsKnownNotToReachTarget;
        for (const Tensor& output : outputsIt->second) {
            vector<CycleStep> path;
            unordered_set<uint64_t> tensorsOnPath;
            if (!findPathToLayer(output,
                                 layer,
                                 path,
                                 tensorsOnPath,
                                 tensorsKnownNotToReachTarget)) {
                continue;
            }

            ostringstream detail;
            detail << "Cycle anchor: " << describeGraphLayer(layer)
                   << " requires all inputs before it can produce an output.\n"
                   << "Cycle path:\n"
                   << "  starts at " << describeGraphOutputPort(layer, output) << " " << describeGraphTensor(output) << "\n";
            for (size_t stepIndex = 0; stepIndex < path.size(); ++stepIndex) {
                const CycleStep& step = path[stepIndex];
                detail << "    -> consumed by " << describeGraphLayer(step.second) << " "
                       << describeGraphInputPort(step.second, step.first) << "\n";
                if (step.second != layer && stepIndex + 1 < path.size()) {
                    auto stepOutputsIt = apiLayerToApiOutputTensors.find(step.second);
                    if (stepOutputsIt != apiLayerToApiOutputTensors.end()) {
                        for (const Tensor& candidate : stepOutputsIt->second) {
                            const CycleStep& nextStep = path[stepIndex + 1];
                            if (candidate == nextStep.first) {
                                detail << "       produces " << describeGraphOutputPort(step.second, candidate) << " "
                                       << describeGraphTensor(candidate) << "\n";
                                break;
                            }
                        }
                    }
                }
            }
            detail << "How to fix:\n"
                   << "  Break the feedback path, or use a layer whose connection semantics do not require every input before driving "
                      "its output.";

            setGraphValidationIssue(StatusCode::DEADLOCK_CYCLE,
                                    "A graph cycle feeds an output back into a layer that must receive all inputs before producing output.",
                                    detail.str());
            return StatusCode::DEADLOCK_CYCLE;
        }
    }
    return StatusCode::SUCCESS;
}

void Network::topologicalSort() {
    deque<pair<std::optional<Tensor>, shared_ptr<Layer>>> workQueue;

    for (const shared_ptr<Layer>& layer : network) {
        if (layer != nullptr) {
            layer->resetGraphTraversalState();
        }
    }
    orderedNetwork.clear();

    // Put all network inputs into the work queue
    for (auto it = network.begin(); it != network.end(); ++it) {
        shared_ptr<Layer> layer = *it;

        const shared_ptr<NetworkInput> networkInput = dynamic_pointer_cast<NetworkInput>(layer);
        if (networkInput) {
            if (networkInput->hasPassThroughSource()) {
                continue;
            }
            Tensor outputTensor = layer->getFeatureOutput().value();
            if (allTensors.count(outputTensor) == 0)
                continue;
            auto loadingLayerIt = apiTensorToApiLoadingLayers.find(outputTensor);
            if (loadingLayerIt == apiTensorToApiLoadingLayers.end())
                continue;
            vector<shared_ptr<Layer>> loadingLayers = loadingLayerIt->second;
            for (uint32_t i = 0; i < loadingLayers.size(); ++i) {
                workQueue.push_front(make_pair(outputTensor, loadingLayers[i]));
            }

            orderedNetwork.push_back(make_pair(std::nullopt, layer));
        }
    }

    while (!workQueue.empty()) {
        // Visit a node, connect the output tensor that corresponds to this input tensor by adding the loading layer
        // and its input tensor to orderedNetwork
        // After connecting an output tensor to its loading layer, add that loading layer and its input tensor to the work queue.
        pair<std::optional<Tensor>, shared_ptr<Layer>> workNode = workQueue.back();
        workQueue.pop_back();
        std::optional<Tensor> inputTensor = workNode.first;
        shared_ptr<Layer> layer = workNode.second;
        THOR_THROW_IF_FALSE(inputTensor.has_value());

        // printf("connecting tensor %ld into layer id %ld\n", inputTensor.value().getId(), layer->getId());

        // For layers, such as concatenate, that need all inputs to be connected before creating the output
        layer->informThatInputConnectionMade(inputTensor.value());

        vector<Tensor> outputTensors = layer->getOutputsFromInput(inputTensor.value());
        for (uint32_t t = 0; t < outputTensors.size(); ++t) {
            Tensor outputTensor = outputTensors[t];
            vector<shared_ptr<Layer>> loadingLayers = apiTensorToApiLoadingLayers[outputTensor];
            for (uint32_t i = 0; i < loadingLayers.size(); ++i) {
                workQueue.push_front(make_pair(outputTensor, loadingLayers[i]));
            }
        }

        orderedNetwork.push_back(make_pair(inputTensor, layer));
    }
}

// TODO: create a slice of a network that uses at most N bytes, given a specified batch size. return both network slices.
uint64_t Network::computeFirstInstanceMemRequirements(uint32_t batchSize, TensorPlacement tensorPlacement) {
    uint64_t bytes = 0;
    std::set<const Layer*> countedLayers;

    // orderedNetwork is the DAG that stampNetwork() actually walks.  In particular,
    // loaded training artifacts placed for inference have already had their loss and
    // label-only branches pruned before topologicalSort() builds orderedNetwork.
    // Multi-input layers may appear once per connected input, so count each logical
    // API layer exactly once.
    for (const auto& orderedEntry : orderedNetwork) {
        const shared_ptr<Layer>& layer = orderedEntry.second;
        if (layer != nullptr && countedLayers.insert(layer.get()).second) {
            uint64_t layerBytes = layer->getFirstInstanceMemRequirementInBytes(batchSize, tensorPlacement);
            const std::shared_ptr<NetworkInput> networkInput = std::dynamic_pointer_cast<NetworkInput>(layer);
            if (networkInput != nullptr) {
                for (const auto& [name, record] : raggedNetworkInputs) {
                    (void)name;
                    if (record.valuesInputName == networkInput->getName()) {
                        layerBytes = record.raggedTensor
                                         .getDescriptorForPlacement(batchSize)
                                         .getValuesDescriptor()
                                         .getArraySizeInBytes();
                        break;
                    }
                }
            }
            bytes += layerBytes;
        }
    }
    return bytes;
}

uint64_t Network::computeNonFirstInstanceMemRequirements(uint32_t batchSize, TensorPlacement tensorPlacement) {
    uint64_t bytes = 0;
    std::set<const Layer*> countedLayers;

    for (const auto& orderedEntry : orderedNetwork) {
        const shared_ptr<Layer>& layer = orderedEntry.second;
        if (layer != nullptr && countedLayers.insert(layer.get()).second) {
            uint64_t layerBytes = layer->getNonFirstInstanceMemRequirementInBytes(batchSize, tensorPlacement);
            const std::shared_ptr<NetworkInput> networkInput = std::dynamic_pointer_cast<NetworkInput>(layer);
            if (networkInput != nullptr) {
                for (const auto& [name, record] : raggedNetworkInputs) {
                    (void)name;
                    if (record.valuesInputName == networkInput->getName()) {
                        layerBytes = record.raggedTensor
                                         .getDescriptorForPlacement(batchSize)
                                         .getValuesDescriptor()
                                         .getArraySizeInBytes();
                        break;
                    }
                }
            }
            bytes += layerBytes;
        }
    }
    return bytes;
}

void Network::createBatchDimensions(vector<uint64_t> &batchDimensions, vector<uint64_t> tensorDimensions, uint32_t batchSize) {
    THOR_THROW_IF_FALSE(!tensorDimensions.empty());

    batchDimensions.clear();
    batchDimensions.push_back(batchSize);
    for (uint32_t i = 0; i < tensorDimensions.size(); ++i)
        batchDimensions.push_back(tensorDimensions[i]);
}

// Note that when stamping, a stamped layer does not connect to
// adjacent layers. That is done later.
// A stamped layer may be implemented by serveral actual layers, in that case
// the intermediate layers are connected to form a single logical layer
// that is ready to connect to its inputs and outputs.
void Network::stampNetworkInput(const shared_ptr<Thor::NetworkInput> networkInput,
                                uint32_t gpuNum,
                                uint32_t batchSize,
                                ThorImplementation::StampedNetwork &stampedNetwork,
                                std::optional<std::vector<uint64_t>> physicalDimensionsOverride) {
    ThorImplementation::TensorPlacement placement(TensorPlacement::MemDevices::GPU, gpuNum);
    shared_ptr<ThorImplementation::Layer> outputLayer;
    Tensor outputTensor = networkInput->getFeatureOutput().value();

    // Stamp network input
    shared_ptr<ThorImplementation::NetworkInput> implementationNetworkInput = physicalDimensionsOverride.has_value()
        ? networkInput->stampWithPhysicalDimensions(placement, physicalDimensionsOverride.value())
        : networkInput->stamp(placement, batchSize);
    if (DEBUG_STAMP) {
        printf("stamped network input\n");
        fflush(stdout);
    }
    stampedNetwork.inputsShared.push_back(implementationNetworkInput);
    stampedNetwork.inputs.push_back(implementationNetworkInput.get());
    stampedNetwork.inputNamedShared[implementationNetworkInput->getName()] = implementationNetworkInput;
    stampedNetwork.inputNamed[implementationNetworkInput->getName()] = implementationNetworkInput.get();
    outputLayer = implementationNetworkInput;
    stampedNetwork.apiLayerToPhysicalLayerShared[networkInput->getId()] = implementationNetworkInput;
    stampedNetwork.apiLayerToPhysicalLayer[networkInput->getId()] = implementationNetworkInput.get();
    stampedNetwork.physicalLayerToApiLayerShared[implementationNetworkInput] = networkInput->getId();
    stampedNetwork.physicalLayerToApiLayer[implementationNetworkInput.get()] = networkInput->getId();
    // stampedNetwork.recordIfParameterizable(networkInput, implementationNetworkInput);

    // Map the api tensor to its physical driving layer
    stampedNetwork.apiTensorToPhysicalDrivingLayerShared[outputTensor] = outputLayer;
    stampedNetwork.apiTensorToPhysicalDrivingLayer[outputTensor] = outputLayer.get();
}

void Network::addToNetwork(Layer *layer) {
    frozen = false;

    THOR_THROW_IF_FALSE(layer != nullptr);
    addLayerToNetwork(layer);
}

void Network::addLayerToNetwork(const Layer *layer) {
    // Ensure every layer can be added just once
    shared_ptr<Layer> layerClone = layer->clone();
    if (allLayersInNetwork.count(layerClone) == 1)
        return;
    allLayersInNetwork.insert(layerClone);
    allLayersInNetworkList.push_back(layerClone);
    shared_ptr<TrainableLayer> TrainableLayerInstance = dynamic_pointer_cast<TrainableLayer>(layerClone);
    if (TrainableLayerInstance)
        allTrainableLayersInNetwork.push_back(TrainableLayerInstance);
    network.push_back(layerClone);

    auto networkInput = dynamic_cast<const NetworkInput *>(layer);
    auto networkOutput = dynamic_cast<const NetworkOutput *>(layer);
    auto stub = dynamic_cast<const Stub *>(layer);
    auto loss = dynamic_cast<const Loss *>(layer);
    auto metric = dynamic_cast<const Metric *>(layer);
    auto customLayer = dynamic_cast<const CustomLayer *>(layer);
    auto activationLayer = dynamic_cast<const Activation *>(layer);
    auto multiConnectionLayer = dynamic_cast<const MultiConnectionLayer *>(layer);
    if (networkInput) {
        Tensor outputTensor = networkInput->getFeatureOutput().value();
        apiTensorByOriginalId[outputTensor.getOriginalId()] = outputTensor;
        if (networkInput->hasPassThroughSource()) {
            Tensor sourceTensor = networkInput->getPassThroughSource();
            apiTensorByOriginalId[sourceTensor.getOriginalId()] = sourceTensor;
        }
    } else if (networkOutput) {
        Tensor inputTensor = networkOutput->getFeatureInput().value();
        apiTensorByOriginalId[inputTensor.getOriginalId()] = inputTensor;
    } else if (stub) {
        Tensor inputTensor = stub->getFeatureInput().value();
        apiTensorByOriginalId[inputTensor.getOriginalId()] = inputTensor;
    } else if (loss) {
        vector<Tensor> lossInputTensors = loss->getLossInputTensors();
        Tensor lossTensor = loss->getRawLoss();
        for (const Tensor& inputTensor : lossInputTensors) {
            apiTensorByOriginalId[inputTensor.getOriginalId()] = inputTensor;
        }
        apiTensorByOriginalId[lossTensor.getOriginalId()] = lossTensor;
        // The fused cross-entropy losses' probabilities output, an output of the loss where consumed: a clone of such a
        // loss allocates it and looks it up by its original id.
        if (const std::optional<Tensor> probabilities = loss->getProbabilitiesOutput(); probabilities.has_value())
            apiTensorByOriginalId[probabilities->getOriginalId()] = probabilities.value();
    } else if (metric) {
        for (const Tensor& inputTensor : metric->getAllInputTensors())
            apiTensorByOriginalId[inputTensor.getOriginalId()] = inputTensor;
        Tensor outputTensor = metric->getFeatureOutput().value();
        apiTensorByOriginalId[outputTensor.getOriginalId()] = outputTensor;
    } else if (customLayer) {
        vector<Tensor> inputTensors = customLayer->getFeatureInputs();
        vector<Tensor> outputTensors = customLayer->getFeatureOutputs();
        THOR_THROW_IF_FALSE(!inputTensors.empty());
        THOR_THROW_IF_FALSE(!outputTensors.empty());
        for (uint32_t i = 0; i < inputTensors.size(); ++i) {
            apiTensorByOriginalId[inputTensors[i].getOriginalId()] = inputTensors[i];
        }
        for (uint32_t i = 0; i < outputTensors.size(); ++i) {
            apiTensorByOriginalId[outputTensors[i].getOriginalId()] = outputTensors[i];
        }
    } else if (activationLayer && activationLayer->mustConnectAllInputsToDriveOutput()) {
        vector<Tensor> inputTensors = activationLayer->getFeatureInputs();
        vector<Tensor> outputTensors = activationLayer->getFeatureOutputs();
        THOR_THROW_IF_FALSE(!inputTensors.empty());
        THOR_THROW_IF_FALSE(!outputTensors.empty());
        for (uint32_t i = 0; i < inputTensors.size(); ++i) {
            apiTensorByOriginalId[inputTensors[i].getOriginalId()] = inputTensors[i];
        }
        for (uint32_t i = 0; i < outputTensors.size(); ++i) {
            apiTensorByOriginalId[outputTensors[i].getOriginalId()] = outputTensors[i];
        }
    } else if (multiConnectionLayer) {
        vector<Tensor> inputTensors = multiConnectionLayer->getFeatureInputs();
        vector<Tensor> outputTensors = multiConnectionLayer->getFeatureOutputs();
        THOR_THROW_IF_FALSE(!inputTensors.empty());
        THOR_THROW_IF_FALSE(!outputTensors.empty());
        for (uint32_t i = 0; i < inputTensors.size(); ++i) {
            apiTensorByOriginalId[inputTensors[i].getOriginalId()] = inputTensors[i];
        }
        for (uint32_t i = 0; i < outputTensors.size(); ++i) {
            apiTensorByOriginalId[outputTensors[i].getOriginalId()] = outputTensors[i];
        }
    } else if (layer->mustConnectAllInputsToDriveOutput()) {
        vector<Tensor> inputTensors = layer->getAllInputTensors();
        vector<Tensor> outputTensors = layer->getAllOutputTensors();
        THOR_THROW_IF_FALSE(!inputTensors.empty());
        THOR_THROW_IF_FALSE(!outputTensors.empty());
        for (const Tensor& inputTensor : inputTensors) {
            apiTensorByOriginalId[inputTensor.getOriginalId()] = inputTensor;
        }
        for (const Tensor& outputTensor : outputTensors) {
            apiTensorByOriginalId[outputTensor.getOriginalId()] = outputTensor;
        }
    } else {
        // base Layer type
        Tensor inputTensor = layer->getFeatureInput().value();
        Tensor outputTensor = layer->getFeatureOutput().value();
        apiTensorByOriginalId[inputTensor.getOriginalId()] = inputTensor;
        apiTensorByOriginalId[outputTensor.getOriginalId()] = outputTensor;
    }
}

// An optimizer is used to optimize all weights and biases in a network
void Network::addToNetwork(Optimizer *optimizer) {
    // If the default optimizer is specified more than once, the user has an error in their code, call it out.
    if (this->defaultOptimizer != nullptr) {
        string errorMessage = "Error: Multiple default optimizers specified on network " + this->getNetworkName() +
                              ". You may specify at most one default optimizer. Had " + this->defaultOptimizer->getType() +
                              " and tried to add " + optimizer->getType();
        throw(runtime_error(errorMessage.c_str()));
    }

    this->defaultOptimizer = optimizer->clone();
}

shared_ptr<Optimizer> Network::getDefaultOptimizer() { return defaultOptimizer; }

void Network::setDefaultOptimizer(std::shared_ptr<Optimizer> optimizer) {
    THOR_THROW_IF_FALSE(optimizer != nullptr);
    addToNetwork(optimizer.get());
}

bool Network::allTrainingEnabledParametersHaveOptimizers() const {
    for (const auto& trainableLayer : allTrainableLayersInNetwork) {
        if (trainableLayer != nullptr && !trainableLayer->hasOptimizer()) {
            return false;
        }
    }
    return true;
}

std::vector<Tensor> Network::getLossRootTensors() const {
    std::vector<Tensor> result;
    for (const std::shared_ptr<Layer>& layer : allLayersInNetwork) {
        std::shared_ptr<Loss> loss = std::dynamic_pointer_cast<Loss>(layer);
        if (loss != nullptr) {
            result.push_back(loss->getRawLoss());
        }
    }
    return result;
}

std::vector<Tensor> Network::getRawLossTensorsForTrainingRoots(const std::vector<Tensor>& lossRoots) const {
    bool needsGraphEvaluation = apiTensorToApiDrivingLayer.empty() || apiLayerToApiInputTensors.empty();
    if (!needsGraphEvaluation) {
        for (const Tensor& lossRoot : lossRoots) {
            if (!lossRoot.isInitialized()) {
                continue;
            }
            bool foundRootOriginalId = false;
            for (const auto& [apiTensor, drivingLayer] : apiTensorToApiDrivingLayer) {
                (void)drivingLayer;
                if (apiTensor.getOriginalId() == lossRoot.getOriginalId()) {
                    foundRootOriginalId = true;
                    break;
                }
            }
            if (!foundRootOriginalId) {
                needsGraphEvaluation = true;
                break;
            }
        }
    }
    if (needsGraphEvaluation) {
        // Loss root resolution may be needed before a full placement pass.  evaluateGraph() populates the
        // tensor/layer adjacency maps before running validity checks.  We intentionally validate the requested
        // active roots below instead of accepting any invalid graph state silently.
        (void)const_cast<Network*>(this)->evaluateGraph(false);
    }

    auto findDrivenTensorByOriginalId = [&](uint64_t originalId) -> std::optional<std::pair<Tensor, std::shared_ptr<Layer>>> {
        for (const auto& [apiTensor, drivingLayer] : apiTensorToApiDrivingLayer) {
            if (apiTensor.getOriginalId() == originalId) {
                return std::make_pair(apiTensor, drivingLayer);
            }
        }
        return std::nullopt;
    };

    std::vector<Tensor> rawLossRoots;
    std::set<uint64_t> emittedLossOriginalIds;

    std::function<void(const Tensor&, std::set<uint64_t>&, std::set<uint64_t>&)> visitTensor =
        [&](const Tensor& candidateRoot, std::set<uint64_t>& visitedTensorOriginalIds, std::set<uint64_t>& rootResolvedLossOriginalIds) {
            if (!candidateRoot.isInitialized()) {
                throw std::runtime_error("Cannot resolve uninitialized active loss root tensor.");
            }

            const uint64_t candidateOriginalId = candidateRoot.getOriginalId();
            if (!visitedTensorOriginalIds.insert(candidateOriginalId).second) {
                return;
            }

            std::optional<std::pair<Tensor, std::shared_ptr<Layer>>> drivenTensorAndLayer =
                findDrivenTensorByOriginalId(candidateOriginalId);
            if (!drivenTensorAndLayer.has_value()) {
                throw std::runtime_error("Active loss root tensor with original id " + std::to_string(candidateOriginalId) +
                                         " does not have a driving layer in network '" + networkName + "'.");
            }

            const Tensor& tensor = drivenTensorAndLayer->first;
            const std::shared_ptr<Layer>& drivingLayer = drivenTensorAndLayer->second;
            std::shared_ptr<Loss> lossLayer = std::dynamic_pointer_cast<Loss>(drivingLayer);
            if (lossLayer != nullptr) {
                rootResolvedLossOriginalIds.insert(tensor.getOriginalId());
                if (emittedLossOriginalIds.insert(tensor.getOriginalId()).second) {
                    // Return the canonical tensor object used as the key in the evaluated/stamped graph.  Do not
                    // round-trip through apiTensorByOriginalId here: that map is keyed by original id and may contain
                    // an equivalent tensor object from the pre-clone builder side, while downstream stamped-network
                    // lookup is by Tensor identity.
                    rawLossRoots.push_back(tensor);
                }
                return;
            }

            auto inputsIt = apiLayerToApiInputTensors.find(drivingLayer);
            if (inputsIt == apiLayerToApiInputTensors.end()) {
                return;
            }
            for (const Tensor& inputTensor : inputsIt->second) {
                visitTensor(inputTensor, visitedTensorOriginalIds, rootResolvedLossOriginalIds);
            }
        };

    for (const Tensor& lossRoot : lossRoots) {
        std::set<uint64_t> visitedTensorOriginalIds;
        std::set<uint64_t> rootResolvedLossOriginalIds;
        visitTensor(lossRoot, visitedTensorOriginalIds, rootResolvedLossOriginalIds);
        if (rootResolvedLossOriginalIds.empty()) {
            throw std::runtime_error("Active loss root tensor with original id " + std::to_string(lossRoot.getOriginalId()) +
                                     " does not resolve to any physical loss layer in network '" + networkName + "'.");
        }
    }

    return rawLossRoots;
}

std::vector<ParameterReference> Network::getTrainableParameterReferences(bool trainingEnabledOnly) const {
    std::vector<ParameterReference> result;

    for (const std::shared_ptr<TrainableLayer>& trainableLayer : allTrainableLayersInNetwork) {
        if (trainableLayer == nullptr) {
            continue;
        }
        std::vector<ParameterReference> layerParameters = trainableLayer->getParameterReferences(/*trainableOnly=*/true, trainingEnabledOnly);
        result.insert(result.end(), layerParameters.begin(), layerParameters.end());
    }

    return result;
}


BoundParameter Network::resolveParameterReference(PlacedNetwork* placedNetwork, const ParameterReference& parameterReference) const {
    if (placedNetwork == nullptr) {
        throw runtime_error("Cannot resolve a ParameterReference without a placed network.");
    }
    if (!parameterReference.isInitialized()) {
        throw runtime_error("Cannot resolve an uninitialized ParameterReference.");
    }

    const uint64_t parameterizableId = parameterReference.getParameterizableId();
    const string& parameterName = parameterReference.getParameterName();
    for (const shared_ptr<TrainableLayer>& trainableLayer : allTrainableLayersInNetwork) {
        if (trainableLayer == nullptr || trainableLayer->getParameterizableId() != parameterizableId) {
            continue;
        }
        if (!trainableLayer->hasParameter(parameterName)) {
            throw runtime_error("ParameterReference points to layer id " + to_string(parameterizableId) +
                                " but parameter '" + parameterName + "' is not present on that layer.");
        }
        if (!trainableLayer->getParameterSpecification(parameterName)->isTrainable()) {
            throw runtime_error("ParameterReference points to layer id " + to_string(parameterizableId) +
                                " parameter '" + parameterName + "', but that parameter is not trainable.");
        }
        return trainableLayer->getBoundParameter(placedNetwork, parameterName);
    }

    throw runtime_error("ParameterReference points to unknown trainable layer id " + to_string(parameterizableId) +
                        " parameter '" + parameterName + "'.");
}

std::vector<BoundParameter> Network::resolveParameterReferences(PlacedNetwork* placedNetwork,
                                                                const std::vector<ParameterReference>& parameterReferences) const {
    std::vector<BoundParameter> result;
    result.reserve(parameterReferences.size());
    for (const ParameterReference& parameterReference : parameterReferences) {
        result.push_back(resolveParameterReference(placedNetwork, parameterReference));
    }
    return result;
}

void Network::setTrainingDropoutEnabled(bool enabled) {
    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        std::shared_ptr<TrainingDropoutControllable> controllable =
            std::dynamic_pointer_cast<TrainingDropoutControllable>(layer);
        if (controllable != nullptr) {
            controllable->setTrainingDropoutEnabled(enabled);
        }
    }
}

bool Network::isTrainingDropoutEnabled() const {
    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        std::shared_ptr<TrainingDropoutControllable> controllable =
            std::dynamic_pointer_cast<TrainingDropoutControllable>(layer);
        if (controllable != nullptr && !controllable->isTrainingDropoutEnabled()) {
            return false;
        }
    }
    return true;
}

uint32_t Network::getNumTrainingDropoutControllableLayers() const {
    uint32_t count = 0;
    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        if (std::dynamic_pointer_cast<TrainingDropoutControllable>(layer) != nullptr) {
            ++count;
        }
    }
    return count;
}

void Network::freezeTraining() {
    for (auto& trainableLayer : allTrainableLayersInNetwork) {
        if (trainableLayer != nullptr) {
            trainableLayer->freezeTraining();
        }
    }
}

void Network::unfreezeTraining() {
    for (auto& trainableLayer : allTrainableLayersInNetwork) {
        if (trainableLayer != nullptr) {
            trainableLayer->unfreezeTraining();
        }
    }
}

void Network::resetOptimizers() {
    optimizerResetPending = true;
}

void Network::markOptimizersToInitializeAsNew() {
    std::unordered_set<Optimizer*> marked;
    auto mark = [&](const std::shared_ptr<Optimizer>& optimizer) {
        if (optimizer != nullptr && marked.insert(optimizer.get()).second) {
            optimizer->initializeStateAsNew();
        }
    };

    if (optimizerResetPending) {
        mark(defaultOptimizer);
    }
    for (const std::shared_ptr<TrainableLayer>& trainableLayer : allTrainableLayersInNetwork) {
        if (trainableLayer == nullptr ||
            (!optimizerResetPending && !optimizerResetLayerIds.contains(trainableLayer->getId()))) {
            continue;
        }
        for (const std::shared_ptr<ParameterSpecification>& parameter : trainableLayer->getParameters()) {
            if (parameter != nullptr && parameter->hasOptimizer()) {
                mark(parameter->getOptimizer());
            }
        }
    }
}

void Network::clearOptimizersInitializeAsNew() {
    std::unordered_set<Optimizer*> cleared;
    auto clear = [&](const std::shared_ptr<Optimizer>& optimizer) {
        if (optimizer != nullptr && cleared.insert(optimizer.get()).second) {
            optimizer->clearInitializeStateAsNew();
        }
    };

    clear(defaultOptimizer);
    for (const std::shared_ptr<TrainableLayer>& trainableLayer : allTrainableLayersInNetwork) {
        if (trainableLayer == nullptr) {
            continue;
        }
        for (const std::shared_ptr<ParameterSpecification>& parameter : trainableLayer->getParameters()) {
            if (parameter != nullptr && parameter->hasOptimizer()) {
                clear(parameter->getOptimizer());
            }
        }
    }
}

void Network::consumeOptimizerReset() {
    optimizerResetPending = false;
}

// For future multi-gpu support, optimizers for the same layer on different GPU's will need to accumulate into a single weights memory
// and then broadcast the updated weights to the optimizers on the other gpus.
// FIXME: What is the right place for network/optimizer interaction code? Is it here? Is it in Optimizer?
//  I also have Optimizer::updateHyperParameters so currently there is code like that in both places.
//  This pattern needs to be revisited.
void Network::attachOptimizerToLayers(bool replaceIfExisting) {
    // Once the optimizer is distributed to the layers, the layers own the optimizer instances.
    // If additional layers are added later on, attachOptimizerToLayers(false) will need to be called before training more.
    THOR_THROW_IF_FALSE(defaultOptimizer != nullptr);

    for (shared_ptr<TrainableLayer> &trainableLayer : allTrainableLayersInNetwork) {
        if (replaceIfExisting or !trainableLayer->hasOptimizer())
            trainableLayer->attachDefaultOptimizer(defaultOptimizer);
    }
}

void Network::stampLayer(Tensor inputTensor,
                         const shared_ptr<Thor::Layer> layer,
                         uint32_t gpuNum,
                         uint32_t batchSize,
                         ThorImplementation::StampedNetwork &stampedNetwork,
                         const bool inferenceOnly) {
    ThorImplementation::TensorPlacement placement(TensorPlacement::MemDevices::GPU, gpuNum);
    shared_ptr<ThorImplementation::Layer> physicalDrivingLayer;
    std::optional<ThorImplementation::RowPartitionId> routedRowPartitionId;
    auto externalPartitionIt = stampedNetwork.externalRowPartitionByLogicalPartitionToken.find(inputTensor);
    auto internalPartitionIt = stampedNetwork.internalRowPartitionByLogicalPartitionToken.find(inputTensor);
    THOR_THROW_IF_FALSE(externalPartitionIt == stampedNetwork.externalRowPartitionByLogicalPartitionToken.end() ||
                        internalPartitionIt == stampedNetwork.internalRowPartitionByLogicalPartitionToken.end());
    if (externalPartitionIt != stampedNetwork.externalRowPartitionByLogicalPartitionToken.end())
        routedRowPartitionId = externalPartitionIt->second;
    if (internalPartitionIt != stampedNetwork.internalRowPartitionByLogicalPartitionToken.end())
        routedRowPartitionId = internalPartitionIt->second;

    const shared_ptr<Thor::Layer> semanticApiDrivingLayer =
        apiTensorToApiDrivingLayer.count(inputTensor) == 0 ? nullptr : apiTensorToApiDrivingLayer[inputTensor];
    shared_ptr<Thor::Layer> apiDrivingLayer = semanticApiDrivingLayer;
    if (routedRowPartitionId.has_value()) {
        const ThorImplementation::RaggedPartitionRequirement requirement =
            layer->getRaggedPartitionRequirementForPlacement(inputTensor, inferenceOnly);
        physicalDrivingLayer = stampedNetwork.selectRowPartitionDrivingLayer(
            routedRowPartitionId.value(), requirement);
        // The selected physical carrier is a managed input/fanout or the values
        // carrier of an internal producer, not physical output port 1 of the
        // semantic API producer. Force physical connection type 0 while keeping
        // the semantic producer available to layer->stamp().
        apiDrivingLayer = nullptr;
    } else {
        auto drivingIt = stampedNetwork.apiTensorToPhysicalDrivingLayerShared.find(inputTensor);
        THOR_THROW_IF_FALSE(drivingIt != stampedNetwork.apiTensorToPhysicalDrivingLayerShared.end());
        physicalDrivingLayer = drivingIt->second;
    }

    // If the api tensor has multiple loads and the physical driving layer is not a fanout,
    // then replace the physical driving layer with a newly stamped fanout
    uint32_t numLoadingLayers = apiTensorToApiLoadingLayers[inputTensor].size();
    THOR_THROW_IF_FALSE(numLoadingLayers > 0);
    shared_ptr<ThorImplementation::TensorFanout> implementationTensorFanout =
        dynamic_pointer_cast<ThorImplementation::TensorFanout>(physicalDrivingLayer);
    if (apiTensorToApiLoadingLayers[inputTensor].size() != 1) {
        if (implementationTensorFanout == nullptr) {
            implementationTensorFanout = make_shared<ThorImplementation::TensorFanout>();
            Layer::connectTwoLayers(physicalDrivingLayer, implementationTensorFanout, apiDrivingLayer, nullptr, inputTensor);
            physicalDrivingLayer = implementationTensorFanout;

            stampedNetwork.otherLayersShared.push_back(implementationTensorFanout);
            stampedNetwork.otherLayers.push_back(implementationTensorFanout.get());
            apiDrivingLayer = nullptr;
            stampedNetwork.apiTensorToPhysicalDrivingLayerShared[inputTensor] = physicalDrivingLayer;
            stampedNetwork.apiTensorToPhysicalDrivingLayer[inputTensor] = physicalDrivingLayer.get();

            if (DEBUG_STAMP) {
                printf("stamped tensor fanout - id %ld - driving %s - num output connections afterward %ld\n",
                       physicalDrivingLayer->getId(),
                       layer->getLayerType().c_str(),
                       implementationTensorFanout->getStreams().size());
                fflush(stdout);
            }
        } else {
            if (DEBUG_STAMP) {
                printf("connecting existing tensor fanout - id %ld - driving %s - num output connections before hand %ld\n",
                       physicalDrivingLayer->getId(),
                       layer->getLayerType().c_str(),
                       implementationTensorFanout->getStreams().size());
                fflush(stdout);
            }
        }
    }

    // Stamp the layer
    // Unless it was previously stamped on a prior pass, if so just connect the tensor.
    shared_ptr<ThorImplementation::Layer> implementationLayer = nullptr;
    // vector<Event> initializationReadyEvents;
    bool layerPreviouslyStamped = (stampedNetwork.apiLayerToPhysicalLayer.count(layer->getId()) == 1);
    // In case of a tensor fanout, there is no apiLayer...
    if (layerPreviouslyStamped) {
        implementationLayer = stampedNetwork.apiLayerToPhysicalLayerShared[layer->getId()];

        if (DEBUG_STAMP) {
            printf("connecting to %s\n", layer->getLayerType().c_str());
            fflush(stdout);
        }
    } else {
        // The layer's random streams (dropout) come from the placement's seed, the layer's position and the stamp: the
        // same run to run for a seeded network, and different for each stamp, which trains on other examples.
        THOR_THROW_IF_FALSE(lastPlacementSeed.has_value());
        // (A layer outside the network's layer list falls back to its id: stable within a process only.)
        auto ordinalIt = layerOrdinalById.find(layer->getId());
        const uint64_t identity = ordinalIt != layerOrdinalById.end() ? ordinalIt->second : (layer->getId() | (1ULL << 63));
        layer->stampRandomSeed_ = ThorImplementation::deriveSeed(
            ThorImplementation::deriveSeed(lastPlacementSeed.value(), identity),
            ThorImplementation::stableNameHash("stamp random streams") ^ currentStampIndex);
        implementationLayer = layer->stamp(placement, physicalDrivingLayer, semanticApiDrivingLayer, inputTensor, inferenceOnly);
        shared_ptr<ThorImplementation::TrainableLayer> implementationTrainableLayer =
            dynamic_pointer_cast<ThorImplementation::TrainableLayer>(implementationLayer);
        if (implementationTrainableLayer != nullptr) {
            implementationTrainableLayer->setGradientUpdateStreamPool(stampedNetwork.gradientUpdateStreamPool);
        }
        stampedNetwork.apiLayerToPhysicalLayerShared[layer->getId()] = implementationLayer;
        stampedNetwork.apiLayerToPhysicalLayer[layer->getId()] = implementationLayer.get();
        stampedNetwork.physicalLayerToApiLayerShared[implementationLayer] = layer->getId();
        stampedNetwork.physicalLayerToApiLayer[implementationLayer.get()] = layer->getId();

        // stampedNetwork.recordIfParameterizable(layer, implementationLayer);

        if (DEBUG_STAMP) {
            printf("stamped %s (physical layer id = %ld, api layer id = %ld) driven by physical layer id = %ld\n",
                   layer->getLayerType().c_str(),
                   implementationLayer->getId(),
                   layer->getId(),
                   physicalDrivingLayer->getId());
            fflush(stdout);
        }
    }
    Layer::connectTwoLayers(physicalDrivingLayer, implementationLayer, apiDrivingLayer, layer, inputTensor);

    if (!layerPreviouslyStamped) {
        // Output-driver mappings are initialized exactly once, when the physical
        // layer is created. Multi-input API layers are revisited for their later
        // inputs; rewriting these mappings on those visits would discard any
        // fanout already installed on an output. RP6C HOST_EXTENT carriers for
        // internally-created partitions rely on that fanout surviving until the
        // producer's remaining source inputs have been connected.
        vector<Tensor> apiOutputTensors = layer->getAllOutputTensors();
        for (uint32_t i = 0; i < apiOutputTensors.size(); ++i) {
            stampedNetwork.apiTensorToPhysicalDrivingLayerShared[apiOutputTensors[i]] = implementationLayer;
            stampedNetwork.apiTensorToPhysicalDrivingLayer[apiOutputTensors[i]] = implementationLayer.get();
            // Preserve the semantic API producer independently of physical routing.
            // TensorFanout may replace the physical driver when an output has
            // multiple consumers, but it does not become the owning API layer.
            stampedNetwork.apiTensorToApiDrivingLayerShared[apiOutputTensors[i]] = layer;
            stampedNetwork.apiTensorToApiDrivingLayer[apiOutputTensors[i]] = layer.get();
        }

        std::optional<ThorImplementation::RowPartitionId> producedPartitionId;
        bool sliceProducer = false;
        if (auto slice = dynamic_pointer_cast<RaggedSequenceSlice>(layer)) {
            producedPartitionId = slice->getRaggedFeatureOutput().getRowPartitionId();
            sliceProducer = true;
        } else if (auto concatenate = dynamic_pointer_cast<RaggedSequenceConcatenate>(layer)) {
            producedPartitionId = concatenate->getRaggedFeatureOutput().getRowPartitionId();
        }

        if (producedPartitionId.has_value()) {
            auto physicalizationIt = stampedNetwork.internalRowPartitions.find(producedPartitionId.value());
            THOR_THROW_IF_FALSE(physicalizationIt != stampedNetwork.internalRowPartitions.end());
            auto& physicalization = physicalizationIt->second;
            physicalization.producerPhysicalLayer = implementationLayer;

            if (ThorImplementation::hasRaggedPartitionRequirement(
                    physicalization.requirements, ThorImplementation::RaggedPartitionRequirement::HOST_EXTENT)) {
                auto valuesFanout = std::make_shared<ThorImplementation::TensorFanout>();
                valuesFanout->setConstructForInferenceOnly(inferenceOnly);
                Layer::connectTwoLayers(implementationLayer, valuesFanout, layer, nullptr, physicalization.logicalValuesTensor);
                valuesFanout->setRowPartitionDescriptorForStamp(physicalization.descriptor);
                stampedNetwork.otherLayersShared.push_back(valuesFanout);
                stampedNetwork.otherLayers.push_back(valuesFanout.get());
                stampedNetwork.apiTensorToPhysicalDrivingLayerShared[physicalization.logicalValuesTensor] = valuesFanout;
                stampedNetwork.apiTensorToPhysicalDrivingLayer[physicalization.logicalValuesTensor] = valuesFanout.get();
                physicalization.hostCarrierDrivingLayer = valuesFanout;
            }

            if (sliceProducer) {
                THOR_THROW_IF_FALSE(physicalization.offsetsDrivingLayer != nullptr);
                // Physical input 2 is the host-derived output [B+1] partition.
                // It is intentionally an input to Slice rather than a second
                // physical output produced by Slice.
                physicalization.offsetsDrivingLayer->connectToNextLayer(
                    implementationLayer.get(), /*driverConnectionType=*/0, /*loaderConnectionType=*/2);
            }
        }

        shared_ptr<ThorImplementation::TrainableLayer> implementationTrainableLayer =
            dynamic_pointer_cast<ThorImplementation::TrainableLayer>(implementationLayer);
        if (implementationTrainableLayer != nullptr) {
            stampedNetwork.trainableLayersShared.push_back(implementationTrainableLayer);
            stampedNetwork.trainableLayers.push_back(implementationTrainableLayer.get());
        } else {
            stampedNetwork.otherLayersShared.push_back(implementationLayer);
            stampedNetwork.otherLayers.push_back(implementationLayer.get());
        }
    }


    // eturn initializationReadyEvents;
}

void Network::stampNetworkOutput(Tensor inputTensor,
                                 const shared_ptr<Thor::NetworkOutput> networkOutput,
                                 uint32_t gpuNum,
                                 uint32_t batchSize,
                                 ThorImplementation::StampedNetwork &stampedNetwork,
                                 const bool inferenceOnly,
                                 bool networkOutputsOnGpu) {
    ThorImplementation::TensorPlacement placement(TensorPlacement::MemDevices::GPU, gpuNum);
    shared_ptr<ThorImplementation::Layer> physicalDrivingLayer;
    std::optional<ThorImplementation::RowPartitionId> routedRowPartitionId;
    auto externalPartitionIt = stampedNetwork.externalRowPartitionByLogicalPartitionToken.find(inputTensor);
    auto internalPartitionIt = stampedNetwork.internalRowPartitionByLogicalPartitionToken.find(inputTensor);
    THOR_THROW_IF_FALSE(externalPartitionIt == stampedNetwork.externalRowPartitionByLogicalPartitionToken.end() ||
                        internalPartitionIt == stampedNetwork.internalRowPartitionByLogicalPartitionToken.end());
    if (externalPartitionIt != stampedNetwork.externalRowPartitionByLogicalPartitionToken.end())
        routedRowPartitionId = externalPartitionIt->second;
    if (internalPartitionIt != stampedNetwork.internalRowPartitionByLogicalPartitionToken.end())
        routedRowPartitionId = internalPartitionIt->second;

    shared_ptr<Thor::Layer> apiDrivingLayer =
        apiTensorToApiDrivingLayer.count(inputTensor) == 0 ? nullptr : apiTensorToApiDrivingLayer[inputTensor];
    if (routedRowPartitionId.has_value()) {
        ThorImplementation::RaggedPartitionRequirement requirement =
            networkOutput->getRaggedPartitionRequirementForPlacement(inputTensor, inferenceOnly);
        for (const auto& [outputName, outputRecord] : raggedNetworkOutputs) {
            (void)outputName;
            if (outputRecord.legacyOffsetsOutputName.has_value() &&
                outputRecord.legacyOffsetsOutputName.value() == networkOutput->getName()) {
                requirement = ThorImplementation::RaggedPartitionRequirement::DEVICE_OFFSETS;
                break;
            }
        }
        physicalDrivingLayer = stampedNetwork.selectRowPartitionDrivingLayer(
            routedRowPartitionId.value(), requirement);
        apiDrivingLayer = nullptr;
    } else {
        auto drivingIt = stampedNetwork.apiTensorToPhysicalDrivingLayerShared.find(inputTensor);
        THOR_THROW_IF_FALSE(drivingIt != stampedNetwork.apiTensorToPhysicalDrivingLayerShared.end());
        physicalDrivingLayer = drivingIt->second;
    }

    // NetworkOutput may be separated from its metric by transparent API support
    // layers such as a type converter. Follow the API tensor graph to find the
    // unique metric whose public scalar this output exposes. If an output combines
    // multiple metric layers, no single metric's sufficient statistics describe it.
    std::set<Tensor> visitedMetricTensors;
    std::map<uint64_t, shared_ptr<Thor::Metric>> drivingMetrics;
    std::function<void(const Tensor&)> collectDrivingMetrics = [&](const Tensor& tensor) {
        if (!visitedMetricTensors.insert(tensor).second)
            return;
        auto driverIt = apiTensorToApiDrivingLayer.find(tensor);
        if (driverIt == apiTensorToApiDrivingLayer.end() || driverIt->second == nullptr)
            return;
        shared_ptr<Thor::Layer> driver = driverIt->second;
        shared_ptr<Thor::Metric> metric = dynamic_pointer_cast<Thor::Metric>(driver);
        if (metric != nullptr) {
            drivingMetrics.emplace(metric->getId(), std::move(metric));
            return;
        }
        // Only walk through support layers that preserve the metric value. A
        // user-authored transform of a metric scalar has different sufficient
        // statistics and must not inherit the source metric's ratio components.
        if (dynamic_pointer_cast<Thor::TypeConverter>(driver) == nullptr)
            return;
        auto inputsIt = apiLayerToApiInputTensors.find(driver);
        if (inputsIt == apiLayerToApiInputTensors.end())
            return;
        for (const Tensor& upstream : inputsIt->second)
            collectDrivingMetrics(upstream);
    };
    collectDrivingMetrics(inputTensor);
    const shared_ptr<Thor::Metric> apiDrivingMetric =
        drivingMetrics.size() == 1 ? drivingMetrics.begin()->second : nullptr;

    // If the api tensor has multiple loads and the physical driving layer is not a fanout,
    // then replace the physical driving layer with a newly stamped fanout
    uint32_t numLoadingLayers = apiTensorToApiLoadingLayers[inputTensor].size();
    shared_ptr<ThorImplementation::TensorFanout> implementationTensorFanout =
        dynamic_pointer_cast<ThorImplementation::TensorFanout>(physicalDrivingLayer);
    THOR_THROW_IF_FALSE(numLoadingLayers > 0);
    if (apiTensorToApiLoadingLayers[inputTensor].size() != 1 && implementationTensorFanout == nullptr) {
        implementationTensorFanout = make_shared<ThorImplementation::TensorFanout>();
        Layer::connectTwoLayers(physicalDrivingLayer, implementationTensorFanout, apiDrivingLayer, nullptr, inputTensor);
        physicalDrivingLayer = implementationTensorFanout;

        stampedNetwork.otherLayersShared.push_back(implementationTensorFanout);
        stampedNetwork.otherLayers.push_back(implementationTensorFanout.get());
        apiDrivingLayer = nullptr;
        stampedNetwork.apiTensorToPhysicalDrivingLayerShared[inputTensor] = physicalDrivingLayer;
        stampedNetwork.apiTensorToPhysicalDrivingLayer[inputTensor] = physicalDrivingLayer.get();
        if (DEBUG_STAMP) {
            printf("stamped tensor fanout - network output\n");
            fflush(stdout);
        }
    }

    // Stamp ordinary inference/training outputs to CPU so PlacedNetwork.infer preserves its public API.
    // Ensemble inference can request GPU output stamping so member predictions can be aggregated on device
    // before a single final D2H copy is materialized.
    TensorPlacement outputPlacement = networkOutputsOnGpu
        ? TensorPlacement(TensorPlacement::MemDevices::GPU, gpuNum)
        : TensorPlacement(TensorPlacement::MemDevices::CPU);
    shared_ptr<ThorImplementation::Layer> implementationLayer =
        ((Layer *)networkOutput.get())->stamp(outputPlacement, physicalDrivingLayer, apiDrivingLayer, inputTensor, inferenceOnly);
    shared_ptr<ThorImplementation::NetworkOutput> implementationNetworkOutput =
        dynamic_pointer_cast<ThorImplementation::NetworkOutput>(implementationLayer);
    Layer::connectTwoLayers(physicalDrivingLayer, implementationNetworkOutput, apiDrivingLayer, networkOutput, inputTensor);
    THOR_THROW_IF_FALSE(implementationNetworkOutput != nullptr);
    stampedNetwork.outputsShared.push_back(implementationNetworkOutput);
    stampedNetwork.outputs.push_back(implementationNetworkOutput.get());
    stampedNetwork.outputNamedShared[implementationNetworkOutput->getName()] = implementationNetworkOutput;
    stampedNetwork.outputNamed[implementationNetworkOutput->getName()] = implementationNetworkOutput.get();
    if (apiDrivingMetric != nullptr) {
        auto physicalMetricIt = stampedNetwork.apiLayerToPhysicalLayerShared.find(apiDrivingMetric->getId());
        THOR_THROW_IF_FALSE(physicalMetricIt != stampedNetwork.apiLayerToPhysicalLayerShared.end());
        std::shared_ptr<ThorImplementation::Metric> physicalMetric =
            dynamic_pointer_cast<ThorImplementation::Metric>(physicalMetricIt->second);
        THOR_THROW_IF_FALSE(physicalMetric != nullptr);
        stampedNetwork.metricStatisticsByOutputNameShared[implementationNetworkOutput->getName()] =
            std::move(physicalMetric);
    }
    if (DEBUG_STAMP) {
        printf("stamped network output\n");
        fflush(stdout);
    }

    stampedNetwork.apiLayerToPhysicalLayerShared[networkOutput->getId()] = implementationNetworkOutput;
    stampedNetwork.apiLayerToPhysicalLayer[networkOutput->getId()] = implementationNetworkOutput.get();
    stampedNetwork.physicalLayerToApiLayerShared[implementationNetworkOutput] = networkOutput->getId();
    stampedNetwork.physicalLayerToApiLayer[implementationNetworkOutput.get()] = networkOutput->getId();

    // stampedNetwork.recordIfParameterizable(networkOutput, implementationNetworkOutput);
}

bool Network::hasApiTensorByOriginalId(uint64_t originalId) const {
    return apiTensorByOriginalId.count(originalId) != 0;
}

Tensor Network::resolveApiTensorByOriginalId(uint64_t originalId) const {
    auto it = apiTensorByOriginalId.find(originalId);
    if (it == apiTensorByOriginalId.end()) {
        throw runtime_error("Tensor with original id " + to_string(originalId) + " does not belong to network '" + networkName + "'.");
    }
    return it->second;
}

Tensor Network::getApiTensorByOriginalId(uint64_t originalId) {
    auto existingIt = apiTensorByOriginalId.find(originalId);
    if (existingIt != apiTensorByOriginalId.end()) {
        return existingIt->second;
    }

    auto rememberIfMatches = [&](const Tensor& tensor) -> std::optional<Tensor> {
        if (tensor.isInitialized() && tensor.getOriginalId() == originalId) {
            apiTensorByOriginalId[originalId] = tensor;
            return tensor;
        }
        return std::nullopt;
    };

    auto rememberOptionalIfMatches = [&](const std::optional<Tensor>& tensor) -> std::optional<Tensor> {
        if (!tensor.has_value()) {
            return std::nullopt;
        }
        return rememberIfMatches(*tensor);
    };

    for (const std::shared_ptr<Layer>& layer : allLayersInNetworkList) {
        if (layer == nullptr) {
            continue;
        }

        // Do not call the single-connection accessors until after checking layer
        // types that expose multiple logical/API tensors. MultiConnectionLayer's
        // getFeatureInput()/getFeatureOutput() intentionally assert when there is
        // more than one connection, which is common for ragged layers where
        // values and offsets are separate API tensors.
        std::shared_ptr<NetworkInput> networkInput = std::dynamic_pointer_cast<NetworkInput>(layer);
        if (networkInput != nullptr && networkInput->hasPassThroughSource()) {
            if (std::optional<Tensor> found = rememberIfMatches(networkInput->getPassThroughSource())) {
                return *found;
            }
        }

        std::shared_ptr<Loss> loss = std::dynamic_pointer_cast<Loss>(layer);
        if (loss != nullptr) {
            for (const Tensor& tensor : loss->getLossInputTensors()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            if (std::optional<Tensor> found = rememberIfMatches(loss->getRawLoss())) {
                return *found;
            }
            if (std::optional<Tensor> found = rememberOptionalIfMatches(loss->getProbabilitiesOutput())) {
                return *found;
            }
            continue;
        }

        std::shared_ptr<Metric> metric = std::dynamic_pointer_cast<Metric>(layer);
        if (metric != nullptr) {
            for (const Tensor& tensor : metric->getAllInputTensors()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor))
                    return *found;
            }
            if (std::optional<Tensor> found = rememberIfMatches(metric->getMetric()))
                return *found;
            continue;
        }

        std::shared_ptr<CustomLayer> customLayer = std::dynamic_pointer_cast<CustomLayer>(layer);
        if (customLayer != nullptr) {
            for (const Tensor& tensor : customLayer->getFeatureInputs()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            for (const Tensor& tensor : customLayer->getFeatureOutputs()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            continue;
        }

        std::shared_ptr<Activation> activationLayer = std::dynamic_pointer_cast<Activation>(layer);
        if (activationLayer != nullptr && activationLayer->mustConnectAllInputsToDriveOutput()) {
            for (const Tensor& tensor : activationLayer->getFeatureInputs()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            for (const Tensor& tensor : activationLayer->getFeatureOutputs()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            continue;
        }

        std::shared_ptr<MultiConnectionLayer> multiConnectionLayer = std::dynamic_pointer_cast<MultiConnectionLayer>(layer);
        if (multiConnectionLayer != nullptr) {
            for (const Tensor& tensor : multiConnectionLayer->getFeatureInputs()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            for (const Tensor& tensor : multiConnectionLayer->getFeatureOutputs()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            continue;
        }

        if (layer->mustConnectAllInputsToDriveOutput()) {
            for (const Tensor& tensor : layer->getAllInputTensors()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            for (const Tensor& tensor : layer->getAllOutputTensors()) {
                if (std::optional<Tensor> found = rememberIfMatches(tensor)) {
                    return *found;
                }
            }
            continue;
        }

        if (std::optional<Tensor> found = rememberOptionalIfMatches(layer->getFeatureInput())) {
            return *found;
        }
        if (std::optional<Tensor> found = rememberOptionalIfMatches(layer->getFeatureOutput())) {
            return *found;
        }
    }

    std::string message = "Tensor with original id " + std::to_string(originalId) + " does not belong to network '" + networkName + "'. Known tensor original ids:";
    for (const auto& [knownOriginalId, _] : apiTensorByOriginalId) {
        message += " " + std::to_string(knownOriginalId);
    }
    throw std::runtime_error(message);
}

}  // namespace Thor

#include "DeepLearning/Api/Training/TrainingPhase.h"

#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"

#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

using json = nlohmann::json;

namespace Thor {
namespace {

std::shared_ptr<Network> deserializePhaseNetwork(const json& networkJson, std::shared_ptr<thor_file::TarReader> archiveReader) {
    const std::string networkName = networkJson.at("name").get<std::string>();
    auto network = std::make_shared<Network>(networkName);

    if (networkJson.contains("default_optimizer")) {
        network->setDefaultOptimizer(Optimizer::deserialize(archiveReader, networkJson.at("default_optimizer")));
    }

    const json& layers = networkJson.at("layers");
    if (!layers.is_array()) {
        throw std::runtime_error("TrainingPhase network 'layers' is not a JSON array.");
    }

    for (const json& layerJson : layers) {
        Layer::deserialize(archiveReader, layerJson, network.get());
    }

    network->restoreRaggedNetworkBoundaries(networkJson);
    return network;
}

}  // namespace

TrainingPhase::TrainingPhase(std::string name, std::shared_ptr<Network> network, bool enabled)
    : name(std::move(name)), network(std::move(network)), enabled(enabled), initialized(true) {
    validate();
}

void TrainingPhase::enable() {
    validate();
    enabled = true;
}

void TrainingPhase::disable() {
    validate();
    enabled = false;
}

void TrainingPhase::setEnabled(bool enabled) {
    validate();
    this->enabled = enabled;
}

const std::map<std::string, Tensor>& TrainingPhase::getOutputs() const {
    validate();
    refreshNetworkDerivedCaches();
    return cachedNetworkOutputs;
}

void TrainingPhase::refreshNetworkDerivedCaches() const {
    if (network == nullptr || networkDerivedCachesValid) {
        return;
    }

    cachedNetworkOutputs.clear();

    const uint32_t numLayers = network->getNumLayers();
    for (uint32_t layerIndex = 0; layerIndex < numLayers; ++layerIndex) {
        std::shared_ptr<NetworkOutput> output = std::dynamic_pointer_cast<NetworkOutput>(network->getLayer(layerIndex));
        if (output == nullptr) {
            continue;
        }
        const std::string outputName = output->getName();
        if (outputName.empty()) {
            throw std::runtime_error("TrainingPhase network outputs must have non-empty NetworkOutput names.");
        }
        if (!output->getFeatureInput().has_value()) {
            throw std::runtime_error("TrainingPhase network output '" + outputName + "' has no input tensor.");
        }
        if (!cachedNetworkOutputs.emplace(outputName, output->getFeatureInput().value()).second) {
            throw std::runtime_error("TrainingPhase network contains duplicate NetworkOutput name '" + outputName + "'.");
        }
    }

    networkDerivedCachesValid = true;
}

void TrainingPhase::validate() const {
    if (!initialized) {
        return;
    }
    if (name.empty()) {
        throw std::runtime_error("TrainingPhase requires a non-empty name.");
    }
    if (network == nullptr) {
        throw std::runtime_error("TrainingPhase requires a phase Network.");
    }
    if (network->getNetworkName().empty()) {
        throw std::runtime_error("TrainingPhase network must have a non-empty Network name.");
    }
}

json TrainingPhase::architectureJson() const {
    validate();

    json j;
    j["version"] = getVersion();
    j["name"] = name;
    j["enabled"] = enabled;

    json networkJson = network->architectureJson();
    networkJson["name"] = network->getNetworkName();
    j["network"] = std::move(networkJson);
    return j;
}

std::string TrainingPhase::architectureJsonString() const { return architectureJson().dump(); }

TrainingPhase TrainingPhase::deserialize(const json& j, std::shared_ptr<thor_file::TarReader> archiveReader) {
    const std::string version = j.at("version").get<std::string>();
    if (version != "1.0.0") {
        throw std::runtime_error("Unsupported TrainingPhase version: " + version);
    }
    if (!j.contains("network")) {
        throw std::runtime_error("TrainingPhase serialized data requires a phase Network.");
    }

    return TrainingPhase(j.at("name").get<std::string>(),
                         deserializePhaseNetwork(j.at("network"), archiveReader),
                         j.at("enabled").get<bool>());
}

}  // namespace Thor

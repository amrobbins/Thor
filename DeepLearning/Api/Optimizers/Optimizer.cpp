#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {

atomic<int64_t> Optimizer::nextId(2);
unordered_map<uint64_t, uint64_t> Optimizer::orignalIdToId;
std::mutex Optimizer::originalIdMapLock;

Optimizer::Optimizer() : id(nextId.fetch_add(1)) { originalId = id; }

Optimizer::Optimizer(uint64_t originalId) {
    lock_guard<mutex> lock(originalIdMapLock);
    this->originalId = originalId;
    if (orignalIdToId.contains(originalId)) {
        id = orignalIdToId[originalId];
    } else {
        id = nextId.fetch_add(1);
        orignalIdToId[originalId] = id;
    }
}

void Optimizer::addToNetwork(Network *network) {
    THOR_THROW_IF_FALSE(network != nullptr);
    network->addToNetwork(this);
}

unordered_map<string, float> Optimizer::getAllHyperParameters(PlacedNetwork *placedNetwork) {
    THOR_THROW_IF_FALSE(placedNetwork->getNumStamps() >= 1);
    THOR_THROW_IF_FALSE(placedNetwork->getNumTrainableLayers() >= 1);

    // // All optimizer instances must have the same parameters.
    // ThorImplementation::StampedNetwork &stampedNetwork = placedNetwork->getStampedNetwork(0);
    //
    // shared_ptr<ThorImplementation::TrainableLayer> trainableLayer = stampedNetwork.getTrainableLayer(0);
    // if (trainableLayer->hasOptimizer()) {
    //     shared_ptr<ThorImplementation::Optimizer> physicalOptimizer = trainableLayer->getOptimizer();
    //     return physicalOptimizer->getAllHyperParameters();
    // } else {
    //     return {};
    // }
    return {{"FIXME optimizer pattern changed to per parameter", 0.0f}};
}

// Update all optimizers in the network, each belonging to a trainable layer.
// The thought with this pattern is that the base optimizer keeps the knowledge about how to properly update all optimizers in the network.
void Optimizer::updateHyperParameters(PlacedNetwork *placedNetwork, uint64_t epoch, uint64_t batch, uint64_t batchesPerEpoch) {
    uint32_t numStamps = placedNetwork->getNumStamps();
    unordered_set<uint32_t> updated;
    for (uint32_t i = 0; i < numStamps; ++i) {
        ThorImplementation::StampedNetwork &stamp = placedNetwork->getStampedNetwork(i);
        uint32_t gpuNum = stamp.getGpuNum();
        if (!updated.contains(gpuNum)) {
            updated.insert(gpuNum);
            uint64_t numTrainableLayers = stamp.getNumTrainableLayers();
            for (uint32_t j = 0; j < numTrainableLayers; ++j) {
                std::shared_ptr<ThorImplementation::TrainableLayer> &trainableLayer = stamp.getTrainableLayer(j);
                for (auto &[name, param] : trainableLayer->getParameters()) {
                    if (param->hasOptimizer()) {
                        param->getOptimizer()->updateHyperParameters(epoch, batch, batchesPerEpoch);
                    }
                }
            }
        }
    }
}

string Optimizer::getVersion() const { return "1.0.0"; }

string Optimizer::stateDataTypeName(DataType dataType) {
    switch (dataType) {
        case DataType::FP32:
            return "fp32";
        case DataType::BF16:
            return "bf16";
        case DataType::FP16:
            return "fp16";
        case DataType::FP8_E4M3:
            return "fp8_e4m3";
        case DataType::FP8_E5M2:
            return "fp8_e5m2";
        default:
            throw runtime_error("An optimizer state of an unsupported dtype cannot be named in a json.");
    }
}

DataType Optimizer::stateDataTypeFromName(const string &name) {
    for (DataType dataType : {DataType::FP32, DataType::BF16, DataType::FP16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
        if (name == stateDataTypeName(dataType))
            return dataType;
    }
    throw runtime_error("Unsupported optimizer state dtype in a json: " + name);
}

void Optimizer::setStateDataTypeOption(std::optional<DataType> stateDataType) {
    if (stateDataType.has_value() && stateDataType.value() != DataType::FP32 && stateDataType.value() != DataType::BF16) {
        throw invalid_argument("An optimizer's state dtype must be FP32 or BF16 (or unset, to follow the weights).");
    }
    stateDataType_ = stateDataType;
    stateDataTypeIsWeightsDataType_ = false;
}

void Optimizer::setStateDataTypeOption(StateDataTypeChoice choice) {
    switch (choice) {
        case StateDataTypeChoice::FP32:
            setStateDataTypeOption(std::optional<DataType>(DataType::FP32));
            return;
        case StateDataTypeChoice::ByWeights:
            setStateDataTypeOption(std::optional<DataType>(std::nullopt));
            return;
        case StateDataTypeChoice::WeightsDataType:
            stateDataType_ = std::nullopt;
            stateDataTypeIsWeightsDataType_ = true;
            return;
    }
}

void Optimizer::applyStateStorageOptions(ThorImplementation::Optimizer &physicalOptimizer) const {
    if (stateDataTypeIsWeightsDataType_) {
        physicalOptimizer.setStateDataTypeToWeightsDataType();
    } else {
        physicalOptimizer.setStateDataType(stateDataType_);
    }
    physicalOptimizer.setStateRoundStep(shouldInitializeStateAsNew() ? 0U : stateRoundStep_);
}

void Optimizer::writeStateStorageOptionsJson(json &j) const {
    if (stateDataTypeIsWeightsDataType_) {
        j["state_dtype"] = string("weights");
    } else if (!stateDataType_.has_value()) {
        j["state_dtype"] = string("auto");
    } else {
        j["state_dtype"] = stateDataTypeName(stateDataType_.value());
    }
    j["state_round_step"] = stateRoundStep_;
}

void Optimizer::readStateStorageOptionsJson(const json &j, StateDataTypeChoice withoutRecord) {
    if (!j.contains("state_dtype")) {
        setStateDataTypeOption(withoutRecord);
    } else {
        const string name = j.at("state_dtype").get<string>();
        if (name == "auto") {
            setStateDataTypeOption(StateDataTypeChoice::ByWeights);
        } else if (name == "weights") {
            setStateDataTypeOption(StateDataTypeChoice::WeightsDataType);
        } else if (name == "fp32" || name == "bf16") {
            setStateDataTypeOption(std::optional<DataType>(stateDataTypeFromName(name)));
        } else {
            throw runtime_error("Unsupported state_dtype in " + j.value("optimizer_type", string("an optimizer's")) + " json: " + name);
        }
    }
    stateRoundStep_ = j.value("state_round_step", uint32_t{0});
}

void Optimizer::writeSavedStateStorageJson(json &j, ThorImplementation::Optimizer &stateOwner) {
    static const string kTensorSuffix = "_tensor";
    vector<pair<string, string>> dataTypes;
    for (const auto &[key, value] : j.items()) {
        if (!value.is_string() || key.size() <= kTensorSuffix.size() ||
            key.compare(key.size() - kTensorSuffix.size(), kTensorSuffix.size(), kTensorSuffix) != 0) {
            continue;
        }
        const string stateName = key.substr(0, key.size() - kTensorSuffix.size());
        if (!stateOwner.hasParameter(stateName))
            continue;
        std::optional<ThorImplementation::Tensor> storage = stateOwner.getParameter(stateName)->getStorage();
        if (storage.has_value())
            dataTypes.emplace_back(stateName + "_dtype", stateDataTypeName(storage.value().getDataType()));
    }
    for (const auto &[key, name] : dataTypes)
        j[key] = name;
    j["state_round_step"] = stateOwner.getStateRoundStep();
}

unordered_map<string, Optimizer::Deserializer> &Optimizer::getRegistry() {
    static unordered_map<string, Deserializer> registry;
    return registry;
}

void Optimizer::registerLayer(string name, Deserializer fn) { getRegistry().emplace(std::move(name), std::move(fn)); }

shared_ptr<Optimizer> Optimizer::deserialize(shared_ptr<thor_file::TarReader> &archiveReader, const json &j, Network *network) {
    THOR_THROW_IF_FALSE(j.contains("optimizer_type"));
    string optimizerType = j.at("optimizer_type").get<string>();

    unordered_map<string, Deserializer> &registry = getRegistry();
    auto it = registry.find(optimizerType);
    if (it == registry.end())
        throw runtime_error("Unknown optimizer type: " + optimizerType);

    Deserializer deserializer = it->second;
    return deserializer(archiveReader, j, network);
}

}  // namespace Thor

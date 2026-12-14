#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using json = nlohmann::json;

namespace Thor {

atomic<uint64_t> Optimizer::nextId(2);

Optimizer::Optimizer() : id(nextId.fetch_add(1)) { originalId = id; }

Optimizer::Optimizer(uint64_t originalId) : originalId(originalId), id(nextId.fetch_add(1)) {}

void Optimizer::addToNetwork(Network *network) {
    THOR_THROW_IF_FALSE(network != nullptr);
    network->addToNetwork(this);
}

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

void Optimizer::readStateStorageOptionsJson(const json &j) {
    const string name = j.at("state_dtype").get<string>();
    if (name == "auto") {
        setStateDataTypeOption(StateDataTypeChoice::ByWeights);
    } else if (name == "weights") {
        setStateDataTypeOption(StateDataTypeChoice::WeightsDataType);
    } else if (name == "fp32" || name == "bf16") {
        setStateDataTypeOption(std::optional<DataType>(stateDataTypeFromName(name)));
    } else {
        throw runtime_error("Unsupported state_dtype in " + j.at("optimizer_type").get<string>() + " json: " + name);
    }
    stateRoundStep_ = j.at("state_round_step").get<uint32_t>();
}

namespace {

const string kStateFileKeySuffix = "_tensor";

// The state a json key names a saved file of ("<state>_tensor"), if it is one.
optional<string> stateNameOfFileKey(const string &key) {
    if (key.size() <= kStateFileKeySuffix.size() ||
        key.compare(key.size() - kStateFileKeySuffix.size(), kStateFileKeySuffix.size(), kStateFileKeySuffix) != 0)
        return nullopt;
    return key.substr(0, key.size() - kStateFileKeySuffix.size());
}

// A placed optimizer's state, in name order (the order its files are saved in).
vector<string> stateNamesOf(ThorImplementation::Optimizer &stateOwner) {
    vector<string> names = stateOwner.listParameters();
    sort(names.begin(), names.end());
    return names;
}

ThorImplementation::Tensor stateStorage(ThorImplementation::Optimizer &stateOwner, const string &name) {
    std::optional<ThorImplementation::Tensor> storage = stateOwner.getParameter(name)->getStorage();
    THOR_THROW_IF_FALSE(storage.has_value());
    return storage.value();
}

string listOfNames(const vector<string> &names) {
    string list;
    for (const string &name : names)
        list += (list.empty() ? "" : ", ") + name;
    return list.empty() ? string("<none>") : list;
}

}  // namespace

json Optimizer::serialize(thor_file::TarWriter &archiveWriter,
                          Stream stream,
                          shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                          string filenamePrefix,
                          bool saveOptimizerState) const {
    (void)stream;
    json j = architectureJson();
    if (!saveOptimizerState)
        return j;

    THOR_THROW_IF_FALSE(physicalOptimizer != nullptr);
    THOR_THROW_IF_FALSE(!filenamePrefix.empty());
    ThorImplementation::Optimizer &stateOwner = physicalOptimizer->stateOptimizer();
    const string filePrefix = filenamePrefix + "_" + j.at("optimizer_type").get<string>() + "_";
    for (const string &name : stateNamesOf(stateOwner)) {
        const ThorImplementation::Tensor storage = stateStorage(stateOwner, name);
        const string file = filePrefix + name + ".tensor";
        j[name + kStateFileKeySuffix] = file;
        // What an artifact load converts from when the destination stores the state in another dtype.
        j[name + "_dtype"] = stateDataTypeName(storage.getDataType());
        archiveWriter.addArchiveFile(file, storage);
    }
    j["state_round_step"] = stateOwner.getStateRoundStep();
    return j;
}

void Optimizer::readSavedStateFiles(const json &j, shared_ptr<thor_file::TarReader> &archiveReader) {
    savedStateFiles.clear();
    for (const auto &[key, value] : j.items()) {
        if (const optional<string> name = stateNameOfFileKey(key); name.has_value() && value.is_string())
            savedStateFiles.emplace(name.value(), value.get<string>());
    }
    savedStateArchiveReader = savedStateFiles.empty() ? nullptr : archiveReader;
}

vector<Event> Optimizer::initialize(shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                                    bool isFirstStamp,
                                    shared_ptr<ThorImplementation::Optimizer> physicalSisterOptimizer,
                                    optional<Event> sisterOptimizerLoadedEvent) {
    THOR_THROW_IF_FALSE(physicalOptimizer != nullptr);
    ThorImplementation::Optimizer &stateOwner = physicalOptimizer->stateOptimizer();
    const vector<string> stateNames = stateNamesOf(stateOwner);
    const bool loadSavedState = isFirstStamp && !savedStateFiles.empty() && !shouldInitializeStateAsNew();

    if (loadSavedState) {
        // A saved state is this optimizer's, name for name: one saved with other options (amsgrad, a factored second
        // moment) is not silently replaced by a fresh state.
        vector<string> savedNames;
        for (const auto &[name, file] : savedStateFiles) {
            (void)file;
            savedNames.push_back(name);
        }
        if (savedNames != stateNames) {
            throw runtime_error(getType() + " was saved with state [" + listOfNames(savedNames) + "], but placed it has state [" +
                                listOfNames(stateNames) + "].");
        }
    }
    if (stateNames.empty())
        return {};

    Stream stream = stateOwner.getGradientUpdateStream();
    if (!isFirstStamp) {
        // Stamps on one GPU share their weights; the first stamp's optimizer state is set already.
        THOR_THROW_IF_FALSE(physicalSisterOptimizer != nullptr);
        ThorImplementation::Optimizer &sisterStateOwner = physicalSisterOptimizer->stateOptimizer();
        if (sisterOptimizerLoadedEvent.has_value())
            stream.waitEvent(sisterOptimizerLoadedEvent.value());
        for (const string &name : stateNames) {
            if (!sisterStateOwner.hasParameter(name))
                throw runtime_error(getType() + " state '" + name + "' is missing from the stamp it is copied from.");
            stateStorage(stateOwner, name).copyFromAsync(stateStorage(sisterStateOwner, name), stream);
        }
    } else if (loadSavedState) {
        THOR_THROW_IF_FALSE(savedStateArchiveReader != nullptr);
        for (const string &name : stateNames) {
            ThorImplementation::Tensor storage = stateStorage(stateOwner, name);
            savedStateArchiveReader->registerReadRequest(savedStateFiles.at(name), storage);
        }
        // The archive's files may not last past this placement.
        savedStateArchiveReader = nullptr;
        savedStateFiles.clear();
    } else {
        for (const string &name : stateNames)
            stateOwner.getParameter(name)->initialize(stream);
    }

    return {stream.putEvent(false, true)};
}

unordered_map<string, Optimizer::Deserializer> &Optimizer::getRegistry() {
    static unordered_map<string, Deserializer> registry;
    return registry;
}

void Optimizer::registerLayer(string name, Deserializer fn) { getRegistry().emplace(std::move(name), std::move(fn)); }

shared_ptr<Optimizer> Optimizer::deserialize(shared_ptr<thor_file::TarReader> &archiveReader, const json &j) {
    THOR_THROW_IF_FALSE(j.contains("optimizer_type"));
    string optimizerType = j.at("optimizer_type").get<string>();

    unordered_map<string, Deserializer> &registry = getRegistry();
    auto it = registry.find(optimizerType);
    if (it == registry.end())
        throw runtime_error("Unknown optimizer type: " + optimizerType);

    Deserializer deserializer = it->second;
    return deserializer(archiveReader, j);
}

}  // namespace Thor

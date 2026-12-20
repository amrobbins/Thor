#include "DeepLearning/Api/Optimizers/Muon.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

using namespace std;
using json = nlohmann::json;

namespace Thor {

Muon::Muon() : Optimizer() {}

Muon::Muon(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<Optimizer> Muon::makeDefaultFallbackOptimizer() { return AdamW::Builder().build(); }

shared_ptr<ThorImplementation::Optimizer> Muon::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    THOR_THROW_IF_FALSE(fallbackOptimizer != nullptr);
    auto physicalOptimizer = make_shared<ThorImplementation::Muon>(getId(),
                                                 alpha,
                                                 beta,
                                                 epsilon,
                                                 weightDecay,
                                                 nesterov,
                                                 orthogonalizationOptions,
                                                 fallbackOptimizer->stamp(nullptr),
                                                 updateScale,
                                                 fallbackOnly);
    applyStateStorageOptions(*physicalOptimizer);
    return physicalOptimizer;
}

void Muon::initializeStateAsNew() {
    Optimizer::initializeStateAsNew();
    if (fallbackOptimizer != nullptr) {
        fallbackOptimizer->initializeStateAsNew();
    }
}

void Muon::clearInitializeStateAsNew() {
    Optimizer::clearInitializeStateAsNew();
    if (fallbackOptimizer != nullptr) {
        fallbackOptimizer->clearInitializeStateAsNew();
    }
}

void Muon::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void Muon::setBeta(float newBeta) {
    THOR_THROW_IF_FALSE(newBeta >= 0.0f && newBeta < 1.0f);
    beta = newBeta;
}

void Muon::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
    orthogonalizationOptions.epsilon = newEpsilon;
}

void Muon::setWeightDecay(float newWeightDecay) {
    THOR_THROW_IF_FALSE(newWeightDecay >= 0.0f);
    weightDecay = newWeightDecay;
}

void Muon::setNesterov(bool newNesterov) {
    nesterov = newNesterov;
}

float Muon::getAlpha() const { return alpha; }
float Muon::getBeta() const { return beta; }
float Muon::getEpsilon() const { return epsilon; }
float Muon::getWeightDecay() const { return weightDecay; }
bool Muon::getNesterov() const { return nesterov; }
uint32_t Muon::getNumIterations() const { return orthogonalizationOptions.numIterations; }
float Muon::getCoefficientA() const { return static_cast<float>(orthogonalizationOptions.coefficientA); }
float Muon::getCoefficientB() const { return static_cast<float>(orthogonalizationOptions.coefficientB); }
float Muon::getCoefficientC() const { return static_cast<float>(orthogonalizationOptions.coefficientC); }
ThorImplementation::MuonUpdateScale Muon::getUpdateScale() const { return updateScale; }
DataType Muon::getNewtonSchulzComputeDataType() const { return orthogonalizationOptions.computeDType.value_or(DataType::FP32); }
bool Muon::isFallbackOnly() const { return fallbackOnly; }
shared_ptr<Optimizer> Muon::getFallbackOptimizer() const { return fallbackOptimizer; }

shared_ptr<Muon> Muon::asFallbackOnly() const {
    shared_ptr<Muon> copy = dynamic_pointer_cast<Muon>(clone());
    THOR_THROW_IF_FALSE(copy != nullptr);
    copy->fallbackOnly = true;
    return copy;
}

string Muon::updateScaleName(ThorImplementation::MuonUpdateScale updateScale) {
    switch (updateScale) {
        case ThorImplementation::MuonUpdateScale::None:
            return "none";
        case ThorImplementation::MuonUpdateScale::Original:
            return "original";
        case ThorImplementation::MuonUpdateScale::MatchAdamWRms:
            return "match_adamw_rms";
    }
    throw invalid_argument("Unknown Muon update scale.");
}

ThorImplementation::MuonUpdateScale Muon::updateScaleFromName(const string& name) {
    for (ThorImplementation::MuonUpdateScale updateScale : {ThorImplementation::MuonUpdateScale::None,
                                                            ThorImplementation::MuonUpdateScale::Original,
                                                            ThorImplementation::MuonUpdateScale::MatchAdamWRms}) {
        if (name == updateScaleName(updateScale))
            return updateScale;
    }
    throw invalid_argument("Unknown Muon update scale '" + name + "': expected 'none', 'original' or 'match_adamw_rms'.");
}

namespace {

string newtonSchulzComputeDTypeName(DataType dataType) {
    switch (dataType) {
        case DataType::BF16:
            return "bf16";
        case DataType::TF32:
            return "tf32";
        case DataType::FP32:
            return "fp32";
        default:
            throw runtime_error("A Muon Newton-Schulz compute dtype must be bf16, tf32 or fp32.");
    }
}

DataType newtonSchulzComputeDTypeFromName(const string& name) {
    for (DataType dataType : {DataType::BF16, DataType::TF32, DataType::FP32}) {
        if (name == newtonSchulzComputeDTypeName(dataType))
            return dataType;
    }
    throw runtime_error("Unsupported Muon Newton-Schulz compute dtype in a json: " + name);
}

}  // namespace

shared_ptr<Optimizer> Muon::clone() const {
    auto cloned = make_shared<Muon>(*this);
    if (fallbackOptimizer != nullptr)
        cloned->fallbackOptimizer = fallbackOptimizer->clone();
    return cloned;
}

json Muon::architectureJson() const {
    json j;
    j["optimizer_type"] = string("muon");
    j["version"] = getVersion();
    j["id"] = getId();
    j["alpha"] = alpha;
    j["beta"] = beta;
    j["epsilon"] = epsilon;
    j["weight_decay"] = weightDecay;
    j["nesterov"] = nesterov;
    j["num_iterations"] = orthogonalizationOptions.numIterations;
    j["coefficient_a"] = orthogonalizationOptions.coefficientA;
    j["coefficient_b"] = orthogonalizationOptions.coefficientB;
    j["coefficient_c"] = orthogonalizationOptions.coefficientC;
    j["update_scale"] = updateScaleName(updateScale);
    j["newton_schulz_compute_dtype"] = newtonSchulzComputeDTypeName(getNewtonSchulzComputeDataType());
    j["fallback_only"] = fallbackOnly;
    THOR_THROW_IF_FALSE(fallbackOptimizer != nullptr);
    j["fallback_optimizer"] = fallbackOptimizer->architectureJson();
    writeStateStorageOptionsJson(j);
    return j;
}

json Muon::serialize(thor_file::TarWriter& archiveWriter,
                     Stream stream,
                     shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                     string filenamePrefix,
                     bool saveOptimizerState) const {
    if (!saveOptimizerState)
        return Optimizer::serialize(archiveWriter, stream, physicalOptimizer, filenamePrefix, saveOptimizerState);

    THOR_THROW_IF_FALSE(physicalOptimizer != nullptr);
    THOR_THROW_IF_FALSE(!filenamePrefix.empty());
    shared_ptr<ThorImplementation::Muon> physicalMuon = dynamic_pointer_cast<ThorImplementation::Muon>(physicalOptimizer);
    THOR_THROW_IF_FALSE(physicalMuon != nullptr);
    shared_ptr<ThorImplementation::Optimizer> selected = physicalMuon->getSelectedOptimizer();
    THOR_THROW_IF_FALSE(selected != nullptr);

    if (physicalMuon->isUsingMuonMatrixPath()) {
        json j = Optimizer::serialize(archiveWriter, stream, physicalOptimizer, filenamePrefix, saveOptimizerState);
        j["selected_optimizer"] = string("muon");
        return j;
    }
    // The fallback's state is the fallback optimizer's to save, in its own json.
    json j = architectureJson();
    j["selected_optimizer"] = string("fallback");
    j["fallback_optimizer_state"] =
        fallbackOptimizer->serialize(archiveWriter, stream, selected, filenamePrefix + "_muon_fallback", saveOptimizerState);
    // Muon's option (dtype and rounding step) is the one the selected fallback runs with.
    j["state_round_step"] = selected->getStateRoundStep();
    return j;
}

shared_ptr<Optimizer> Muon::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "muon")
        throw runtime_error("Optimizer type mismatch in Muon::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Muon::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    Muon muon(originalId);
    muon.readStateStorageOptionsJson(j);
    muon.alpha = j.at("alpha").get<float>();
    muon.beta = j.at("beta").get<float>();
    muon.epsilon = j.at("epsilon").get<float>();
    muon.weightDecay = j.at("weight_decay").get<float>();
    muon.nesterov = j.at("nesterov").get<bool>();
    muon.orthogonalizationOptions.numIterations = j.at("num_iterations").get<uint32_t>();
    muon.orthogonalizationOptions.coefficientA = j.at("coefficient_a").get<double>();
    muon.orthogonalizationOptions.coefficientB = j.at("coefficient_b").get<double>();
    muon.orthogonalizationOptions.coefficientC = j.at("coefficient_c").get<double>();
    muon.orthogonalizationOptions.epsilon = muon.epsilon;
    muon.orthogonalizationOptions.computeDType = newtonSchulzComputeDTypeFromName(j.at("newton_schulz_compute_dtype").get<string>());
    muon.orthogonalizationOptions.outputDType = ThorImplementation::DataType::FP32;
    muon.updateScale = updateScaleFromName(j.at("update_scale").get<string>());
    muon.fallbackOnly = j.at("fallback_only").get<bool>();

    // A save with optimizer state nests the fallback's state (when the fallback was the selected optimizer).
    muon.fallbackOptimizer = Optimizer::deserialize(
        archiveReader, j.contains("fallback_optimizer_state") ? j.at("fallback_optimizer_state") : j.at("fallback_optimizer"));

    muon.readSavedStateFiles(j, archiveReader);
    if (j.contains("selected_optimizer"))
        muon.savedSelectedOptimizer = j.at("selected_optimizer").get<string>();

    return muon.clone();
}

vector<Event> Muon::initialize(shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                               bool isFirstStamp,
                               shared_ptr<ThorImplementation::Optimizer> sisterPhysicalOptimizer,
                               optional<Event> sisterOptimizerLoadedEvent) {
    shared_ptr<ThorImplementation::Muon> physicalMuon = dynamic_pointer_cast<ThorImplementation::Muon>(physicalOptimizer);
    THOR_THROW_IF_FALSE(physicalMuon != nullptr);
    shared_ptr<ThorImplementation::Optimizer> selected = physicalMuon->getSelectedOptimizer();
    THOR_THROW_IF_FALSE(selected != nullptr);

    // Saved state is the Muon matrix optimizer's or the fallback's: a placement that selects the other one for these
    // weights cannot use it.
    if (isFirstStamp && savedSelectedOptimizer.has_value() && !shouldInitializeStateAsNew()) {
        const string placedSelection = physicalMuon->isUsingMuonMatrixPath() ? "muon" : "fallback";
        if (savedSelectedOptimizer.value() != placedSelection) {
            throw runtime_error("Muon was saved with its " + savedSelectedOptimizer.value() + " optimizer's state, but placed it uses its " +
                                placedSelection + " optimizer for these weights.");
        }
        savedSelectedOptimizer.reset();
    }

    if (physicalMuon->isUsingFallbackPath()) {
        THOR_THROW_IF_FALSE(fallbackOptimizer != nullptr);
        shared_ptr<ThorImplementation::Muon> sisterMuon = dynamic_pointer_cast<ThorImplementation::Muon>(sisterPhysicalOptimizer);
        shared_ptr<ThorImplementation::Optimizer> sisterSelected = sisterMuon != nullptr ? sisterMuon->getSelectedOptimizer() : nullptr;
        return fallbackOptimizer->initialize(selected, isFirstStamp, sisterSelected, sisterOptimizerLoadedEvent);
    }
    return Optimizer::initialize(physicalOptimizer, isFirstStamp, sisterPhysicalOptimizer, sisterOptimizerLoadedEvent);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("muon", &Thor::Muon::deserialize);
    return true;
}();
}  // namespace

#include "DeepLearning/Api/Optimizers/Lamb.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

Lamb::Lamb() : Optimizer() {}

Lamb::Lamb(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> Lamb::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalLamb = make_shared<ThorImplementation::Lamb>(getId(), alpha, beta1, beta2, epsilon, weightDecay, trustRatioEpsilon);
    applyStateStorageOptions(*physicalLamb);
    physicalLamb->setT(shouldInitializeStateAsNew() ? 0.0f : t);
    return physicalLamb;
}

void Lamb::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void Lamb::setBeta1(float newBeta1) {
    THOR_THROW_IF_FALSE(newBeta1 >= 0.0f && newBeta1 < 1.0f);
    beta1 = newBeta1;
}

void Lamb::setBeta2(float newBeta2) {
    THOR_THROW_IF_FALSE(newBeta2 >= 0.0f && newBeta2 < 1.0f);
    beta2 = newBeta2;
}

void Lamb::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

void Lamb::setWeightDecay(float newWeightDecay) {
    THOR_THROW_IF_FALSE(newWeightDecay >= 0.0f);
    weightDecay = newWeightDecay;
}

void Lamb::setTrustRatioEpsilon(float newTrustRatioEpsilon) {
    THOR_THROW_IF_FALSE(newTrustRatioEpsilon > 0.0f);
    trustRatioEpsilon = newTrustRatioEpsilon;
}

float Lamb::getAlpha() { return alpha; }

float Lamb::getBeta1() { return beta1; }

float Lamb::getBeta2() { return beta2; }

float Lamb::getEpsilon() { return epsilon; }

float Lamb::getWeightDecay() { return weightDecay; }

float Lamb::getTrustRatioEpsilon() { return trustRatioEpsilon; }

shared_ptr<Optimizer> Lamb::clone() const { return make_shared<Lamb>(*this); }

json Lamb::architectureJson() const {
    json j;
    j["optimizer_type"] = string("lamb");
    j["version"] = getVersion();
    j["id"] = getId();
    j["t"] = t;
    j["alpha"] = alpha;
    j["beta1"] = beta1;
    j["beta2"] = beta2;
    j["epsilon"] = epsilon;
    j["weight_decay"] = weightDecay;
    j["trust_ratio_epsilon"] = trustRatioEpsilon;
    writeStateStorageOptionsJson(j);
    return j;
}

json Lamb::serialize(thor_file::TarWriter &archiveWriter,
                     Stream stream,
                     shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                     std::string filenamePrefix,
                     bool saveOptimizerState) const {
    json j = Optimizer::serialize(archiveWriter, stream, physicalOptimizer, filenamePrefix, saveOptimizerState);
    if (saveOptimizerState) {
        shared_ptr<ThorImplementation::Lamb> physicalLamb = dynamic_pointer_cast<ThorImplementation::Lamb>(physicalOptimizer);
        THOR_THROW_IF_FALSE(physicalLamb != nullptr);
        // The step count the updates have reached (the architecture's t is the one they started from).
        j["t"] = physicalLamb->getT();
    }
    return j;
}

shared_ptr<Optimizer> Lamb::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "lamb")
        throw runtime_error("Optimizer type mismatch in Lamb::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Lamb::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float t = j.at("t").get<float>();
    float alpha = j.at("alpha").get<float>();
    float beta1 = j.at("beta1").get<float>();
    float beta2 = j.at("beta2").get<float>();
    float epsilon = j.at("epsilon").get<float>();
    float weightDecay = j.at("weight_decay").get<float>();
    float trustRatioEpsilon = j.at("trust_ratio_epsilon").get<float>();

    Lamb lamb(originalId);
    lamb.readStateStorageOptionsJson(j);
    lamb.t = t;
    lamb.alpha = alpha;
    lamb.beta1 = beta1;
    lamb.beta2 = beta2;
    lamb.epsilon = epsilon;
    lamb.weightDecay = weightDecay;
    lamb.trustRatioEpsilon = trustRatioEpsilon;
    lamb.readSavedStateFiles(j, archiveReader);
    return lamb.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("lamb", &Thor::Lamb::deserialize);
    return true;
}();
}  // namespace

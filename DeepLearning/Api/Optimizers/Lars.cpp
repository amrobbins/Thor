#include "DeepLearning/Api/Optimizers/Lars.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

Lars::Lars() : Optimizer() {}

Lars::Lars(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> Lars::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalOptimizer = make_shared<ThorImplementation::Lars>(
        getId(), alpha, momentum, weightDecay, trustCoefficient, epsilon, useNesterovMomentum);
    applyStateStorageOptions(*physicalOptimizer);
    return physicalOptimizer;
}

void Lars::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void Lars::setMomentum(float newMomentum) {
    THOR_THROW_IF_FALSE(newMomentum >= 0.0f);
    momentum = newMomentum;
}

void Lars::setWeightDecay(float newWeightDecay) {
    THOR_THROW_IF_FALSE(newWeightDecay >= 0.0f);
    weightDecay = newWeightDecay;
}

void Lars::setTrustCoefficient(float newTrustCoefficient) {
    THOR_THROW_IF_FALSE(newTrustCoefficient > 0.0f);
    trustCoefficient = newTrustCoefficient;
}

void Lars::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

void Lars::setUseNesterovMomentum(bool newUseNesterovMomentum) {
    useNesterovMomentum = newUseNesterovMomentum;
}

float Lars::getAlpha() { return alpha; }

float Lars::getMomentum() { return momentum; }

float Lars::getWeightDecay() { return weightDecay; }

float Lars::getTrustCoefficient() { return trustCoefficient; }

float Lars::getEpsilon() { return epsilon; }

bool Lars::getUseNesterovMomentum() { return useNesterovMomentum; }

shared_ptr<Optimizer> Lars::clone() const { return make_shared<Lars>(*this); }

json Lars::architectureJson() const {
    json j;
    j["optimizer_type"] = string("lars");
    j["version"] = getVersion();
    j["id"] = getId();
    j["alpha"] = alpha;
    j["momentum"] = momentum;
    j["weight_decay"] = weightDecay;
    j["trust_coefficient"] = trustCoefficient;
    j["epsilon"] = epsilon;
    j["use_nesterov"] = useNesterovMomentum;
    writeStateStorageOptionsJson(j);
    return j;
}

shared_ptr<Optimizer> Lars::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "lars")
        throw runtime_error("Optimizer type mismatch in Lars::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Lars::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float alpha = j.at("alpha").get<float>();
    float momentum = j.at("momentum").get<float>();
    float weightDecay = j.at("weight_decay").get<float>();
    float trustCoefficient = j.at("trust_coefficient").get<float>();
    float epsilon = j.at("epsilon").get<float>();
    bool useNesterovMomentum = j.at("use_nesterov").get<bool>();

    Lars lars(originalId);
    lars.readStateStorageOptionsJson(j);
    lars.alpha = alpha;
    lars.momentum = momentum;
    lars.weightDecay = weightDecay;
    lars.trustCoefficient = trustCoefficient;
    lars.epsilon = epsilon;
    lars.useNesterovMomentum = useNesterovMomentum;
    lars.readSavedStateFiles(j, archiveReader);
    return lars.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("lars", &Thor::Lars::deserialize);
    return true;
}();
}  // namespace

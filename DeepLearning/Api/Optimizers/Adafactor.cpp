#include "DeepLearning/Api/Optimizers/Adafactor.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

using namespace std;
using json = nlohmann::json;

namespace Thor {

Adafactor::Adafactor() : Optimizer() {}

Adafactor::Adafactor(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> Adafactor::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalOptimizer = make_shared<ThorImplementation::Adafactor>(getId(), alpha, beta2, epsilon, weightDecay, factorSecondMoment);
    applyStateStorageOptions(*physicalOptimizer);
    return physicalOptimizer;
}

void Adafactor::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void Adafactor::setBeta2(float newBeta2) {
    THOR_THROW_IF_FALSE(newBeta2 >= 0.0f && newBeta2 < 1.0f);
    beta2 = newBeta2;
}

void Adafactor::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

void Adafactor::setWeightDecay(float newWeightDecay) {
    THOR_THROW_IF_FALSE(newWeightDecay >= 0.0f);
    weightDecay = newWeightDecay;
}

void Adafactor::setFactorSecondMoment(bool newFactorSecondMoment) {
    factorSecondMoment = newFactorSecondMoment;
}

float Adafactor::getAlpha() { return alpha; }

float Adafactor::getBeta2() { return beta2; }

float Adafactor::getEpsilon() { return epsilon; }

float Adafactor::getWeightDecay() { return weightDecay; }

bool Adafactor::getFactorSecondMoment() { return factorSecondMoment; }

shared_ptr<Optimizer> Adafactor::clone() const { return make_shared<Adafactor>(*this); }

json Adafactor::architectureJson() const {
    json j;
    j["optimizer_type"] = string("adafactor");
    j["version"] = getVersion();
    j["id"] = getId();
    j["alpha"] = alpha;
    j["beta2"] = beta2;
    j["epsilon"] = epsilon;
    j["weight_decay"] = weightDecay;
    j["factor_second_moment"] = factorSecondMoment;
    writeStateStorageOptionsJson(j);
    return j;
}

shared_ptr<Optimizer> Adafactor::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "adafactor")
        throw runtime_error("Optimizer type mismatch in Adafactor::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Adafactor::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();

    Adafactor adafactor(originalId);
    adafactor.readStateStorageOptionsJson(j);
    adafactor.alpha = j.at("alpha").get<float>();
    adafactor.beta2 = j.at("beta2").get<float>();
    adafactor.epsilon = j.at("epsilon").get<float>();
    adafactor.weightDecay = j.at("weight_decay").get<float>();
    adafactor.factorSecondMoment = j.at("factor_second_moment").get<bool>();

    adafactor.readSavedStateFiles(j, archiveReader);
    return adafactor.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("adafactor", &Thor::Adafactor::deserialize);
    return true;
}();
}  // namespace

#include "DeepLearning/Api/Optimizers/RAdam.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

RAdam::RAdam() : Optimizer() {}

RAdam::RAdam(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> RAdam::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalRAdam = make_shared<ThorImplementation::RAdam>(getId(), alpha, beta1, beta2, epsilon);
    applyStateStorageOptions(*physicalRAdam);
    physicalRAdam->setT(shouldInitializeStateAsNew() ? 0.0f : t);
    return physicalRAdam;
}

void RAdam::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void RAdam::setBeta1(float newBeta1) {
    THOR_THROW_IF_FALSE(newBeta1 >= 0.0f && newBeta1 < 1.0f);
    beta1 = newBeta1;
}

void RAdam::setBeta2(float newBeta2) {
    THOR_THROW_IF_FALSE(newBeta2 >= 0.0f && newBeta2 < 1.0f);
    beta2 = newBeta2;
}

void RAdam::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

float RAdam::getAlpha() { return alpha; }

float RAdam::getBeta1() { return beta1; }

float RAdam::getBeta2() { return beta2; }

float RAdam::getEpsilon() { return epsilon; }

shared_ptr<Optimizer> RAdam::clone() const { return make_shared<RAdam>(*this); }

json RAdam::architectureJson() const {
    json j;
    j["optimizer_type"] = string("radam");
    j["version"] = getVersion();
    j["id"] = getId();
    j["t"] = t;
    j["alpha"] = alpha;
    j["beta1"] = beta1;
    j["beta2"] = beta2;
    j["epsilon"] = epsilon;
    writeStateStorageOptionsJson(j);
    return j;
}

json RAdam::serialize(thor_file::TarWriter &archiveWriter,
                      Stream stream,
                      shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                      std::string filenamePrefix,
                      bool saveOptimizerState) const {
    json j = Optimizer::serialize(archiveWriter, stream, physicalOptimizer, filenamePrefix, saveOptimizerState);
    if (saveOptimizerState) {
        shared_ptr<ThorImplementation::RAdam> physicalRAdam = dynamic_pointer_cast<ThorImplementation::RAdam>(physicalOptimizer);
        THOR_THROW_IF_FALSE(physicalRAdam != nullptr);
        // The step count the updates have reached (the architecture's t is the one they started from).
        j["t"] = physicalRAdam->getT();
    }
    return j;
}

shared_ptr<Optimizer> RAdam::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "radam")
        throw runtime_error("Optimizer type mismatch in RAdam::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in RAdam::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float t = j.at("t").get<float>();
    float alpha = j.at("alpha").get<float>();
    float beta1 = j.at("beta1").get<float>();
    float beta2 = j.at("beta2").get<float>();
    float epsilon = j.at("epsilon").get<float>();

    RAdam radam(originalId);
    radam.readStateStorageOptionsJson(j);
    radam.t = t;
    radam.alpha = alpha;
    radam.beta1 = beta1;
    radam.beta2 = beta2;
    radam.epsilon = epsilon;
    radam.readSavedStateFiles(j, archiveReader);
    return radam.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("radam", &Thor::RAdam::deserialize);
    return true;
}();
}  // namespace

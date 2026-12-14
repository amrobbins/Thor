#include "DeepLearning/Api/Optimizers/NAdam.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

NAdam::NAdam() : Optimizer() {}

NAdam::NAdam(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> NAdam::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalNAdam = make_shared<ThorImplementation::NAdam>(getId(), alpha, beta1, beta2, epsilon);
    applyStateStorageOptions(*physicalNAdam);
    physicalNAdam->setT(shouldInitializeStateAsNew() ? 0.0f : t);
    return physicalNAdam;
}

void NAdam::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void NAdam::setBeta1(float newBeta1) {
    THOR_THROW_IF_FALSE(newBeta1 >= 0.0f && newBeta1 < 1.0f);
    beta1 = newBeta1;
}

void NAdam::setBeta2(float newBeta2) {
    THOR_THROW_IF_FALSE(newBeta2 >= 0.0f && newBeta2 < 1.0f);
    beta2 = newBeta2;
}

void NAdam::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

float NAdam::getAlpha() { return alpha; }

float NAdam::getBeta1() { return beta1; }

float NAdam::getBeta2() { return beta2; }

float NAdam::getEpsilon() { return epsilon; }

shared_ptr<Optimizer> NAdam::clone() const { return make_shared<NAdam>(*this); }

json NAdam::architectureJson() const {
    json j;
    j["optimizer_type"] = string("nadam");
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

json NAdam::serialize(thor_file::TarWriter &archiveWriter,
                      Stream stream,
                      shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                      std::string filenamePrefix,
                      bool saveOptimizerState) const {
    json j = Optimizer::serialize(archiveWriter, stream, physicalOptimizer, filenamePrefix, saveOptimizerState);
    if (saveOptimizerState) {
        shared_ptr<ThorImplementation::NAdam> physicalNAdam = dynamic_pointer_cast<ThorImplementation::NAdam>(physicalOptimizer);
        THOR_THROW_IF_FALSE(physicalNAdam != nullptr);
        // The step count the updates have reached (the architecture's t is the one they started from).
        j["t"] = physicalNAdam->getT();
    }
    return j;
}

shared_ptr<Optimizer> NAdam::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "nadam")
        throw runtime_error("Optimizer type mismatch in NAdam::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in NAdam::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float t = j.at("t").get<float>();
    float alpha = j.at("alpha").get<float>();
    float beta1 = j.at("beta1").get<float>();
    float beta2 = j.at("beta2").get<float>();
    float epsilon = j.at("epsilon").get<float>();

    NAdam nadam(originalId);
    nadam.readStateStorageOptionsJson(j);
    nadam.t = t;
    nadam.alpha = alpha;
    nadam.beta1 = beta1;
    nadam.beta2 = beta2;
    nadam.epsilon = epsilon;
    nadam.readSavedStateFiles(j, archiveReader);
    return nadam.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("nadam", &Thor::NAdam::deserialize);
    return true;
}();
}  // namespace

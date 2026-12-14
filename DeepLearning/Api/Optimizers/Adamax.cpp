#include "DeepLearning/Api/Optimizers/Adamax.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

Adamax::Adamax() : Optimizer() {}

Adamax::Adamax(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> Adamax::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalAdamax = make_shared<ThorImplementation::Adamax>(getId(), alpha, beta1, beta2, epsilon);
    applyStateStorageOptions(*physicalAdamax);
    physicalAdamax->setT(shouldInitializeStateAsNew() ? 0.0f : t);
    return physicalAdamax;
}

void Adamax::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void Adamax::setBeta1(float newBeta1) {
    THOR_THROW_IF_FALSE(newBeta1 >= 0.0f && newBeta1 < 1.0f);
    beta1 = newBeta1;
}

void Adamax::setBeta2(float newBeta2) {
    THOR_THROW_IF_FALSE(newBeta2 >= 0.0f && newBeta2 < 1.0f);
    beta2 = newBeta2;
}

void Adamax::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

float Adamax::getAlpha() { return alpha; }

float Adamax::getBeta1() { return beta1; }

float Adamax::getBeta2() { return beta2; }

float Adamax::getEpsilon() { return epsilon; }

shared_ptr<Optimizer> Adamax::clone() const { return make_shared<Adamax>(*this); }

json Adamax::architectureJson() const {
    json j;
    j["optimizer_type"] = string("adamax");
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

json Adamax::serialize(thor_file::TarWriter &archiveWriter,
                       Stream stream,
                       shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                       std::string filenamePrefix,
                       bool saveOptimizerState) const {
    json j = Optimizer::serialize(archiveWriter, stream, physicalOptimizer, filenamePrefix, saveOptimizerState);
    if (saveOptimizerState) {
        shared_ptr<ThorImplementation::Adamax> physicalAdamax = dynamic_pointer_cast<ThorImplementation::Adamax>(physicalOptimizer);
        THOR_THROW_IF_FALSE(physicalAdamax != nullptr);
        // The step count the updates have reached (the architecture's t is the one they started from).
        j["t"] = physicalAdamax->getT();
    }
    return j;
}

shared_ptr<Optimizer> Adamax::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "adamax")
        throw runtime_error("Optimizer type mismatch in Adamax::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Adamax::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float t = j.at("t").get<float>();
    float alpha = j.at("alpha").get<float>();
    float beta1 = j.at("beta1").get<float>();
    float beta2 = j.at("beta2").get<float>();
    float epsilon = j.at("epsilon").get<float>();

    Adamax adamax(originalId);
    adamax.readStateStorageOptionsJson(j);
    adamax.t = t;
    adamax.alpha = alpha;
    adamax.beta1 = beta1;
    adamax.beta2 = beta2;
    adamax.epsilon = epsilon;
    adamax.readSavedStateFiles(j, archiveReader);
    return adamax.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("adamax", &Thor::Adamax::deserialize);
    return true;
}();
}  // namespace

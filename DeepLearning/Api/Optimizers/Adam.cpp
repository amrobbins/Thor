#include "DeepLearning/Api/Optimizers/Adam.h"
#include <optional>
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {

Adam::Adam() : Optimizer() {}

Adam::Adam(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> Adam::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    auto physicalAdam = make_shared<ThorImplementation::Adam>(getId(), alpha, beta1, beta2, epsilon, amsgrad);
    applyStateStorageOptions(*physicalAdam);
    physicalAdam->setT(shouldInitializeStateAsNew() ? 0.0f : t);
    return physicalAdam;
}

void Adam::setAlpha(float newAlpha) {
    alpha = newAlpha;
}

void Adam::setBeta1(float newBeta1) {
    beta1 = newBeta1;
}

void Adam::setBeta2(float newBeta2) {
    beta2 = newBeta2;
}

void Adam::setEpsilon(float newEpsilon) {
    epsilon = newEpsilon;
}

float Adam::getAlpha() { return alpha; }

float Adam::getBeta1() { return beta1; }

float Adam::getBeta2() { return beta2; }

float Adam::getEpsilon() { return epsilon; }

bool Adam::getAmsgrad() { return amsgrad; }

shared_ptr<Optimizer> Adam::clone() const { return make_shared<Adam>(*this); }

json Adam::architectureJson() const {
    json j;
    j["optimizer_type"] = string("adam");
    j["version"] = getVersion();

    j["id"] = getId();

    // Get the params and weights from the physical layer.
    // Record the params and dump the weights to files.
    j["t"] = t;
    j["alpha"] = alpha;
    j["beta1"] = beta1;
    j["beta2"] = beta2;
    j["epsilon"] = epsilon;
    j["amsgrad"] = amsgrad;
    writeStateStorageOptionsJson(j);

    return j;
}

json Adam::serialize(thor_file::TarWriter &archiveWriter,
                     Stream stream,
                     shared_ptr<ThorImplementation::Optimizer> physicalOptimizer,
                     std::string filenamePrefix,
                     bool saveOptimizerState) const {
    json j = Optimizer::serialize(archiveWriter, stream, physicalOptimizer, filenamePrefix, saveOptimizerState);
    if (saveOptimizerState) {
        shared_ptr<ThorImplementation::Adam> physicalAdam = dynamic_pointer_cast<ThorImplementation::Adam>(physicalOptimizer);
        THOR_THROW_IF_FALSE(physicalAdam != nullptr);
        // The step count the updates have reached (the architecture's t is the one they started from).
        j["t"] = physicalAdam->getT();
    }
    return j;
}

shared_ptr<Optimizer> Adam::deserialize(shared_ptr<thor_file::TarReader> &archiveReader, const json &j) {
    if (j.at("optimizer_type").get<string>() != "adam")
        throw runtime_error("Optimizer type mismatch in Adam::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Adam::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float t = j.at("t").get<float>();
    float alpha = j.at("alpha").get<float>();
    float beta1 = j.at("beta1").get<float>();
    float beta2 = j.at("beta2").get<float>();
    float epsilon = j.at("epsilon").get<float>();
    bool amsgrad = j.at("amsgrad").get<bool>();

    Adam adam(originalId);
    adam.readStateStorageOptionsJson(j);
    adam.t = t;
    adam.alpha = alpha;
    adam.beta1 = beta1;
    adam.beta2 = beta2;
    adam.epsilon = epsilon;
    adam.amsgrad = amsgrad;
    adam.readSavedStateFiles(j, archiveReader);
    return adam.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("adam", &Thor::Adam::deserialize);
    return true;
}();
}  // namespace

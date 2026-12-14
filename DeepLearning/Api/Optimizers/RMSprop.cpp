#include "DeepLearning/Api/Optimizers/RMSprop.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

RMSprop::RMSprop() : Optimizer() {}

RMSprop::RMSprop(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> RMSprop::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalOptimizer = make_shared<ThorImplementation::RMSprop>(getId(), alpha, rho, epsilon);
    applyStateStorageOptions(*physicalOptimizer);
    return physicalOptimizer;
}

void RMSprop::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void RMSprop::setRho(float newRho) {
    THOR_THROW_IF_FALSE(newRho >= 0.0f && newRho < 1.0f);
    rho = newRho;
}

void RMSprop::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

float RMSprop::getAlpha() { return alpha; }

float RMSprop::getRho() { return rho; }

float RMSprop::getEpsilon() { return epsilon; }

shared_ptr<Optimizer> RMSprop::clone() const { return make_shared<RMSprop>(*this); }

json RMSprop::architectureJson() const {
    json j;
    j["optimizer_type"] = string("rmsprop");
    j["version"] = getVersion();
    j["id"] = getId();
    j["alpha"] = alpha;
    j["rho"] = rho;
    j["epsilon"] = epsilon;
    writeStateStorageOptionsJson(j);
    return j;
}

shared_ptr<Optimizer> RMSprop::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "rmsprop")
        throw runtime_error("Optimizer type mismatch in RMSprop::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in RMSprop::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float alpha = j.at("alpha").get<float>();
    float rho = j.at("rho").get<float>();
    float epsilon = j.at("epsilon").get<float>();

    RMSprop rmsprop(originalId);
    rmsprop.readStateStorageOptionsJson(j);
    rmsprop.alpha = alpha;
    rmsprop.rho = rho;
    rmsprop.epsilon = epsilon;
    rmsprop.readSavedStateFiles(j, archiveReader);
    return rmsprop.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("rmsprop", &Thor::RMSprop::deserialize);
    return true;
}();
}  // namespace

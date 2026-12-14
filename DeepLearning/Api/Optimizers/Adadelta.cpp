#include "DeepLearning/Api/Optimizers/Adadelta.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

Adadelta::Adadelta() : Optimizer() {}

Adadelta::Adadelta(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> Adadelta::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalOptimizer = make_shared<ThorImplementation::Adadelta>(getId(), alpha, rho, epsilon);
    applyStateStorageOptions(*physicalOptimizer);
    return physicalOptimizer;
}

void Adadelta::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void Adadelta::setRho(float newRho) {
    THOR_THROW_IF_FALSE(newRho >= 0.0f && newRho < 1.0f);
    rho = newRho;
}

void Adadelta::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

float Adadelta::getAlpha() { return alpha; }

float Adadelta::getRho() { return rho; }

float Adadelta::getEpsilon() { return epsilon; }

shared_ptr<Optimizer> Adadelta::clone() const { return make_shared<Adadelta>(*this); }

json Adadelta::architectureJson() const {
    json j;
    j["optimizer_type"] = string("adadelta");
    j["version"] = getVersion();
    j["id"] = getId();
    j["alpha"] = alpha;
    j["rho"] = rho;
    j["epsilon"] = epsilon;
    writeStateStorageOptionsJson(j);
    return j;
}

shared_ptr<Optimizer> Adadelta::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "adadelta")
        throw runtime_error("Optimizer type mismatch in Adadelta::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Adadelta::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float alpha = j.at("alpha").get<float>();
    float rho = j.at("rho").get<float>();
    float epsilon = j.at("epsilon").get<float>();

    Adadelta adadelta(originalId);
    adadelta.readStateStorageOptionsJson(j);
    adadelta.alpha = alpha;
    adadelta.rho = rho;
    adadelta.epsilon = epsilon;
    adadelta.readSavedStateFiles(j, archiveReader);
    return adadelta.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("adadelta", &Thor::Adadelta::deserialize);
    return true;
}();
}  // namespace

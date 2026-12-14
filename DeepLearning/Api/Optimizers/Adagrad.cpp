#include "DeepLearning/Api/Optimizers/Adagrad.h"

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/ThorError.h"

#include <memory>
#include <optional>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;

namespace Thor {

Adagrad::Adagrad() : Optimizer() {}

Adagrad::Adagrad(uint64_t originalId) : Optimizer(originalId) {}

shared_ptr<ThorImplementation::Optimizer> Adagrad::stamp(shared_ptr<ThorImplementation::TrainableLayer> trainableLayer) {
    (void)trainableLayer;
    auto physicalOptimizer = make_shared<ThorImplementation::Adagrad>(getId(), alpha, epsilon);
    applyStateStorageOptions(*physicalOptimizer);
    return physicalOptimizer;
}

void Adagrad::setAlpha(float newAlpha) {
    THOR_THROW_IF_FALSE(newAlpha > 0.0f);
    alpha = newAlpha;
}

void Adagrad::setEpsilon(float newEpsilon) {
    THOR_THROW_IF_FALSE(newEpsilon > 0.0f);
    epsilon = newEpsilon;
}

float Adagrad::getAlpha() { return alpha; }

float Adagrad::getEpsilon() { return epsilon; }

shared_ptr<Optimizer> Adagrad::clone() const { return make_shared<Adagrad>(*this); }

json Adagrad::architectureJson() const {
    json j;
    j["optimizer_type"] = string("adagrad");
    j["version"] = getVersion();
    j["id"] = getId();
    j["alpha"] = alpha;
    j["epsilon"] = epsilon;
    writeStateStorageOptionsJson(j);
    return j;
}

shared_ptr<Optimizer> Adagrad::deserialize(shared_ptr<thor_file::TarReader>& archiveReader, const json& j) {
    if (j.at("optimizer_type").get<string>() != "adagrad")
        throw runtime_error("Optimizer type mismatch in Adagrad::deserialize: " + j.at("optimizer_type").get<string>());
    if (j.at("version").get<string>() != "1.0.0")
        throw runtime_error("Unsupported version in Adagrad::deserialize: " + j["version"].get<string>());

    uint64_t originalId = j.at("id").get<uint64_t>();
    float alpha = j.at("alpha").get<float>();
    float epsilon = j.at("epsilon").get<float>();

    Adagrad adagrad(originalId);
    adagrad.readStateStorageOptionsJson(j);
    adagrad.alpha = alpha;
    adagrad.epsilon = epsilon;
    adagrad.readSavedStateFiles(j, archiveReader);
    return adagrad.clone();
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::Optimizer::registerLayer("adagrad", &Thor::Adagrad::deserialize);
    return true;
}();
}  // namespace

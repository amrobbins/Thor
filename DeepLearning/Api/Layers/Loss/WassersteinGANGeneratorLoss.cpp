#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Loss/WassersteinGANGeneratorLoss.h"

#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

constexpr const char* kFakeScoresName = "fake_scores";
constexpr const char* kLossName = "loss";

void validateScoreDType(const char* tensorName, DataType dtype) {
    if (!ThorImplementation::LossDType::isFloatingDType(dtype)) {
        throw runtime_error(string("Unsupported WassersteinGANGeneratorLoss ") + tensorName + " dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

ThorImplementation::DynamicExpression makeWassersteinGANGeneratorLossExpression() {
    ThorImplementation::Expression fakeScores = ThorImplementation::Expression::input(kFakeScoresName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression loss = (-fakeScores).withOutputDType(DataType::FP32);

    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

void WassersteinGANGeneratorLoss::buildSupportLayersAndAddToNetwork() {
    validateScoreDType("fake_scores", fakeScoresTensor.getDataType());
    THOR_THROW_IF_FALSE(!fakeScoresTensor.getDimensions().empty());

    MultiInputCustomLoss rawWassersteinGANGeneratorLoss = MultiInputCustomLoss::Builder()
                                                              .network(*network)
                                                              .lossExpression(makeWassersteinGANGeneratorLossExpression())
                                                              .input(kFakeScoresName, fakeScoresTensor)
                                                              .lossName(kLossName)
                                       .lossWeight(lossWeight.value_or(1.0f))
                                                              .reportsRawLoss()
                                                              .build();

    lossShaperInput = rawWassersteinGANGeneratorLoss.getLoss();

    finalizeLossReporting();
}

json WassersteinGANGeneratorLoss::architectureJson() const {
    json j;
    j["factory"] = Factory::Loss.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "wasserstein_gan_generator_loss";
    j["layer_name"] = string("layer") + to_string(getId());
    j["loss_shape"] = lossShape;
    j["fake_scores_tensor"] = fakeScoresTensor.architectureJson();
    j["loss_shaper_input_tensor"] = lossShaperInput.architectureJson();
    j["loss_tensor"] = lossTensor.architectureJson();
    ThorImplementation::addLossWeightToJson(j, lossWeight);
    return j;
}

void WassersteinGANGeneratorLoss::deserialize(const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in WassersteinGANGeneratorLoss::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "wasserstein_gan_generator_loss")
        throw runtime_error("Layer type mismatch in WassersteinGANGeneratorLoss::deserialize: " + j.at("layer_type").get<std::string>());

    uint64_t originalTensorId = j["fake_scores_tensor"].at("id").get<uint64_t>();
    Tensor fakeScores = network->getApiTensorByOriginalId(originalTensorId);

    WassersteinGANGeneratorLoss loss;
    loss.lossShape = j.at("loss_shape").get<LossShape>();

    loss.lossWeight = ThorImplementation::lossWeightFromJson(j);
    loss.fakeScoresTensor = fakeScores;
    loss.network = network;
    loss.initialized = true;
    loss.buildSupportLayersAndAddToNetwork();
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("wasserstein_gan_generator_loss", &Thor::WassersteinGANGeneratorLoss::deserialize);
    return true;
}();
}  // namespace

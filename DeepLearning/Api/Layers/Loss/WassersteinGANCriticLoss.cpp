#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Loss/WassersteinGANCriticLoss.h"

#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

constexpr const char* kRealScoresName = "real_scores";
constexpr const char* kFakeScoresName = "fake_scores";
constexpr const char* kLossName = "loss";

void validateScoreDType(const char* tensorName, DataType dtype) {
    if (!ThorImplementation::LossDType::isFloatingDType(dtype)) {
        throw runtime_error(string("Unsupported WassersteinGANCriticLoss ") + tensorName + " dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

void validateWassersteinGANCriticDTypes(DataType realScoresDType, DataType fakeScoresDType) {
    validateScoreDType("real_scores", realScoresDType);
    validateScoreDType("fake_scores", fakeScoresDType);
    if (realScoresDType != fakeScoresDType)
        throw runtime_error("WassersteinGANCriticLoss real_scores and fake_scores tensors must have the same dtype.");
}

ThorImplementation::DynamicExpression makeWassersteinGANCriticLossExpression() {
    ThorImplementation::Expression realScores = ThorImplementation::Expression::input(kRealScoresName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression fakeScores = ThorImplementation::Expression::input(kFakeScoresName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression loss = (fakeScores - realScores).withOutputDType(DataType::FP32);

    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

void WassersteinGANCriticLoss::buildSupportLayersAndAddToNetwork() {
    validateWassersteinGANCriticDTypes(realScoresTensor.getDataType(), fakeScoresTensor.getDataType());
    THOR_THROW_IF_FALSE(!realScoresTensor.getDimensions().empty());
    THOR_THROW_IF_FALSE(realScoresTensor.getDimensions() == fakeScoresTensor.getDimensions());

    MultiInputCustomLoss rawWassersteinGANCriticLoss = MultiInputCustomLoss::Builder()
                                                           .network(*network)
                                                           .lossExpression(makeWassersteinGANCriticLossExpression())
                                                           .input(kRealScoresName, realScoresTensor)
                                                           .input(kFakeScoresName, fakeScoresTensor)
                                                           .lossName(kLossName)
                                       .lossWeight(lossWeight.value_or(1.0f))
                                                           .reportsRawLoss()
                                                           .build();

    lossShaperInput = rawWassersteinGANCriticLoss.getLoss();

    finalizeLossReporting();
}

json WassersteinGANCriticLoss::architectureJson() const {
    json j;
    j["factory"] = Factory::Loss.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "wasserstein_gan_critic_loss";
    j["layer_name"] = string("layer") + to_string(getId());
    j["loss_shape"] = lossShape;
    j["real_scores_tensor"] = realScoresTensor.architectureJson();
    j["fake_scores_tensor"] = fakeScoresTensor.architectureJson();
    j["loss_shaper_input_tensor"] = lossShaperInput.architectureJson();
    j["loss_tensor"] = lossTensor.architectureJson();
    ThorImplementation::addLossWeightToJson(j, lossWeight);
    return j;
}

void WassersteinGANCriticLoss::deserialize(const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in WassersteinGANCriticLoss::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "wasserstein_gan_critic_loss")
        throw runtime_error("Layer type mismatch in WassersteinGANCriticLoss::deserialize: " + j.at("layer_type").get<std::string>());

    uint64_t originalTensorId = j["real_scores_tensor"].at("id").get<uint64_t>();
    Tensor realScores = network->getApiTensorByOriginalId(originalTensorId);
    originalTensorId = j["fake_scores_tensor"].at("id").get<uint64_t>();
    Tensor fakeScores = network->getApiTensorByOriginalId(originalTensorId);

    WassersteinGANCriticLoss loss;
    loss.lossShape = j.at("loss_shape").get<LossShape>();

    loss.lossWeight = ThorImplementation::lossWeightFromJson(j);
    loss.realScoresTensor = realScores;
    loss.fakeScoresTensor = fakeScores;
    loss.network = network;
    loss.initialized = true;
    loss.buildSupportLayersAndAddToNetwork();
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("wasserstein_gan_critic_loss", &Thor::WassersteinGANCriticLoss::deserialize);
    return true;
}();
}  // namespace

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Loss/HingeGANDiscriminatorLoss.h"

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
    if (dtype != DataType::FP16 && dtype != DataType::FP32) {
        throw runtime_error(string("Unsupported HingeGANDiscriminatorLoss ") + tensorName + " dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

void validateHingeGANDiscriminatorDTypes(DataType realScoresDType, DataType fakeScoresDType) {
    validateScoreDType("real_scores", realScoresDType);
    validateScoreDType("fake_scores", fakeScoresDType);
    if (realScoresDType != fakeScoresDType)
        throw runtime_error("HingeGANDiscriminatorLoss real_scores and fake_scores tensors must have the same dtype.");
}

ThorImplementation::DynamicExpression makeHingeGANDiscriminatorLossExpression(DataType lossDataType) {
    validateScoreDType("loss", lossDataType);

    ThorImplementation::Expression realScores = ThorImplementation::Expression::input(kRealScoresName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression fakeScores = ThorImplementation::Expression::input(kFakeScoresName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression zero(0.0);
    ThorImplementation::Expression one(1.0);

    // max(x, 0), written so the gradient at x = 0 is 0.
    ThorImplementation::Expression realMargin = one - realScores;
    ThorImplementation::Expression fakeMargin = one + fakeScores;
    ThorImplementation::Expression realHinge = ThorImplementation::Expression::where(realMargin > zero, realMargin, zero);
    ThorImplementation::Expression fakeHinge = ThorImplementation::Expression::where(fakeMargin > zero, fakeMargin, zero);
    ThorImplementation::Expression loss = (realHinge + fakeHinge).withOutputDType(lossDataType);

    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

void HingeGANDiscriminatorLoss::buildSupportLayersAndAddToNetwork() {
    validateHingeGANDiscriminatorDTypes(realScoresTensor.getDataType(), fakeScoresTensor.getDataType());
    THOR_THROW_IF_FALSE(!realScoresTensor.getDimensions().empty());
    THOR_THROW_IF_FALSE(realScoresTensor.getDimensions() == fakeScoresTensor.getDimensions());

    MultiInputCustomLoss rawHingeGANDiscriminatorLoss = MultiInputCustomLoss::Builder()
                                                            .network(*network)
                                                            .lossExpression(makeHingeGANDiscriminatorLossExpression(lossDataType))
                                                            .input(kRealScoresName, realScoresTensor)
                                                            .input(kFakeScoresName, fakeScoresTensor)
                                                            .lossName(kLossName)
                                                            .lossDataType(lossDataType)
                                       .lossWeight(lossWeight.value_or(1.0f))
                                                            .reportsRawLoss()
                                                            .build();

    lossShaperInput = rawHingeGANDiscriminatorLoss.getLoss();

    finalizeLossReporting();
}

json HingeGANDiscriminatorLoss::architectureJson() const {
    json j;
    j["factory"] = Factory::Loss.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "hinge_gan_discriminator_loss";
    j["layer_name"] = string("layer") + to_string(getId());
    j["loss_shape"] = lossShape;
    j["loss_data_type"] = lossDataType;
    j["real_scores_tensor"] = realScoresTensor.architectureJson();
    j["fake_scores_tensor"] = fakeScoresTensor.architectureJson();
    j["loss_shaper_input_tensor"] = lossShaperInput.architectureJson();
    j["loss_tensor"] = lossTensor.architectureJson();
    ThorImplementation::addLossWeightToJson(j, lossWeight);
    return j;
}

void HingeGANDiscriminatorLoss::deserialize(const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in HingeGANDiscriminatorLoss::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "hinge_gan_discriminator_loss")
        throw runtime_error("Layer type mismatch in HingeGANDiscriminatorLoss::deserialize: " + j.at("layer_type").get<std::string>());

    uint64_t originalTensorId = j["real_scores_tensor"].at("id").get<uint64_t>();
    Tensor realScores = network->getApiTensorByOriginalId(originalTensorId);
    originalTensorId = j["fake_scores_tensor"].at("id").get<uint64_t>();
    Tensor fakeScores = network->getApiTensorByOriginalId(originalTensorId);

    HingeGANDiscriminatorLoss hingeGANDiscriminatorLoss;
    hingeGANDiscriminatorLoss.lossShape = j.at("loss_shape").get<LossShape>();
    hingeGANDiscriminatorLoss.lossDataType = j.at("loss_data_type").get<DataType>();

    hingeGANDiscriminatorLoss.lossWeight = ThorImplementation::lossWeightFromJson(j);
    hingeGANDiscriminatorLoss.realScoresTensor = realScores;
    hingeGANDiscriminatorLoss.fakeScoresTensor = fakeScores;
    hingeGANDiscriminatorLoss.network = network;
    hingeGANDiscriminatorLoss.initialized = true;
    hingeGANDiscriminatorLoss.buildSupportLayersAndAddToNetwork();
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("hinge_gan_discriminator_loss", &Thor::HingeGANDiscriminatorLoss::deserialize);
    return true;
}();
}  // namespace

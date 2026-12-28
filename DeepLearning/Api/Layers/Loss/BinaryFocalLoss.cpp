#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "DeepLearning/Api/Layers/Loss/BinaryFocalLoss.h"
#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropyMath.h"

#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

#include <cmath>
#include <optional>

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

constexpr const char* kPredictionsName = "predictions";
constexpr const char* kLabelsName = "labels";
constexpr const char* kLossName = "loss";
constexpr const char* kGradientName = "predictions_grad";
constexpr double kFocalEpsilon = 1.0e-7;
// A whole gamma up to this is raised by multiplication (below).
constexpr float kMostMultipliedGamma = 8.0f;

using ThorImplementation::Expression;

void validateLabelsDType(DataType dtype) {
    switch (dtype) {
        case DataType::BOOLEAN:
        case DataType::UINT8:
        case DataType::UINT16:
        case DataType::UINT32:
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return;
        default:
            throw runtime_error("Unsupported BinaryFocalLoss label dtype: " + ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

void validatePredictionsDType(DataType dtype) {
    if (!ThorImplementation::LossDType::isFloatingDType(dtype)) {
        throw runtime_error("Unsupported BinaryFocalLoss predictions dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

Expression binaryAlphaFactor(const Expression& labels, float alpha) {
    const Expression one(1.0);
    const Expression alphaExpr(alpha);
    return labels * alphaExpr + (one - labels) * (one - alphaExpr);
}

// The loss, alpha_y * bce * w, with bce BCE with logits, pt = exp(-bce) and w = m^gamma, m = max(1 - pt, eps) (the clamp
// keeps w's derivative finite where pt rounds to 1); and its gradient in the logits, from bce's, g = sigmoid(x) - y:
//   alpha_y * g * (w + gamma * bce * pt * m^(gamma - 1)) where 1 - pt > eps, alpha_y * g * w where the clamp holds,
// and alpha_y * g for gamma 0. A whole gamma of at most kMostMultipliedGamma is raised by multiplication, more accurate
// than powf and much cheaper: BF16's fused loss, gradient and sum at gamma 2 in 880 SASS instructions, against 1776 with
// pow and 2712 for log1pf with autodiff's gradient (BCE's own: 696; plans/Thor_Reducer_Fusion_Log8_2026-12-25.md).
struct BinaryFocal {
    Expression loss;
    Expression gradient;
};

BinaryFocal binaryFocal(float gamma, float alpha) {
    const Expression logits = Expression::input(kPredictionsName, DataType::FP32, DataType::FP32);
    const Expression labels = Expression::input(kLabelsName, DataType::FP32, DataType::FP32);
    const Expression zero(0.0), one(1.0);
    const Expression bce = BinaryCrossEntropyMath::withLogits(logits, labels);
    const Expression g = BinaryCrossEntropyMath::gradientWithLogits(logits, labels);
    const Expression alphaFactor = binaryAlphaFactor(labels, alpha);
    if (gamma == 0.0f) return {alphaFactor * bce, alphaFactor * g};

    const Expression pt = (-bce).exp();
    const Expression m = (one - pt).max(Expression(kFocalEpsilon));
    // m^gamma and m^(gamma - 1).
    std::optional<Expression> weight, belowWeight;
    if (gamma == std::floor(gamma) && gamma <= kMostMultipliedGamma) {
        const int whole = static_cast<int>(gamma);
        belowWeight = one;
        if (whole >= 2) {
            belowWeight = m;
            for (int k = 2; k < whole; ++k) belowWeight = *belowWeight * m;
        }
        weight = whole == 1 ? m : *belowWeight * m;
    } else {
        weight = m.pow(Expression(gamma));
        belowWeight = *weight / m;
    }
    const Expression focalSlope = Expression::where((one - pt) > Expression(kFocalEpsilon), Expression(gamma) * bce * pt * *belowWeight, zero);
    return {alphaFactor * bce * *weight, alphaFactor * g * (*weight + focalSlope)};
}

ThorImplementation::DynamicExpression makeBinaryFocalLossExpression(float gamma, float alpha) {
    const Expression loss = binaryFocal(gamma, alpha).loss.withOutputDType(DataType::FP32);
    ThorImplementation::ExpressionDefinition definition = ThorImplementation::ExpressionDefinition::fromOutputs(Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

ThorImplementation::DynamicExpression makeBinaryFocalGradientExpression(float gamma, float alpha, DataType predictionsDataType) {
    const Expression gradient = binaryFocal(gamma, alpha).gradient.withOutputDType(predictionsDataType);
    ThorImplementation::ExpressionDefinition definition = ThorImplementation::ExpressionDefinition::fromOutputs(Expression::outputs({{kGradientName, gradient}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

void BinaryFocalLoss::buildSupportLayersAndAddToNetwork() {
    validatePredictionsDType(predictionsTensor.getDataType());
    validateLabelsDType(labelsTensor.getDataType());
    THOR_THROW_IF_FALSE(gamma >= 0.0f);
    THOR_THROW_IF_FALSE(alpha >= 0.0f && alpha <= 1.0f);

    if (isRagged()) {
        RaggedCustomLoss rawBinaryFocalLoss = RaggedCustomLoss::Builder()
                                                  .network(*network)
                                                  .lossExpression(makeBinaryFocalLossExpression(gamma, alpha))
                                                  .gradientExpression(makeBinaryFocalGradientExpression(gamma, alpha, predictionsTensor.getDataType()))
                                                  .predictions(raggedPredictionsTensor.value())
                                                  .labels(raggedLabelsTensor.value())
                                                  .predictionsName(kPredictionsName)
                                                  .labelsName(kLabelsName)
                                                  .lossName(kLossName)
                                                  .lossWeight(lossWeight.value_or(1.0f))
                                                  .build();
        raggedRawLossTensor = rawBinaryFocalLoss.getRaggedRawLoss();
        lossShaperInput = raggedRawLossTensor->getValues();
        if (lossShape == LossShape::NONE) {
            lossTensor = lossShaperInput;
            Stub::Builder().network(*network).inputTensor(lossShaperInput).build();
        } else if (lossShape == LossShape::RAW) {
            lossTensor = lossShaperInput;
        } else if (lossShape == LossShape::PER_EXAMPLE) {
            lossTensor = RaggedLossShaper::Builder()
                             .network(*network)
                             .lossInput(raggedRawLossTensor.value())
                             .reportsPerExampleLoss()
                             .build()
                             .getLossOutput();
        } else if (lossShape == LossShape::BATCH) {
            lossTensor = RaggedLossShaper::Builder()
                             .network(*network)
                             .lossInput(raggedRawLossTensor.value())
                             .reportsBatchLoss()
                             .build()
                             .getLossOutput();
        } else {
            THOR_UNREACHABLE();
        }
        return;
    }

    CustomLoss rawBinaryFocalLoss = CustomLoss::Builder()
                                        .network(*network)
                                        .lossExpression(makeBinaryFocalLossExpression(gamma, alpha))
                                        .gradientExpression(makeBinaryFocalGradientExpression(gamma, alpha, predictionsTensor.getDataType()))
                                        .predictions(predictionsTensor)
                                        .labels(labelsTensor)
                                        .predictionsName(kPredictionsName)
                                        .labelsName(kLabelsName)
                                        .lossName(kLossName)
                                        .lossWeight(lossWeight.value_or(1.0f))
                                        .reportsRawLoss()
                                        .build();
    lossShaperInput = rawBinaryFocalLoss.getLoss();
    finalizeLossReporting();
}

json BinaryFocalLoss::architectureJson() const {
    json j = Loss::architectureJson();
    j["loss_shape"] = lossShape;
    j["gamma"] = gamma;
    j["alpha"] = alpha;
    // Ragged: the predictions, the labels and every other operand, in their own *_tensor slots, and the raw
    // loss (loss_shaper_input_tensor) lie on the predictions' row partition.
    SegmentedPrimitiveDetail::writeUseRaggedAndRowPartition(j, raggedPredictionsTensor);
    return j;
}

void BinaryFocalLoss::deserialize(const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in BinaryFocalLoss::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "binary_focal_loss")
        throw runtime_error("Layer type mismatch in BinaryFocalLoss::deserialize: " + j.at("layer_type").get<std::string>());

    if (const std::optional<Tensor> partition =
            SegmentedPrimitiveDetail::readUseRaggedAndRowPartition(j, network, "BinaryFocalLoss")) {
        RaggedTensor predictions = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("predictions_tensor"), *partition, network, "BinaryFocalLoss");
        RaggedTensor labels = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("labels_tensor"), *partition, network, "BinaryFocalLoss");
        BinaryFocalLoss::Builder builder;
        builder.network(*network)
            .predictions(predictions)
            .labels(labels)
            .focusingParameter(j.at("gamma").get<float>())
            .alpha(j.at("alpha").get<float>())
            .lossWeight(ThorImplementation::lossWeightFromJson(j).value_or(1.0f));
        switch (j.at("loss_shape").get<LossShape>()) {
            case LossShape::NONE: builder.reportsNoLoss(); break;
            case LossShape::BATCH: builder.reportsBatchLoss(); break;
            case LossShape::PER_EXAMPLE: builder.reportsPerExampleLoss(); break;
            case LossShape::RAW: builder.reportsRawLoss(); break;
            case LossShape::PER_OUTPUT:
                throw runtime_error("Serialized BinaryFocalLoss cannot use LossShape::PER_OUTPUT.");
        }
        (void)builder.build();
        return;
    }

    uint64_t originalTensorId = j["predictions_tensor"].at("id").get<uint64_t>();
    Tensor predictions = network->getApiTensorByOriginalId(originalTensorId);
    originalTensorId = j["labels_tensor"].at("id").get<uint64_t>();
    Tensor labels = network->getApiTensorByOriginalId(originalTensorId);

    BinaryFocalLoss binaryFocalLoss;
    binaryFocalLoss.lossShape = j.at("loss_shape").get<LossShape>();

    binaryFocalLoss.lossWeight = ThorImplementation::lossWeightFromJson(j);
    binaryFocalLoss.gamma = j.at("gamma").get<float>();
    binaryFocalLoss.alpha = j.at("alpha").get<float>();
    binaryFocalLoss.predictionsTensor = predictions;
    binaryFocalLoss.labelsTensor = labels;
    binaryFocalLoss.network = network;
    binaryFocalLoss.initialized = true;
    binaryFocalLoss.buildSupportLayersAndAddToNetwork();
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("binary_focal_loss", &Thor::BinaryFocalLoss::deserialize);
    return true;
}();
}  // namespace

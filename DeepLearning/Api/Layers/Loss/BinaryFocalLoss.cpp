#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "DeepLearning/Api/Layers/Loss/BinaryFocalLoss.h"

#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

#include <cmath>

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

constexpr const char* kPredictionsName = "predictions";
constexpr const char* kLabelsName = "labels";
constexpr const char* kLossName = "loss";
constexpr double kFocalEpsilon = 1.0e-7;

void validateLabelsDType(DataType dtype) {
    switch (dtype) {
        case DataType::BOOLEAN:
        case DataType::UINT8:
        case DataType::UINT16:
        case DataType::UINT32:
        case DataType::FP16:
        case DataType::FP32:
            return;
        default:
            throw runtime_error("Unsupported BinaryFocalLoss label dtype: " + ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

void validatePredictionsDType(DataType dtype) {
    if (dtype != DataType::FP16 && dtype != DataType::FP32) {
        throw runtime_error("Unsupported BinaryFocalLoss predictions dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

ThorImplementation::Expression binaryCrossEntropyWithLogits(const ThorImplementation::Expression& logits,
                                                            const ThorImplementation::Expression& labels) {
    ThorImplementation::Expression zero(0.0);
    // Numerically stable BCE-with-logits:
    //   max(x, 0) - x * y + log1p(exp(-abs(x)))
    return logits.max(zero) - (logits * labels) + (-logits.abs()).exp().log1p();
}

ThorImplementation::Expression binaryAlphaFactor(const ThorImplementation::Expression& labels, float alpha) {
    ThorImplementation::Expression one(1.0);
    ThorImplementation::Expression alphaExpr(alpha);
    return labels * alphaExpr + (one - labels) * (one - alphaExpr);
}

ThorImplementation::DynamicExpression makeBinaryFocalLossExpression(DataType lossDataType, float gamma, float alpha) {
    validatePredictionsDType(lossDataType);

    ThorImplementation::Expression logits = ThorImplementation::Expression::input(kPredictionsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression labels = ThorImplementation::Expression::input(kLabelsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression one(1.0);
    ThorImplementation::Expression bce = binaryCrossEntropyWithLogits(logits, labels);
    ThorImplementation::Expression alphaFactor = binaryAlphaFactor(labels, alpha);

    ThorImplementation::Expression loss = alphaFactor * bce;
    if (gamma != 0.0f) {
        ThorImplementation::Expression pt = (-bce).exp();
        // Clamped so the weight's derivative, gamma (1 - pt)^(gamma - 1), stays finite where pt rounds to 1.
        ThorImplementation::Expression focalWeight =
            (one - pt).max(ThorImplementation::Expression(kFocalEpsilon)).pow(ThorImplementation::Expression(gamma));
        loss = loss * focalWeight;
    }

    loss = loss.withOutputDType(lossDataType);
    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{kLossName, loss}}));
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
                                                  .lossExpression(makeBinaryFocalLossExpression(lossDataType, gamma, alpha))
                                                  .predictions(raggedPredictionsTensor.value())
                                                  .labels(raggedLabelsTensor.value())
                                                  .predictionsName(kPredictionsName)
                                                  .labelsName(kLabelsName)
                                                  .lossName(kLossName)
                                                  .lossDataType(lossDataType)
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
                                        .lossExpression(makeBinaryFocalLossExpression(lossDataType, gamma, alpha))
                                        .predictions(predictionsTensor)
                                        .labels(labelsTensor)
                                        .predictionsName(kPredictionsName)
                                        .labelsName(kLabelsName)
                                        .lossName(kLossName)
                                        .lossDataType(lossDataType)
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
            .lossDataType(j.at("loss_data_type").get<DataType>())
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
    binaryFocalLoss.lossDataType = j.at("loss_data_type").get<DataType>();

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

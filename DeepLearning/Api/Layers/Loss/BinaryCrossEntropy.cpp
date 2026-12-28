#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/BinaryCrossEntropyMath.h"

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

#include <iterator>

using namespace std;
using json = nlohmann::json;

namespace Thor {

using ThorImplementation::Expression;

namespace BinaryCrossEntropyMath {

// With BCE's own gradient it brings BCE's fused loss and sum from 76 instructions an element to 51 (BF16;
// plans/Thor_Reducer_Fusion_Log8_2026-12-25.md).
Expression log1pOnUnitInterval(const Expression &t) {
    static constexpr double kCoefficients[] = {1.0,
                                               -0.4999990165233612,
                                               0.3332997262477875,
                                               -0.24954210221767426,
                                               0.19676291942596436,
                                               -0.15306547284126282,
                                               0.10605211555957794,
                                               -0.056974586099386215,
                                               0.019859399646520615,
                                               -0.00324578327126801};
    constexpr size_t degree = std::size(kCoefficients) - 1;
    Expression polynomial(kCoefficients[degree]);
    for (size_t k = degree; k-- > 0;) polynomial = polynomial * t + Expression(kCoefficients[k]);
    return polynomial * t;
}

Expression withLogits(const Expression &logits, const Expression &labels) {
    const Expression zero(0.0);
    return logits.max(zero) - (logits * labels) + log1pOnUnitInterval((-logits.abs()).exp());
}

// Autodiff of withLogits gives the same value through max's and abs's ties, and as 1 - t / (1 + t) where x > 0, in 8
// instructions an element more; this rounds once less.
Expression gradientWithLogits(const Expression &logits, const Expression &labels) {
    const Expression zero(0.0), one(1.0);
    const Expression t = (-logits.abs()).exp();
    const Expression r = one / (one + t);
    return Expression::where(logits >= zero, r, t * r) - labels;
}

}  // namespace BinaryCrossEntropyMath

namespace {

constexpr const char *kPredictionsName = "predictions";
constexpr const char *kLabelsName = "labels";
constexpr const char *kLossName = "loss";
constexpr const char *kGradientName = "predictions_grad";

ThorImplementation::DynamicExpression makeBinaryCrossEntropyLossExpression() {
    const Expression logits = Expression::input(kPredictionsName, DataType::FP32, DataType::FP32);
    const Expression labels = Expression::input(kLabelsName, DataType::FP32, DataType::FP32);
    const Expression loss = BinaryCrossEntropyMath::withLogits(logits, labels).withOutputDType(DataType::FP32);
    ThorImplementation::ExpressionDefinition definition = ThorImplementation::ExpressionDefinition::fromOutputs(Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

ThorImplementation::DynamicExpression makeBinaryCrossEntropyGradientExpression(DataType predictionsDataType) {
    const Expression logits = Expression::input(kPredictionsName, DataType::FP32, DataType::FP32);
    const Expression labels = Expression::input(kLabelsName, DataType::FP32, DataType::FP32);
    const Expression gradient = BinaryCrossEntropyMath::gradientWithLogits(logits, labels).withOutputDType(predictionsDataType);
    ThorImplementation::ExpressionDefinition definition = ThorImplementation::ExpressionDefinition::fromOutputs(Expression::outputs({{kGradientName, gradient}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

void BinaryCrossEntropy::buildSupportLayersAndAddToNetwork() {
    if (isRagged()) {
        if (lossShape == LossShape::PER_OUTPUT)
            throw invalid_argument("BinaryCrossEntropy LossShape::PER_OUTPUT is undefined for ragged sequences.");
        THOR_THROW_IF_FALSE(ThorImplementation::LossDType::isFloatingDType(predictionsTensor.getDataType()));

        RaggedCustomLoss rawBinaryCrossEntropy = RaggedCustomLoss::Builder()
                                                     .network(*network)
                                                     .lossExpression(makeBinaryCrossEntropyLossExpression())
                                                     .gradientExpression(makeBinaryCrossEntropyGradientExpression(predictionsTensor.getDataType()))
                                                     .predictions(raggedPredictionsTensor.value())
                                                     .labels(raggedLabelsTensor.value())
                                                     .predictionsName(kPredictionsName)
                                                     .labelsName(kLabelsName)
                                                     .lossName(kLossName)
                                                     .lossWeight(lossWeight.value_or(1.0f))
                                                     .build();
        raggedRawLossTensor = rawBinaryCrossEntropy.getRaggedRawLoss();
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

    THOR_THROW_IF_FALSE(ThorImplementation::LossDType::isFloatingDType(predictionsTensor.getDataType()));
    CustomLoss rawBinaryCrossEntropy = CustomLoss::Builder()
                                           .network(*network)
                                           .lossExpression(makeBinaryCrossEntropyLossExpression())
                                           .gradientExpression(makeBinaryCrossEntropyGradientExpression(predictionsTensor.getDataType()))
                                           .predictions(predictionsTensor)
                                           .labels(labelsTensor)
                                           .predictionsName(kPredictionsName)
                                           .labelsName(kLabelsName)
                                           .lossName(kLossName)
                                           .reportsRawLoss()
                                           .lossWeight(lossWeight.value_or(1.0f))
                                           .build();
    lossShaperInput = rawBinaryCrossEntropy.getLoss();
    finalizeLossReporting();
}

json BinaryCrossEntropy::architectureJson() const {
    if (isRagged()) {
        json j = Loss::architectureJson();
        j["layer_type"] = "binary_cross_entropy";
        j["loss_shape"] = lossShape;
        // Ragged: the predictions, the labels and the raw loss (loss_shaper_input_tensor) lie on the predictions'
        // row partition.
        SegmentedPrimitiveDetail::writeUseRaggedAndRowPartition(j, raggedPredictionsTensor);
        return j;
    }

    // The thing that is deserialized must be just the base layer, any helper layers
    // are themselves deserialized. So loss_shape is set to RAW.

    json j;
    j["factory"] = Layer::Factory::Loss.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "binary_cross_entropy";
    string layerName = string("layer") + to_string(getId());
    j["layer_name"] = layerName;
    j["loss_shape"] = LossShape::RAW;
    j["labels_tensor"] = labelsTensor.architectureJson();
    j["predictions_tensor"] = predictionsTensor.architectureJson();
    j["loss_shaper_input_tensor"] = lossShaperInput.architectureJson();
    j["loss_tensor"] = lossTensor.architectureJson();

    ThorImplementation::addLossWeightToJson(j, lossWeight);
    j["use_ragged"] = false;
    return j;
}

void BinaryCrossEntropy::deserialize(const json &j, Network *network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in BinaryCrossEntropy::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "binary_cross_entropy")
        throw runtime_error("Layer type mismatch in BinaryCrossEntropy::deserialize: " + j.at("layer_type").get<std::string>());

    if (const std::optional<Tensor> partition =
            SegmentedPrimitiveDetail::readUseRaggedAndRowPartition(j, network, "BinaryCrossEntropy")) {
        RaggedTensor predictions = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("predictions_tensor"), *partition, network, "BinaryCrossEntropy");
        RaggedTensor labels = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("labels_tensor"), *partition, network, "BinaryCrossEntropy");
        BinaryCrossEntropy::Builder builder;
        builder.network(*network).predictions(predictions).labels(labels);
        builder.lossWeight(ThorImplementation::lossWeightFromJson(j).value_or(1.0f));
        switch (j.at("loss_shape").get<LossShape>()) {
            case LossShape::NONE: builder.reportsNoLoss(); break;
            case LossShape::BATCH: builder.reportsBatchLoss(); break;
            case LossShape::PER_EXAMPLE: builder.reportsPerExampleLoss(); break;
            case LossShape::RAW: builder.reportsRawLoss(); break;
            case LossShape::PER_OUTPUT:
                throw runtime_error("Serialized ragged BinaryCrossEntropy cannot use LossShape::PER_OUTPUT.");
        }
        (void)builder.build();
        return;
    }

    // A dense BinaryCrossEntropy never enters the network (its raw CustomLoss and any loss shaper do, and are saved as
    // their own records), so Thor never writes a dense binary_cross_entropy record.
    throw runtime_error("BinaryCrossEntropy::deserialize: a dense binary_cross_entropy record is not one Thor writes.");
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("binary_cross_entropy", &Thor::BinaryCrossEntropy::deserialize);
    return true;
}();
}  // namespace

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Loss/CategoricalFocalLoss.h"

#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

constexpr const char* kPredictionsName = "predictions";
constexpr const char* kLabelsName = "labels";
constexpr const char* kLossName = "loss";
constexpr double kFocalEpsilon = 1.0e-7;

void validateLabelsDType(DataType dtype) {
    if (dtype != DataType::FP16 && dtype != DataType::FP32) {
        throw runtime_error("Unsupported CategoricalFocalLoss label dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

void validatePredictionsDType(DataType dtype) {
    if (dtype != DataType::FP16 && dtype != DataType::FP32) {
        throw runtime_error("Unsupported CategoricalFocalLoss predictions dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

ThorImplementation::DynamicExpression makeCategoricalFocalLossExpression(DataType lossDataType, float gamma, float alpha) {
    ThorImplementation::Expression logits = ThorImplementation::Expression::input(kPredictionsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression labels = ThorImplementation::Expression::input(kLabelsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression one(1.0);
    ThorImplementation::Expression probabilities = logits.softmax();
    ThorImplementation::Expression logProbabilities = logits.logSoftmax();
    ThorImplementation::Expression focalWeight = one;
    if (gamma != 0.0f)
        // Clamped so the weight's derivative, gamma (1 - p)^(gamma - 1), stays finite where p rounds to 1.
        focalWeight =
            (one - probabilities).max(ThorImplementation::Expression(kFocalEpsilon)).pow(ThorImplementation::Expression(gamma));
    ThorImplementation::Expression loss =
        (-(ThorImplementation::Expression(alpha) * labels * focalWeight * logProbabilities)).withOutputDType(lossDataType);
    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

void CategoricalFocalLoss::buildSupportLayersAndAddToNetwork() {
    validatePredictionsDType(predictionsTensor.getDataType());
    validateLabelsDType(labelsTensor.getDataType());
    THOR_THROW_IF_FALSE(gamma >= 0.0f);
    THOR_THROW_IF_FALSE(alpha >= 0.0f);

    if (isRagged()) {
        RaggedCustomLoss rawCategoricalFocalLoss =
            RaggedCustomLoss::Builder()
                .network(*network)
                .lossExpression(makeCategoricalFocalLossExpression(lossDataType, gamma, alpha))
                .predictions(raggedPredictionsTensor.value())
                .labels(raggedLabelsTensor.value())
                .predictionsName(kPredictionsName)
                .labelsName(kLabelsName)
                .lossName(kLossName)
                .lossDataType(lossDataType)
                .lossWeight(lossWeight.value_or(1.0f))
                .build();
        raggedRawLossTensor = rawCategoricalFocalLoss.getRaggedRawLoss();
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

    CustomLoss rawCategoricalFocalLoss = CustomLoss::Builder()
                                             .network(*network)
                                             .lossExpression(makeCategoricalFocalLossExpression(lossDataType, gamma, alpha))
                                             .predictions(predictionsTensor)
                                             .labels(labelsTensor)
                                             .predictionsName(kPredictionsName)
                                             .labelsName(kLabelsName)
                                             .lossName(kLossName)
                                             .lossDataType(lossDataType)
                                             .lossWeight(lossWeight.value_or(1.0f))
                                             .reportsRawLoss()
                                             .build();

    lossShaperInput = rawCategoricalFocalLoss.getLoss();

    finalizeLossReporting();
}

json CategoricalFocalLoss::architectureJson() const {
    json j = Loss::architectureJson();
    j["loss_shape"] = lossShape;
    j["gamma"] = gamma;
    j["alpha"] = alpha;
    // Ragged: the predictions, the labels and every other operand, in their own *_tensor slots, and the raw
    // loss (loss_shaper_input_tensor) lie on the predictions' row partition.
    SegmentedPrimitiveDetail::writeUseRaggedAndRowPartition(j, raggedPredictionsTensor);
    return j;
}

void CategoricalFocalLoss::deserialize(const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in CategoricalFocalLoss::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "categorical_focal_loss")
        throw runtime_error("Layer type mismatch in CategoricalFocalLoss::deserialize: " + j.at("layer_type").get<std::string>());

    if (const std::optional<Tensor> partition =
            SegmentedPrimitiveDetail::readUseRaggedAndRowPartition(j, network, "CategoricalFocalLoss")) {
        RaggedTensor predictions = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("predictions_tensor"), *partition, network, "CategoricalFocalLoss");
        RaggedTensor labels = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("labels_tensor"), *partition, network, "CategoricalFocalLoss");
        CategoricalFocalLoss::Builder builder;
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
                throw runtime_error("Serialized ragged CategoricalFocalLoss cannot use LossShape::PER_OUTPUT.");
        }
        (void)builder.build();
        return;
    }

    uint64_t originalTensorId = j["predictions_tensor"].at("id").get<uint64_t>();
    Tensor predictions = network->getApiTensorByOriginalId(originalTensorId);
    originalTensorId = j["labels_tensor"].at("id").get<uint64_t>();
    Tensor labels = network->getApiTensorByOriginalId(originalTensorId);

    CategoricalFocalLoss categoricalFocalLoss;
    categoricalFocalLoss.lossShape = j.at("loss_shape").get<LossShape>();
    categoricalFocalLoss.lossDataType = j.at("loss_data_type").get<DataType>();

    categoricalFocalLoss.lossWeight = ThorImplementation::lossWeightFromJson(j);
    categoricalFocalLoss.gamma = j.at("gamma").get<float>();
    categoricalFocalLoss.alpha = j.at("alpha").get<float>();
    categoricalFocalLoss.predictionsTensor = predictions;
    categoricalFocalLoss.labelsTensor = labels;
    categoricalFocalLoss.network = network;
    categoricalFocalLoss.initialized = true;
    categoricalFocalLoss.buildSupportLayersAndAddToNetwork();
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("categorical_focal_loss", &Thor::CategoricalFocalLoss::deserialize);
    return true;
}();
}  // namespace

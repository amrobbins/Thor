#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Loss/SoftTargetCrossEntropy.h"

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

void validateLabelsDType(DataType dtype) {
    if (dtype != DataType::FP16 && dtype != DataType::FP32) {
        throw runtime_error("Unsupported SoftTargetCrossEntropy label dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

void validatePredictionsDType(DataType dtype) {
    if (dtype != DataType::FP16 && dtype != DataType::FP32) {
        throw runtime_error("Unsupported SoftTargetCrossEntropy predictions dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

ThorImplementation::DynamicExpression makeSoftTargetCrossEntropyLossExpression(DataType lossDataType) {
    ThorImplementation::Expression logits = ThorImplementation::Expression::input(kPredictionsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression labels = ThorImplementation::Expression::input(kLabelsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression logProbabilities = logits.logSoftmax();
    ThorImplementation::Expression loss = (-(labels * logProbabilities)).withOutputDType(lossDataType);
    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

}  // namespace

void SoftTargetCrossEntropy::buildSupportLayersAndAddToNetwork() {
    validatePredictionsDType(predictionsTensor.getDataType());
    validateLabelsDType(labelsTensor.getDataType());

    if (isRagged()) {
        RaggedCustomLoss rawSoftTargetCrossEntropy =
            RaggedCustomLoss::Builder()
                .network(*network)
                .lossExpression(makeSoftTargetCrossEntropyLossExpression(lossDataType))
                .predictions(raggedPredictionsTensor.value())
                .labels(raggedLabelsTensor.value())
                .predictionsName(kPredictionsName)
                .labelsName(kLabelsName)
                .lossName(kLossName)
                .lossDataType(lossDataType)
                .lossWeight(lossWeight.value_or(1.0f))
                .build();
        raggedRawLossTensor = rawSoftTargetCrossEntropy.getRaggedRawLoss();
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

    CustomLoss rawSoftTargetCrossEntropy = CustomLoss::Builder()
                                               .network(*network)
                                               .lossExpression(makeSoftTargetCrossEntropyLossExpression(lossDataType))
                                               .predictions(predictionsTensor)
                                               .labels(labelsTensor)
                                               .predictionsName(kPredictionsName)
                                               .labelsName(kLabelsName)
                                               .lossName(kLossName)
                                               .lossDataType(lossDataType)
                                               .lossWeight(lossWeight.value_or(1.0f))
                                               .reportsRawLoss()
                                               .build();

    lossShaperInput = rawSoftTargetCrossEntropy.getLoss();

    finalizeLossReporting();
}

json SoftTargetCrossEntropy::architectureJson() const {
    json j = Loss::architectureJson();
    j["loss_shape"] = lossShape;
    // Ragged: the predictions, the labels and every other operand, in their own *_tensor slots, and the raw
    // loss (loss_shaper_input_tensor) lie on the predictions' row partition.
    SegmentedPrimitiveDetail::writeUseRaggedAndRowPartition(j, raggedPredictionsTensor);
    return j;
}

void SoftTargetCrossEntropy::deserialize(const json& j, Network* network) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in SoftTargetCrossEntropy::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != "soft_target_cross_entropy")
        throw runtime_error("Layer type mismatch in SoftTargetCrossEntropy::deserialize: " + j.at("layer_type").get<std::string>());

    if (const std::optional<Tensor> partition =
            SegmentedPrimitiveDetail::readUseRaggedAndRowPartition(j, network, "SoftTargetCrossEntropy")) {
        RaggedTensor predictions = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("predictions_tensor"), *partition, network, "SoftTargetCrossEntropy");
        RaggedTensor labels = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("labels_tensor"), *partition, network, "SoftTargetCrossEntropy");
        SoftTargetCrossEntropy::Builder builder;
        builder.network(*network)
            .predictions(predictions)
            .labels(labels)
            .lossDataType(j.at("loss_data_type").get<DataType>())
            .lossWeight(ThorImplementation::lossWeightFromJson(j).value_or(1.0f));
        switch (j.at("loss_shape").get<LossShape>()) {
            case LossShape::NONE: builder.reportsNoLoss(); break;
            case LossShape::BATCH: builder.reportsBatchLoss(); break;
            case LossShape::PER_EXAMPLE: builder.reportsPerExampleLoss(); break;
            case LossShape::RAW: builder.reportsRawLoss(); break;
            case LossShape::PER_OUTPUT:
                throw runtime_error("Serialized ragged SoftTargetCrossEntropy cannot use LossShape::PER_OUTPUT.");
        }
        (void)builder.build();
        return;
    }

    uint64_t originalTensorId = j["predictions_tensor"].at("id").get<uint64_t>();
    Tensor predictions = network->getApiTensorByOriginalId(originalTensorId);
    originalTensorId = j["labels_tensor"].at("id").get<uint64_t>();
    Tensor labels = network->getApiTensorByOriginalId(originalTensorId);

    SoftTargetCrossEntropy softTargetCrossEntropy;
    softTargetCrossEntropy.lossShape = j.at("loss_shape").get<LossShape>();
    softTargetCrossEntropy.lossDataType = j.at("loss_data_type").get<DataType>();

    softTargetCrossEntropy.lossWeight = ThorImplementation::lossWeightFromJson(j);
    softTargetCrossEntropy.predictionsTensor = predictions;
    softTargetCrossEntropy.labelsTensor = labels;
    softTargetCrossEntropy.network = network;
    softTargetCrossEntropy.initialized = true;
    softTargetCrossEntropy.buildSupportLayersAndAddToNetwork();
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("soft_target_cross_entropy", &Thor::SoftTargetCrossEntropy::deserialize);
    return true;
}();
}  // namespace

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Api/Layers/Loss/CategoricalCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"

#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "DeepLearning/Api/Layers/Utility/Stub.h"
#include "DeepLearning/Api/Layers/Utility/TypeConverter.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

using namespace std;
using json = nlohmann::json;

namespace Thor {
namespace {

constexpr const char* kPredictionsName = "predictions";
constexpr const char* kLabelsName = "labels";
constexpr const char* kLossName = "loss";

float labelSmoothingFromJson(const json& j) {
    const float epsilon = j.at("label_smoothing").get<float>();
    if (!(epsilon >= 0.0f && epsilon <= 1.0f))
        throw runtime_error("Serialized SparseCategoricalCrossEntropy label_smoothing must be 0 .. 1.");
    return epsilon;
}

void validateDenseTargetRaggedDType(const char* what, DataType dtype) {
    if (!ThorImplementation::LossDType::isFloatingDType(dtype)) {
        throw runtime_error(string("Unsupported ragged CategoricalCrossEntropy ") + what + " dtype: " +
                            ThorImplementation::TensorDescriptor::getElementTypeName(dtype));
    }
}

ThorImplementation::DynamicExpression makeRaggedCategoricalCrossEntropyLossExpression() {
    ThorImplementation::Expression logits = ThorImplementation::Expression::input(kPredictionsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression labels = ThorImplementation::Expression::input(kLabelsName, DataType::FP32, DataType::FP32);
    ThorImplementation::Expression loss = (-(labels * logits.logSoftmax())).withOutputDType(DataType::FP32);
    ThorImplementation::ExpressionDefinition definition =
        ThorImplementation::ExpressionDefinition::fromOutputs(ThorImplementation::Expression::outputs({{kLossName, loss}}));
    return ThorImplementation::DynamicExpression::fromExpressionDefinition(definition);
}

// The logits the fused kernels read: these, or FP8 logits widened to FP16 (fusedKernelLogitsDataType) by a converter
// the gradient comes back through.
Tensor fusedKernelLogits(Network &network, const Tensor &logits) {
    const DataType kernelDataType = CategoricalCrossEntropy::fusedKernelLogitsDataType(logits.getDataType());
    if (kernelDataType == logits.getDataType())
        return logits;
    return TypeConverter::Builder().network(network).featureInput(logits).newDataType(kernelDataType).build().getFeatureOutput().value();
}

RaggedTensor fusedKernelLogits(Network &network, const RaggedTensor &logits) {
    const DataType kernelDataType = CategoricalCrossEntropy::fusedKernelLogitsDataType(logits.getValuesDataType());
    if (kernelDataType == logits.getValuesDataType())
        return logits;
    return TypeConverter::Builder().network(network).featureInput(logits).newDataType(kernelDataType).build().getRaggedFeatureOutput().value();
}

}  // namespace

void CategoricalCrossEntropy::buildSupportLayersAndAddToNetwork() {
    if (isRagged()) {
        if (labelType == LabelType::SPARSE) {
            THOR_THROW_IF_FALSE(!logitsNativeLossAddedToNetwork);
            SparseCategoricalCrossEntropy::Builder sparseBuilder;
            sparseBuilder.network(*network)
                .predictions(fusedKernelLogits(*network, raggedPredictionsTensor.value()))
                .labels(raggedLabelsTensor.value())
                .numClasses(numClasses)
                .logitsNativeLossAddedToNetwork()
                .reportsRawLoss()
                .lossWeight(lossWeight.value_or(1.0f));
            if (ignoreIndex.has_value())
                sparseBuilder.ignoreIndex(ignoreIndex.value());
            if (raggedMaskTensor.has_value())
                sparseBuilder.mask(raggedMaskTensor.value());
            sparseBuilder.labelSmoothing(labelSmoothing);

            SparseCategoricalCrossEntropy rawSparseCrossEntropy;
            sparseBuilder.populateAndAdd(rawSparseCrossEntropy, LabelType::SPARSE, std::optional<uint32_t>(numClasses));
            raggedRawLossTensor = rawSparseCrossEntropy.getRaggedRawLoss();
            lossShaperInput = raggedRawLossTensor->getValues();
            // The predictions: the loss's probabilities output on the logits' partition (written when consumed).
            raggedProbabilitiesTensor = rawSparseCrossEntropy.getRaggedProbabilities();
            softmaxOutput = raggedProbabilitiesTensor->getValues();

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

        THOR_THROW_IF_FALSE(labelType == LabelType::DENSE);
        THOR_THROW_IF_FALSE(!logitsNativeLossAddedToNetwork);
        if (denseLabelsRunFused(lossShape, predictionsTensor.getDataType())) {
            // BATCH / PER_EXAMPLE / NONE: the fused loss on the logits, one loss a token (the per-class sum the shaper
            // took of the loss a class), the gradient, and the probabilities (the predictions) when consumed, over the
            // active tokens. Labels other than the kernel's logits type or FP32 are converted to that type first.
            const RaggedTensor fusedLogits = fusedKernelLogits(*network, raggedPredictionsTensor.value());
            const DataType logitsDataType = fusedLogits.getValuesDataType();
            RaggedTensor fusedLabels = raggedLabelsTensor.value();
            if (fusedLabels.getValuesDataType() != logitsDataType && fusedLabels.getValuesDataType() != DataType::FP32) {
                fusedLabels =
                    TypeConverter::Builder().network(*network).featureInput(fusedLabels).newDataType(logitsDataType).build()
                        .getRaggedFeatureOutput()
                        .value();
            }
            CategoricalCrossEntropy::Builder fusedBuilder;
            fusedBuilder.network(*network)
                .predictions(fusedLogits)
                .labels(fusedLabels)
                .logitsNativeLossAddedToNetwork()
                .reportsRawLoss()
                .lossWeight(lossWeight.value_or(1.0f));
            CategoricalCrossEntropy fusedCrossEntropy;
            fusedBuilder.populateAndAdd(fusedCrossEntropy, LabelType::DENSE, std::nullopt);
            raggedRawLossTensor = fusedCrossEntropy.getRaggedRawLoss();
            lossShaperInput = raggedRawLossTensor->getValues();
            raggedProbabilitiesTensor = fusedCrossEntropy.getRaggedProbabilities();
            softmaxOutput = raggedProbabilitiesTensor->getValues();
            if (lossShape == LossShape::NONE) {
                lossTensor = lossShaperInput;
                Stub::Builder().network(*network).inputTensor(lossShaperInput).build();
            } else {
                RaggedLossShaper::Builder shaper;
                shaper.network(*network).lossInput(raggedRawLossTensor.value());
                if (lossShape == LossShape::PER_EXAMPLE)
                    shaper.reportsPerExampleLoss();
                else
                    shaper.reportsBatchLoss();
                lossTensor = shaper.build().getLossOutput();
            }
            return;
        }

        // RAW: a loss a class, for inspection (as dense inputs): the expression loss on the logits, with the
        // predictions from a Softmax of the logits beside it (a Stub takes them where nothing else does).
        validateDenseTargetRaggedDType("predictions", predictionsTensor.getDataType());
        validateDenseTargetRaggedDType("labels", labelsTensor.getDataType());

        RaggedCustomLoss rawCrossEntropy =
            RaggedCustomLoss::Builder()
                .network(*network)
                .lossExpression(makeRaggedCategoricalCrossEntropyLossExpression())
                .predictions(raggedPredictionsTensor.value())
                .labels(raggedLabelsTensor.value())
                .predictionsName(kPredictionsName)
                .labelsName(kLabelsName)
                .lossName(kLossName)
                .lossWeight(lossWeight.value_or(1.0f))
                .build();
        const std::shared_ptr<Activation> predictionsSoftmax =
            Softmax::Builder().network(*network).featureInput(raggedPredictionsTensor.value()).build();
        raggedProbabilitiesTensor = predictionsSoftmax->getRaggedFeatureOutput().value();
        softmaxOutput = raggedProbabilitiesTensor->getValues();
        Stub::Builder().network(*network).inputTensor(softmaxOutput).build();
        raggedRawLossTensor = rawCrossEntropy.getRaggedRawLoss();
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

    if (labelType == LabelType::SPARSE) {
        THOR_THROW_IF_FALSE(!logitsNativeLossAddedToNetwork);
        SparseCategoricalCrossEntropy::Builder sparseBuilder;
        sparseBuilder.network(*network)
            .predictions(fusedKernelLogits(*network, predictionsTensor))
            .labels(labelsTensor)
            .numClasses(numClasses)
            .logitsNativeLossAddedToNetwork()
            .reportsRawLoss();
        sparseBuilder.lossWeight(lossWeight.value_or(1.0f));
        if (ignoreIndex.has_value())
            sparseBuilder.ignoreIndex(ignoreIndex.value());
        if (maskTensor.has_value())
            sparseBuilder.mask(maskTensor.value());
        sparseBuilder.labelSmoothing(labelSmoothing);

        SparseCategoricalCrossEntropy rawSparseCrossEntropy;
        sparseBuilder.populateAndAdd(rawSparseCrossEntropy, LabelType::SPARSE, std::optional<uint32_t>(numClasses));
        lossShaperInput = rawSparseCrossEntropy.getLoss();
        // The predictions: the loss's probabilities output (written by its launch when consumed).
        softmaxOutput = rawSparseCrossEntropy.getPredictions();

        finalizeLossReporting();
        return;
    }

    if (denseLabelsRunFused(lossShape, predictionsTensor.getDataType())) {
        // One fused loss on the logits: a loss a row, the gradient, and the probabilities (the predictions) when
        // consumed, in one read of the logits and the labels. It takes labels in the kernel's logits type or FP32; others
        // are converted to that type first.
        THOR_THROW_IF_FALSE(!logitsNativeLossAddedToNetwork);
        const Tensor fusedLogits = fusedKernelLogits(*network, predictionsTensor);
        const DataType logitsDataType = fusedLogits.getDataType();
        Tensor fusedLabels = labelsTensor;
        if (fusedLabels.getDataType() != logitsDataType && fusedLabels.getDataType() != DataType::FP32) {
            fusedLabels = TypeConverter::Builder()
                              .network(*network)
                              .featureInput(fusedLabels)
                              .newDataType(logitsDataType)
                              .build()
                              .getFeatureOutput()
                              .value();
        }
        CategoricalCrossEntropy::Builder fusedBuilder;
        fusedBuilder.network(*network)
            .predictions(fusedLogits)
            .labels(fusedLabels)
            .logitsNativeLossAddedToNetwork()
            .reportsRawLoss()
            .lossWeight(lossWeight.value_or(1.0f));
        CategoricalCrossEntropy fusedCrossEntropy;
        fusedBuilder.populateAndAdd(fusedCrossEntropy, LabelType::DENSE, std::nullopt);
        lossShaperInput = fusedCrossEntropy.getLoss();
        softmaxOutput = fusedCrossEntropy.getPredictions();

        finalizeLossReporting();
        return;
    }

    // RAW and PER_OUTPUT: a loss a class, for inspection. A CustomLoss on the logits, -labels x logSoftmax(logits),
    // gradient (softmax(logits) - labels) x scale, as the ragged dense-label loss; its raw loss [..., classes] is the
    // training root and the LossShaper averages it for PER_OUTPUT. The predictions are a Softmax of the logits beside
    // it (a Stub takes them where nothing else does): the loss itself writes no probabilities.
    THOR_THROW_IF_FALSE(!logitsNativeLossAddedToNetwork);
    const DataType logitsDataType = predictionsTensor.getDataType();
    if (!ThorImplementation::LossDType::isFloatingDType(logitsDataType))
        throw invalid_argument(string("CategoricalCrossEntropy with a loss a class (RAW or PER_OUTPUT) takes ") +
                               ThorImplementation::LossDType::floatingDTypeNames() + " logits, got " +
                               ThorImplementation::TensorDescriptor::getElementTypeName(logitsDataType) + ".");
    Tensor expressionLabels = labelsTensor;
    const DataType labelsDataType = expressionLabels.getDataType();
    if (!ThorImplementation::LossDType::isFloatingDType(labelsDataType)) {
        expressionLabels =
            TypeConverter::Builder().network(*network).featureInput(expressionLabels).newDataType(DataType::FP32).build().getFeatureOutput().value();
    }
    CustomLoss rawCrossEntropy = CustomLoss::Builder()
                                     .network(*network)
                                     .lossExpression(makeRaggedCategoricalCrossEntropyLossExpression())
                                     .predictions(predictionsTensor)
                                     .labels(expressionLabels)
                                     .predictionsName(kPredictionsName)
                                     .labelsName(kLabelsName)
                                     .lossName(kLossName)
                                     .reportsRawLoss()
                                     .lossWeight(lossWeight.value_or(1.0f))
                                     .build();
    lossShaperInput = rawCrossEntropy.getLoss();

    softmaxOutput = Softmax::Builder().build()->addToNetwork(predictionsTensor, network);
    Stub::Builder().network(*network).inputTensor(softmaxOutput).build();

    finalizeLossReporting();
}

json CategoricalCrossEntropy::architectureJson() const {
    if (isRagged()) {
        json j = Loss::architectureJson();
        j["layer_type"] = labelType == LabelType::SPARSE ? "sparse_categorical_cross_entropy" : "categorical_cross_entropy";
        j["loss_shape"] = lossShape;
        // Ragged: the predictions, the labels, the mask, the raw loss (loss_shaper_input_tensor) and the probabilities
        // lie on the predictions' row partition.
        if (raggedMaskTensor.has_value()) j["mask_tensor"] = raggedMaskTensor->getValues().architectureJson();
        if (raggedProbabilitiesTensor.has_value())
            j["probabilities_tensor"] = raggedProbabilitiesTensor->getValues().architectureJson();
        SegmentedPrimitiveDetail::writeUseRaggedAndRowPartition(j, raggedPredictionsTensor);
        j["num_classes"] = numClasses;
        j["logits_native"] = logitsNativeLossAddedToNetwork;
        if (ignoreIndex.has_value()) j["ignore_index"] = ignoreIndex.value();
        j["label_smoothing"] = labelSmoothing;
        return j;
    }

    json j;
    j["factory"] = Layer::Factory::Loss.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = labelType == LabelType::SPARSE ? "sparse_categorical_cross_entropy" : "categorical_cross_entropy";
    string layerName = string("layer") + to_string(getId());
    j["layer_name"] = layerName;
    j["loss_shape"] = LossShape::RAW;
    j["labels_tensor"] = labelsTensor.architectureJson();
    j["predictions_tensor"] = predictionsTensor.architectureJson();
    j["num_classes"] = numClasses;
    j["logits_native"] = logitsNativeLossAddedToNetwork;
    if (ignoreIndex.has_value())
        j["ignore_index"] = ignoreIndex.value();
    if (maskTensor.has_value())
        j["mask_tensor"] = maskTensor.value().architectureJson();
    if (probabilitiesTensor.has_value())
        j["probabilities_tensor"] = probabilitiesTensor.value().architectureJson();
    j["label_smoothing"] = labelSmoothing;
    j["softmax_output_tensor"] = softmaxOutput.architectureJson();
    j["loss_shaper_input_tensor"] = lossShaperInput.architectureJson();
    j["loss_tensor"] = lossTensor.architectureJson();
    j["use_ragged"] = false;

    ThorImplementation::addLossWeightToJson(j, lossWeight);
    return j;
}

void CategoricalCrossEntropy::deserializeInto(const json &j,
                                             Network *network,
                                             CategoricalCrossEntropy &categoricalCrossEntropy,
                                             LabelType labelType,
                                             const string &expectedLayerType) {
    if (j.at("version").get<std::string>() != "1.0.0")
        throw runtime_error("Unsupported version in CategoricalCrossEntropy::deserialize: " + j["version"].get<std::string>());
    if (j.at("layer_type").get<std::string>() != expectedLayerType)
        throw runtime_error("Layer type mismatch in CategoricalCrossEntropy::deserialize: " + j.at("layer_type").get<std::string>());

    if (const std::optional<Tensor> partition =
            SegmentedPrimitiveDetail::readUseRaggedAndRowPartition(j, network, "CategoricalCrossEntropy")) {
        RaggedTensor predictions = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(
            j.at("predictions_tensor"), *partition, network, "CategoricalCrossEntropy");
        RaggedTensor labels = SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(
            j.at("labels_tensor"), *partition, network, "CategoricalCrossEntropy");
        const LossShape serializedShape = j.at("loss_shape").get<LossShape>();
        if (serializedShape == LossShape::PER_OUTPUT)
            throw runtime_error("Serialized ragged CategoricalCrossEntropy cannot use LossShape::PER_OUTPUT.");

        // The logits-native loss on the logits (sparse or dense labels): its raw loss [M] and, when it was consumed, its
        // probabilities on the predictions' partition, restored by their original ids (their consumers find them so).
        auto restoreRaggedLogitsNative = [&](LabelType nativeLabelType, const char* layerName) {
            if (serializedShape != LossShape::RAW)
                throw runtime_error(string("Serialized ragged logits-native ") + layerName + " must use LossShape::RAW.");
            // The raw loss is the layer's own [M] output on the predictions' partition.
            Tensor rawValues = SegmentedPrimitiveDetail::readOwnedTensor(j.at("loss_shaper_input_tensor"), layerName);
            if (rawValues.getDimensions() != vector<uint64_t>{predictions.getMaxValuesPerRow()} ||
                rawValues.getDataType() != DataType::FP32) {
                throw runtime_error(string("Serialized ragged ") + layerName + " raw loss must be FP32 of logical scalar shape [M].");
            }

            categoricalCrossEntropy.labelType = nativeLabelType;
            categoricalCrossEntropy.numClasses = j.at("num_classes").get<uint32_t>();
            categoricalCrossEntropy.logitsNativeLossAddedToNetwork = true;
            categoricalCrossEntropy.lossShape = LossShape::RAW;
            categoricalCrossEntropy.lossWeight = ThorImplementation::lossWeightFromJson(j);
            if (j.contains("ignore_index"))
                categoricalCrossEntropy.ignoreIndex = j.at("ignore_index").get<uint32_t>();
            categoricalCrossEntropy.labelSmoothing = labelSmoothingFromJson(j);
            if (categoricalCrossEntropy.labelSmoothing != 0.0f && nativeLabelType != LabelType::SPARSE)
                throw runtime_error("Serialized CategoricalCrossEntropy has label smoothing: a sparse-label option.");
            categoricalCrossEntropy.predictionsTensor = predictions.getValues();
            categoricalCrossEntropy.labelsTensor = labels.getValues();
            categoricalCrossEntropy.softmaxOutput = predictions.getValues();
            categoricalCrossEntropy.raggedPredictionsTensor = predictions;
            categoricalCrossEntropy.raggedLabelsTensor = labels;
            if (j.contains("mask_tensor")) {
                if (nativeLabelType != LabelType::SPARSE)
                    throw runtime_error("Serialized ragged CategoricalCrossEntropy (dense labels) has no mask.");
                RaggedTensor mask =
                    SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(j.at("mask_tensor"), *partition, network, layerName);
                if (!CategoricalCrossEntropy::Builder::sparseRaggedValueIsScalar(mask.getTrailingDimensions()) ||
                    !predictions.sharesPartitionWith(mask) || predictions.getMaxValuesPerRow() != mask.getMaxValuesPerRow() ||
                    predictions.getOffsetsDataType() != mask.getOffsetsDataType())
                    throw runtime_error(string("Serialized ragged ") + layerName +
                                        " mask must be scalar per token on the prediction partition.");
                const DataType maskDType = mask.getValuesDataType();
                if (maskDType != DataType::BOOLEAN && maskDType != DataType::UINT8 && maskDType != DataType::FP16 &&
                    maskDType != DataType::FP32)
                    throw runtime_error(string("Serialized ragged ") + layerName + " mask dtype is unsupported.");
                categoricalCrossEntropy.raggedMaskTensor = mask;
                categoricalCrossEntropy.maskTensor = mask.getValues();
            }
            categoricalCrossEntropy.lossShaperInput = rawValues;
            categoricalCrossEntropy.lossTensor = rawValues;
            categoricalCrossEntropy.raggedRawLossTensor = predictions.withValues(rawValues);
            if (j.contains("probabilities_tensor")) {
                // The probabilities are the layer's own output on the predictions' partition.
                Tensor probabilities = SegmentedPrimitiveDetail::readOwnedTensor(j.at("probabilities_tensor"), layerName);
                if (probabilities.getDimensions() != predictions.getValues().getDimensions() ||
                    probabilities.getDataType() != predictions.getValuesDataType() ||
                    probabilities.getOriginalId() == predictions.getValues().getOriginalId() ||
                    probabilities.getOriginalId() == labels.getValues().getOriginalId())
                    throw runtime_error(string("Serialized ragged ") + layerName +
                                        " probabilities must have the predictions' geometry and type.");
                categoricalCrossEntropy.probabilitiesTensor = probabilities;
                categoricalCrossEntropy.raggedProbabilitiesTensor = predictions.withValues(probabilities);
                categoricalCrossEntropy.softmaxOutput = probabilities;
            }
            categoricalCrossEntropy.network = network;
            categoricalCrossEntropy.initialized = true;
            categoricalCrossEntropy.addToNetwork(network);
        };

        if (labelType == LabelType::SPARSE) {
            const vector<uint64_t> predictionTrailing = predictions.getTrailingDimensions();
            if (predictionTrailing.size() != 1 || predictionTrailing.back() <= 1)
                throw runtime_error(
                    "Serialized ragged SparseCategoricalCrossEntropy predictions must have trailing shape [C] with C > 1.");
            if (!CategoricalCrossEntropy::Builder::sparseRaggedValueIsScalar(labels.getTrailingDimensions()))
                throw runtime_error(
                    "Serialized ragged SparseCategoricalCrossEntropy labels must have scalar trailing shape [] or [1].");
            if (!predictions.sharesPartitionWith(labels) ||
                predictions.getMaxValuesPerRow() != labels.getMaxValuesPerRow() ||
                predictions.getOffsetsDataType() != labels.getOffsetsDataType())
                throw runtime_error(
                    "Serialized ragged SparseCategoricalCrossEntropy predictions and labels must share one logical partition and semantic M.");
            const DataType labelsDType = labels.getValuesDataType();
            if (labelsDType != DataType::UINT8 && labelsDType != DataType::UINT16 && labelsDType != DataType::UINT32)
                throw runtime_error(
                    "Serialized ragged SparseCategoricalCrossEntropy labels must use UINT8, UINT16, or UINT32.");
            const uint32_t serializedNumClasses = j.at("num_classes").get<uint32_t>();
            if (serializedNumClasses <= 1 || predictionTrailing.back() != serializedNumClasses)
                throw runtime_error(
                    "Serialized ragged SparseCategoricalCrossEntropy num_classes must match the prediction class dimension.");

            if (j.at("logits_native").get<bool>()) {
                restoreRaggedLogitsNative(LabelType::SPARSE, "SparseCategoricalCrossEntropy");
                return;
            }

            SparseCategoricalCrossEntropy::Builder builder;
            builder.network(*network)
                .predictions(predictions)
                .labels(labels)
                .numClasses(serializedNumClasses)
                .lossWeight(ThorImplementation::lossWeightFromJson(j).value_or(1.0f));
            if (j.contains("ignore_index")) builder.ignoreIndex(j.at("ignore_index").get<uint32_t>());
            builder.labelSmoothing(labelSmoothingFromJson(j));
            if (j.contains("mask_tensor")) {
                builder.mask(SegmentedPrimitiveDetail::readGraphTensorOnRowPartition(
                    j.at("mask_tensor"), *partition, network, "SparseCategoricalCrossEntropy"));
            }
            switch (serializedShape) {
                case LossShape::NONE: builder.reportsNoLoss(); break;
                case LossShape::BATCH: builder.reportsBatchLoss(); break;
                case LossShape::PER_EXAMPLE: builder.reportsPerExampleLoss(); break;
                case LossShape::RAW: builder.reportsRawLoss(); break;
                case LossShape::PER_OUTPUT: THOR_UNREACHABLE();
            }
            (void)builder.build();
            return;
        }

        if (j.at("logits_native").get<bool>()) {
            // The fused loss on ragged logits with dense labels (one loss a token).
            const vector<uint64_t> predictionTrailing = predictions.getTrailingDimensions();
            if (predictionTrailing.size() != 1 || predictionTrailing.back() <= 1 || labels.getTrailingDimensions() != predictionTrailing)
                throw runtime_error(
                    "Serialized ragged CategoricalCrossEntropy predictions and labels must have the trailing shape [C] with C > 1.");
            if (!predictions.sharesPartitionWith(labels) || predictions.getMaxValuesPerRow() != labels.getMaxValuesPerRow() ||
                predictions.getOffsetsDataType() != labels.getOffsetsDataType())
                throw runtime_error("Serialized ragged CategoricalCrossEntropy predictions and labels must share one logical partition.");
            const DataType logitsDType = predictions.getValuesDataType();
            const DataType labelsDType = labels.getValuesDataType();
            if ((logitsDType != DataType::FP16 && logitsDType != DataType::BF16 && logitsDType != DataType::FP32) ||
                (labelsDType != logitsDType && labelsDType != DataType::FP32))
                throw runtime_error(
                    "Serialized ragged CategoricalCrossEntropy on logits takes FP16, BF16 or FP32 logits and labels in their type or FP32.");
            if (j.at("num_classes").get<uint32_t>() != predictionTrailing.back())
                throw runtime_error("Serialized ragged CategoricalCrossEntropy num_classes must match the prediction class dimension.");
            restoreRaggedLogitsNative(LabelType::DENSE, "CategoricalCrossEntropy");
            return;
        }

        CategoricalCrossEntropy::Builder builder;
        builder.network(*network)
            .predictions(predictions)
            .labels(labels)
            .lossWeight(ThorImplementation::lossWeightFromJson(j).value_or(1.0f));
        switch (serializedShape) {
            case LossShape::NONE: builder.reportsNoLoss(); break;
            case LossShape::BATCH: builder.reportsBatchLoss(); break;
            case LossShape::PER_EXAMPLE: builder.reportsPerExampleLoss(); break;
            case LossShape::RAW: builder.reportsRawLoss(); break;
            case LossShape::PER_OUTPUT: THOR_UNREACHABLE();
        }
        (void)builder.build();
        return;
    }

    categoricalCrossEntropy.labelType = labelType;
    categoricalCrossEntropy.lossShape = j.at("loss_shape").get<Loss::LossShape>();
    categoricalCrossEntropy.numClasses = j.at("num_classes").get<uint32_t>();
    categoricalCrossEntropy.logitsNativeLossAddedToNetwork = j.at("logits_native").get<bool>();
    if (labelType == LabelType::SPARSE && !categoricalCrossEntropy.logitsNativeLossAddedToNetwork)
        throw runtime_error("Serialized SparseCategoricalCrossEntropy must be logits-native: sparse labels have no loss on probabilities.");
    if (j.contains("ignore_index"))
        categoricalCrossEntropy.ignoreIndex = j.at("ignore_index").get<uint32_t>();
    categoricalCrossEntropy.labelSmoothing = labelSmoothingFromJson(j);
    if (categoricalCrossEntropy.labelSmoothing != 0.0f && labelType != LabelType::SPARSE)
        throw runtime_error("Serialized CategoricalCrossEntropy has label smoothing: a sparse-label option.");

    categoricalCrossEntropy.lossWeight = ThorImplementation::lossWeightFromJson(j);

    uint64_t originalTensorId;
    if (categoricalCrossEntropy.logitsNativeLossAddedToNetwork) {
        originalTensorId = j["predictions_tensor"].at("id").get<uint64_t>();
        categoricalCrossEntropy.predictionsTensor = network->getApiTensorByOriginalId(originalTensorId);
        categoricalCrossEntropy.softmaxOutput = categoricalCrossEntropy.predictionsTensor;
        if (j.contains("probabilities_tensor")) {
            // The loss's second output (the predictions), consumers of which find it by its original id.
            categoricalCrossEntropy.probabilitiesTensor = Tensor::deserialize(j.at("probabilities_tensor"));
            categoricalCrossEntropy.softmaxOutput = categoricalCrossEntropy.probabilitiesTensor.value();
        }
    } else {
        // The loss on probabilities after a Softmax (1705 deleted it): dense labels serialize a logits-native loss, or a
        // CustomLoss for a loss a class.
        throw runtime_error("Serialized CategoricalCrossEntropy on probabilities (logits_native false) is no longer supported: "
                            "rebuild the network and save it again.");
    }

    originalTensorId = j["labels_tensor"].at("id").get<uint64_t>();
    categoricalCrossEntropy.labelsTensor = network->getApiTensorByOriginalId(originalTensorId);

    if (j.contains("mask_tensor")) {
        originalTensorId = j["mask_tensor"].at("id").get<uint64_t>();
        categoricalCrossEntropy.maskTensor = network->getApiTensorByOriginalId(originalTensorId);
    }

    categoricalCrossEntropy.lossTensor = Tensor::deserialize(j["loss_shaper_input_tensor"]);
    categoricalCrossEntropy.lossShaperInput = categoricalCrossEntropy.lossTensor;

    categoricalCrossEntropy.initialized = true;
    categoricalCrossEntropy.addToNetwork(network);
}

void CategoricalCrossEntropy::deserialize(const json &j, Network *network) {
    CategoricalCrossEntropy categoricalCrossEntropy;
    deserializeInto(j, network, categoricalCrossEntropy, LabelType::DENSE, "categorical_cross_entropy");
}

void SparseCategoricalCrossEntropy::deserialize(const json &j, Network *network) {
    SparseCategoricalCrossEntropy sparseCategoricalCrossEntropy;
    deserializeInto(j, network, sparseCategoricalCrossEntropy, LabelType::SPARSE, "sparse_categorical_cross_entropy");
}

}  // namespace Thor

namespace {
static bool registered = []() {
    Thor::Loss::register_layer("categorical_cross_entropy", &Thor::CategoricalCrossEntropy::deserialize);
    Thor::Loss::register_layer("sparse_categorical_cross_entropy", &Thor::SparseCategoricalCrossEntropy::deserialize);
    return true;
}();
}  // namespace

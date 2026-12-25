#pragma once

#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Layers/Activations/Softmax.h"
#include "DeepLearning/Api/Layers/Loss/Loss.h"
#include "DeepLearning/Api/Layers/Loss/LossShaper.h"
#include "DeepLearning/Api/Layers/Loss/RaggedCustomLoss.h"
#include "DeepLearning/Api/Layers/Loss/RaggedLossShaper.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitivePlacement.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"

#include "DeepLearning/Implementation/Layers/Activation/Softmax.h"
#include "DeepLearning/Implementation/Layers/Loss/CategoricalCrossEntropyWithLogits.h"
#include "DeepLearning/Implementation/Layers/Loss/SparseCategoricalCrossEntropyWithLogits.h"
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace Thor {

class SparseCategoricalCrossEntropy;

class CategoricalCrossEntropy : public Loss {
   public:
    class Builder;
    CategoricalCrossEntropy() {}

    ~CategoricalCrossEntropy() override {}

    std::shared_ptr<Layer> clone() const override { return std::make_shared<CategoricalCrossEntropy>(*this); }

    std::string getLayerType() const override { return "CategoricalCrossEntropy"; }

    Tensor getPredictions() const override { return softmaxOutput.isInitialized() ? softmaxOutput : predictionsTensor; }

    std::vector<Tensor> getLossInputTensors() const override {
        std::vector<Tensor> inputs{predictionsTensor, labelsTensor};
        if (maskTensor.has_value())
            inputs.push_back(maskTensor.value());
        if (raggedTakesActiveCount())
            inputs.push_back(raggedPredictionsTensor->getRowPartitionToken());
        return inputs;
    }

    int getConnectionType(Tensor connectingTensor) const override {
        if (maskTensor.has_value() && connectingTensor == maskTensor.value())
            return ThorImplementation::SparseCategoricalCrossEntropyWithLogits::MASK_CONNECTION_TYPE;
        if (raggedTakesActiveCount() && connectingTensor == raggedPredictionsTensor->getRowPartitionToken())
            return labelType == LabelType::SPARSE ? ThorImplementation::SparseCategoricalCrossEntropyWithLogits::ACTIVE_COUNT_CONNECTION_TYPE
                                                  : ThorImplementation::CategoricalCrossEntropyWithLogits::ACTIVE_COUNT_CONNECTION_TYPE;
        return Loss::getConnectionType(connectingTensor);
    }

    [[nodiscard]] ThorImplementation::RaggedPartitionRequirement
    getRaggedPartitionRequirementForInput(const Tensor& inputTensor) const override {
        if (raggedTakesActiveCount() && inputTensor == raggedPredictionsTensor->getRowPartitionToken())
            return labelType == LabelType::SPARSE ? ThorImplementation::kRaggedSparseCategoricalCrossEntropyWithLogitsPartitionRequirement
                                                  : ThorImplementation::kRaggedCategoricalCrossEntropyWithLogitsPartitionRequirement;
        return Layer::getRaggedPartitionRequirementForInput(inputTensor);
    }

    [[nodiscard]] std::optional<std::string> getInputPortName(const Tensor& inputTensor) const override {
        if (maskTensor.has_value() && inputTensor == maskTensor.value()) return "mask";
        if (raggedTakesActiveCount() && inputTensor == raggedPredictionsTensor->getRowPartitionToken())
            return "active_count";
        return Loss::getInputPortName(inputTensor);
    }

    [[nodiscard]] bool outputTensorDimensionsIncludeBatch(const Tensor& outputTensor) const override {
        if (isRagged() && logitsNativeLossAddedToNetwork) {
            // Packed values on the predictions' partition (the raw loss, and the probabilities when consumed).
            THOR_THROW_IF_FALSE(raggedRawLossTensor.has_value());
            THOR_THROW_IF_FALSE(outputTensor == raggedRawLossTensor->getValues() ||
                                (probabilitiesTensor.has_value() && outputTensor == probabilitiesTensor.value()));
            return true;
        }
        return Layer::outputTensorDimensionsIncludeBatch(outputTensor);
    }

    [[nodiscard]] uint64_t getOutputTensorBytes(uint32_t batchSize) const override {
        // Both the public composite loss and its internal logits-native layer
        // expose the same RAW tensor. The public layer has no featureOutput;
        // delegating to Layer would incorrectly report zero bytes.
        if (isRagged() && (labelType == LabelType::SPARSE || logitsNativeLossAddedToNetwork) && lossShape == LossShape::RAW) {
            THOR_THROW_IF_FALSE(raggedRawLossTensor.has_value());
            return raggedRawLossTensor->getDescriptorForPlacement(batchSize)
                .getValuesDescriptor().getArraySizeInBytes();
        }
        return Layer::getOutputTensorBytes(batchSize);
    }

    nlohmann::json architectureJson() const override;
    static void deserialize(const nlohmann::json &j, Network *network);

    [[nodiscard]] bool isRagged() const { return raggedPredictionsTensor.has_value(); }
    // The ragged predictions input (the logits). Their softmax, the loss's probabilities output, is
    // getRaggedProbabilities().
    [[nodiscard]] RaggedTensor getRaggedPredictions() const {
        if (!raggedPredictionsTensor.has_value()) throw std::runtime_error("CategoricalCrossEntropy predictions are dense.");
        return raggedPredictionsTensor.value();
    }
    [[nodiscard]] bool hasRaggedProbabilities() const { return raggedProbabilitiesTensor.has_value(); }
    // softmax(logits) on the logits' partition: written by the fused loss's launch for the active tokens when something
    // consumes it (sparse labels; dense labels reporting BATCH / PER_EXAMPLE / NONE), or a Softmax of the logits beside
    // the loss a class (dense labels reporting RAW).
    [[nodiscard]] RaggedTensor getRaggedProbabilities() const {
        if (!raggedProbabilitiesTensor.has_value())
            throw std::runtime_error("CategoricalCrossEntropy has no ragged probabilities output (dense inputs).");
        return raggedProbabilitiesTensor.value();
    }
    [[nodiscard]] RaggedTensor getRaggedLabels() const {
        if (!raggedLabelsTensor.has_value()) throw std::runtime_error("CategoricalCrossEntropy labels are dense.");
        return raggedLabelsTensor.value();
    }
    [[nodiscard]] std::optional<RaggedTensor> getRaggedMask() const { return raggedMaskTensor; }
    [[nodiscard]] RaggedTensor getRaggedRawLoss() const {
        if (!raggedRawLossTensor.has_value()) throw std::runtime_error("CategoricalCrossEntropy raw loss is dense.");
        return raggedRawLossTensor.value();
    }
    [[nodiscard]] RaggedTensor getRaggedLoss() const {
        if (!isRagged() || lossShape != LossShape::RAW || !raggedRawLossTensor.has_value())
            throw std::runtime_error("CategoricalCrossEntropy does not expose a ragged reported loss for this LossShape.");
        return raggedRawLossTensor.value();
    }
    [[nodiscard]] LossShape getLossShape() const { return lossShape; }
    // Sparse labels: the label smoothing epsilon (0: none).
    [[nodiscard]] float getLabelSmoothing() const { return labelSmoothing; }

    // Dense labels run the fused loss on the logits (one loss a row; the probabilities written by the same launch when
    // the predictions are consumed) for the batch, per-example and no-report shapes, with logits of any floating type
    // (fusedKernelLogitsDataType). RAW and PER_OUTPUT report a loss a class (for inspection): a CustomLoss on the logits,
    // -labels x logSoftmax, with the predictions from a Softmax of the logits beside it (FP8 logits widened to FP16 for
    // it: Softmax takes no FP8).
    [[nodiscard]] static bool denseLabelsRunFused(LossShape shape, DataType logitsDataType) {
        return shape != LossShape::RAW && shape != LossShape::PER_OUTPUT && ThorImplementation::LossDType::isFloatingDType(logitsDataType);
    }

    // The logits the fused cross-entropy kernels read: FP8 (E4M3, E5M2), FP16, BF16 or FP32 as they are (FP8 logits get
    // their gradient in FP8, rounded once, and their probabilities in FP16). Label smoothing has no FP8 kernels (for the
    // code size): smoothed FP8 logits reach the kernel widened to FP16, which holds every FP8 value exactly (the gradient
    // comes back through the same conversion, rounded to FP8 once).
    [[nodiscard]] static DataType fusedKernelLogitsDataType(DataType logitsDataType, bool labelSmoothing = false) {
        return labelSmoothing && ThorImplementation::LossDType::isFp8DType(logitsDataType) ? DataType::FP16 : logitsDataType;
    }

   protected:
    static void deserializeInto(const nlohmann::json &j,
                                Network *network,
                                CategoricalCrossEntropy &categoricalCrossEntropy,
                                LabelType labelType,
                                const std::string &expectedLayerType);

    // The ragged loss that stamps a fused layer on the logits takes the partition's active count.
    [[nodiscard]] bool raggedTakesActiveCount() const {
        return isRagged() && (labelType == LabelType::SPARSE || logitsNativeLossAddedToNetwork);
    }

    virtual bool isMultiLayer() const {
        if (isRagged()) {
            if (lossShape == LossShape::RAW && logitsNativeLossAddedToNetwork)
                return false;
            return true;
        }
        if (labelType == LabelType::SPARSE) {
            if (lossShape != LossShape::RAW || !logitsNativeLossAddedToNetwork)
                return true;
            return false;
        }
        if (lossShape != LossShape::RAW || !logitsNativeLossAddedToNetwork)
            return true;
        return false;
    }

    virtual void buildSupportLayersAndAddToNetwork();

    std::shared_ptr<ThorImplementation::Layer> stamp(ThorImplementation::TensorPlacement placement,
                                                     std::shared_ptr<ThorImplementation::Layer> drivingLayer,
                                                     std::shared_ptr<Thor::Layer> drivingApiLayer,
                                                     Thor::Tensor connectingApiTensor,
                                                     const bool inferenceOnly) const override {
        (void)placement;
        (void)drivingApiLayer;
        (void)inferenceOnly;
        THOR_THROW_IF_FALSE(initialized);
        THOR_THROW_IF_FALSE(connectingApiTensor == predictionsTensor || connectingApiTensor == labelsTensor ||
                            (maskTensor.has_value() && connectingApiTensor == maskTensor.value()) ||
                            (raggedTakesActiveCount() && connectingApiTensor == raggedPredictionsTensor->getRowPartitionToken()));

        // The physical ragged loss needs B for its managed active-count carrier. Recover B from the actual driving
        // placement, never from the model.
        auto raggedBatchSizeOfPlacement = [&](const char* layerName) -> std::optional<uint32_t> {
            if (!isRagged()) return std::nullopt;
            const bool structural = connectingApiTensor == raggedPredictionsTensor->getRowPartitionToken();
            const RaggedTensor& drivingInput =
                connectingApiTensor == labelsTensor ? raggedLabelsTensor.value() :
                (maskTensor.has_value() && connectingApiTensor == maskTensor.value())
                    ? raggedMaskTensor.value() : raggedPredictionsTensor.value();
            const auto physical =
                SegmentedPrimitivePlacementDetail::physicalRaggedDescriptorForStamp(drivingInput, drivingLayer, layerName, structural);
            const uint64_t b = physical.getBatchSize();
            if (b == 0 || b > std::numeric_limits<uint32_t>::max() ||
                physical.getMaxTotalValues() != raggedPredictionsTensor->getDescriptorForPlacement(b).getMaxTotalValues()) {
                throw std::runtime_error(std::string(layerName) + " runtime partition geometry mismatch.");
            }
            return static_cast<uint32_t>(b);
        };

        // Softmax and LossShaper are connected during multi-layer flattening.
        if (labelType == LabelType::SPARSE && logitsNativeLossAddedToNetwork) {
            return std::make_shared<ThorImplementation::SparseCategoricalCrossEntropyWithLogits>(
                lossWeight, ignoreIndex, raggedBatchSizeOfPlacement("SparseCategoricalCrossEntropy"), labelSmoothing);
        }

        // Sparse labels have only the logits-native loss above (the class-index kernel on probabilities is gone).
        if (labelType == LabelType::SPARSE)
            throw std::runtime_error("SparseCategoricalCrossEntropy stamps only its logits-native loss.");
        // Dense labels on the logits: the fused loss (labels in the logits' type or FP32, converted before it). The
        // other dense shapes are a CustomLoss in the network, never this layer.
        THOR_THROW_IF_FALSE(logitsNativeLossAddedToNetwork);
        return std::make_shared<ThorImplementation::CategoricalCrossEntropyWithLogits>(lossWeight,
                                                                                       raggedBatchSizeOfPlacement("CategoricalCrossEntropy"));
    }

    std::optional<RaggedTensor> raggedPredictionsTensor;
    std::optional<RaggedTensor> raggedLabelsTensor;
    std::optional<RaggedTensor> raggedMaskTensor;
    std::optional<RaggedTensor> raggedRawLossTensor;
    std::optional<RaggedTensor> raggedProbabilitiesTensor;

    LabelType labelType = LabelType::DENSE;
    uint32_t numClasses = 0;
    bool logitsNativeLossAddedToNetwork = false;
    Tensor softmaxOutput;
    std::optional<uint32_t> ignoreIndex;
    std::optional<Tensor> maskTensor;
    float labelSmoothing = 0.0f;

    uint64_t getFirstInstanceMemRequirementInBytes(
        uint32_t batchSize, ThorImplementation::TensorPlacement tensorPlacement) const override {
        if (isRagged() && logitsNativeLossAddedToNetwork) {
            (void)tensorPlacement;
            THOR_THROW_IF_FALSE(raggedRawLossTensor.has_value());
            // Inputs and the managed active-count carrier are owned by their
            // upstream producers. The fused CE layer (sparse or dense labels) owns raw-loss storage and,
            // for training, a dense logits-gradient buffer with prediction geometry.
            return raggedRawLossTensor->getDescriptorForPlacement(batchSize)
                       .getValuesDescriptor().getArraySizeInBytes() +
                   raggedPredictionsTensor->getDescriptorForPlacement(batchSize)
                       .getValuesDescriptor().getArraySizeInBytes();
        }
        return Loss::getFirstInstanceMemRequirementInBytes(batchSize, tensorPlacement);
    }
};

class CategoricalCrossEntropy::Builder {
   public:
    CategoricalCrossEntropy build() {
        CategoricalCrossEntropy categoricalCrossEntropy;
        populateAndAdd(categoricalCrossEntropy, LabelType::DENSE, std::nullopt);
        return categoricalCrossEntropy;
    }

    virtual CategoricalCrossEntropy::Builder &network(Network &_network) {
        THOR_THROW_IF_FALSE(!this->_network.has_value());
        this->_network = &_network;
        return *this;
    }

    virtual CategoricalCrossEntropy::Builder &predictions(Tensor _predictions) {
        THOR_THROW_IF_FALSE(!this->_predictions.has_value());
        THOR_THROW_IF_FALSE(!_predictions.getDimensions().empty());
        this->_predictions = _predictions;
        return *this;
    }

    virtual CategoricalCrossEntropy::Builder &predictions(RaggedTensor predictions) {
        THOR_THROW_IF_FALSE(!this->_raggedPredictions.has_value());
        THOR_THROW_IF_FALSE(predictions.isInitialized());
        this->_raggedPredictions = std::move(predictions);
        return *this;
    }

    virtual CategoricalCrossEntropy::Builder &labels(Tensor _labels) {
        THOR_THROW_IF_FALSE(!this->_labels.has_value());
        THOR_THROW_IF_FALSE(!_labels.getDimensions().empty());
        this->_labels = _labels;
        return *this;
    }

    virtual CategoricalCrossEntropy::Builder &labels(RaggedTensor labels) {
        THOR_THROW_IF_FALSE(!this->_raggedLabels.has_value());
        THOR_THROW_IF_FALSE(labels.isInitialized());
        this->_raggedLabels = std::move(labels);
        return *this;
    }

    /**
     * Reports loss to the user as a single scalar that represents the total loss of the batch.
     * Note that is only for reporting, this setting does not affect the form of loss used in the math to train the network.
     * Batch [b][c] -> [1]
     * Per-output [b][c] -> [c]
     * Per-example [b][c] -> [b]
     * Raw [b][c] -> [b][c]
     */
    virtual CategoricalCrossEntropy::Builder &reportsBatchLoss() {
        THOR_THROW_IF_FALSE(!_lossShape.has_value());
        _lossShape = LossShape::BATCH;
        return *this;
    }

    /**
     * Reports loss to the user as one value per output position, averaged across the batch.
     * Note that is only for reporting, this setting does not affect the form of loss used in the math to train the network.
     * Batch [b][c] -> [1]
     * Per-output [b][c] -> [c]
     * Per-example [b][c] -> [b]
     * Raw [b][c] -> [b][c]
     */
    virtual CategoricalCrossEntropy::Builder &reportsPerOutputLoss() {
        THOR_THROW_IF_FALSE(!_lossShape.has_value());
        _lossShape = LossShape::PER_OUTPUT;
        return *this;
    }

    /**
     * Reports loss to the user as a scalar per example in the batch.
     * Note that is only for reporting, this setting does not affect the form of loss used in the math to train the network.
     * Batch [b][c] -> [1]
     * Per-output [b][c] -> [c]
     * Per-example [b][c] -> [b]
     * Raw [b][c] -> [b][c]
     */
    virtual CategoricalCrossEntropy::Builder &reportsPerExampleLoss() {
        THOR_THROW_IF_FALSE(!_lossShape.has_value());
        _lossShape = LossShape::PER_EXAMPLE;
        return *this;
    }

    /**
     * Does not expose a reported loss tensor. The raw loss remains available internally as the training objective.
     */
    virtual CategoricalCrossEntropy::Builder &reportsNoLoss() {
        THOR_THROW_IF_FALSE(!_lossShape.has_value());
        _lossShape = LossShape::NONE;
        return *this;
    }

    /**
     * Reports loss to the user in its raw form: one scalar per class per example in the batch.
     * Batch [b][c] -> [1]
     * Per-output [b][c] -> [c]
     * Per-example [b][c] -> [b]
     * Raw [b][c] -> [b][c]
     */
    virtual CategoricalCrossEntropy::Builder &reportsRawLoss() {
        THOR_THROW_IF_FALSE(!_lossShape.has_value());
        _lossShape = LossShape::RAW;
        return *this;
    }

    virtual CategoricalCrossEntropy::Builder & lossWeight(float lossWeight) {
        THOR_THROW_IF_FALSE(!this->_lossWeight.has_value());
        ThorImplementation::validateLossWeight(lossWeight);
        this->_lossWeight = ThorImplementation::normalizeLossWeight(lossWeight);
        return *this;
    }

   protected:

    static bool sparseLabelDimensionsMatchPredictionPrefix(const std::vector<uint64_t>& predictionDimensions,
                                                           const std::vector<uint64_t>& labelDimensions) {
        THOR_THROW_IF_FALSE(!predictionDimensions.empty());
        const size_t prefixRank = predictionDimensions.size() - 1;
        if (prefixRank == 0) {
            return labelDimensions.size() == 1 && labelDimensions[0] == 1;
        }
        if (labelDimensions.size() == prefixRank) {
            for (size_t i = 0; i < prefixRank; ++i) {
                if (labelDimensions[i] != predictionDimensions[i])
                    return false;
            }
            return true;
        }
        if (labelDimensions.size() == prefixRank + 1 && labelDimensions.back() == 1) {
            for (size_t i = 0; i < prefixRank; ++i) {
                if (labelDimensions[i] != predictionDimensions[i])
                    return false;
            }
            return true;
        }
        return false;
    }

    static bool sparseRaggedValueIsScalar(const std::vector<uint64_t>& trailingDimensions) {
        return trailingDimensions.empty() ||
               (trailingDimensions.size() == 1 && trailingDimensions.front() == 1);
    }

    void populateAndAdd(CategoricalCrossEntropy &categoricalCrossEntropy,
                        LabelType labelType,
                        std::optional<uint32_t> sparseNumClasses) {
        THOR_THROW_IF_FALSE(_network.has_value());
        const bool hasDensePredictions = _predictions.has_value();
        const bool hasDenseLabels = _labels.has_value();
        const bool hasRaggedPredictions = _raggedPredictions.has_value();
        const bool hasRaggedLabels = _raggedLabels.has_value();
        THOR_THROW_IF_FALSE(hasDensePredictions == hasDenseLabels);
        THOR_THROW_IF_FALSE(hasRaggedPredictions == hasRaggedLabels);
        THOR_THROW_IF_FALSE(hasDensePredictions != hasRaggedPredictions);
        THOR_THROW_IF_FALSE(labelType == LabelType::SPARSE || labelType == LabelType::DENSE);
        if (hasDensePredictions && _raggedMask.has_value())
            throw std::invalid_argument("SparseCategoricalCrossEntropy dense predictions require a dense mask tensor.");
        if (hasRaggedPredictions && _mask.has_value())
            throw std::invalid_argument("SparseCategoricalCrossEntropy ragged predictions require a ragged mask tensor.");
        std::vector<uint64_t> predictionDimensions;
        std::vector<uint64_t> labelDimensions;
        if (hasDensePredictions) {
            THOR_THROW_IF_FALSE(_predictions.value() != _labels.value());
            // API layer does not have a batch dimension. The final prediction
            // dimension is the class dimension; any preceding dimensions are
            // per-example positions (for example, LM tokens).
            predictionDimensions = _predictions.value().getDimensions();
            labelDimensions = _labels.value().getDimensions();
            THOR_THROW_IF_FALSE(!predictionDimensions.empty() && predictionDimensions.back() > 1);
        } else {
            const RaggedTensor& predictions = _raggedPredictions.value();
            const RaggedTensor& labels = _raggedLabels.value();
            THOR_THROW_IF_FALSE(predictions.isInitialized() && labels.isInitialized());
            THOR_THROW_IF_FALSE(predictions.getValues() != labels.getValues());
            predictionDimensions = predictions.getTrailingDimensions();
            labelDimensions = labels.getTrailingDimensions();
            if (predictionDimensions.size() != 1 || predictionDimensions.back() <= 1)
                throw std::invalid_argument(
                    labelType == LabelType::SPARSE
                        ? "SparseCategoricalCrossEntropy ragged predictions must have exactly one trailing class dimension greater than one."
                        : "CategoricalCrossEntropy ragged predictions must have exactly one trailing class dimension greater than one.");
            if (!predictions.sharesPartitionWith(labels))
                throw std::invalid_argument(labelType == LabelType::SPARSE
                                                ? "SparseCategoricalCrossEntropy ragged predictions and labels must use the exact same row partition."
                                                : "CategoricalCrossEntropy ragged predictions and labels must use the exact same row partition.");
            if (predictions.getMaxValuesPerRow() != labels.getMaxValuesPerRow() ||
                predictions.getOffsetsDataType() != labels.getOffsetsDataType())
                throw std::invalid_argument(labelType == LabelType::SPARSE
                                                ? "SparseCategoricalCrossEntropy ragged predictions and labels must share semantic M and offsets dtype."
                                                : "CategoricalCrossEntropy ragged predictions and labels must have identical logical partition geometry.");
            if (labelType == LabelType::DENSE && predictionDimensions != labelDimensions)
                throw std::invalid_argument("CategoricalCrossEntropy ragged predictions and labels must have identical value geometry.");
        }

        // The logits: any floating dtype (LossDType). The fused layers on the logits read every one of them but smoothed FP8
        // logits, which the public loss widens to FP16 (fusedKernelLogitsDataType).
        const DataType predictionsDataType = hasDensePredictions ? _predictions.value().getDataType() : _raggedPredictions->getValuesDataType();
        ThorImplementation::LossDType::validatePredictionsDType(
            labelType == LabelType::SPARSE ? "SparseCategoricalCrossEntropy" : "CategoricalCrossEntropy", predictionsDataType);
        if (_logitsNativeLossAddedToNetwork.value_or(false))
            THOR_THROW_IF_FALSE(fusedKernelLogitsDataType(predictionsDataType, _labelSmoothing.has_value()) == predictionsDataType);

        if (labelType == LabelType::DENSE) {
            THOR_THROW_IF_FALSE(predictionDimensions == labelDimensions);
            categoricalCrossEntropy.numClasses = predictionDimensions.back();
            if (_logitsNativeLossAddedToNetwork.value_or(false)) {
                // The fused layer takes labels in the logits' type or FP32 (the public loss converts others).
                const DataType logitsDataType = hasDensePredictions ? _predictions.value().getDataType() : _raggedPredictions->getValuesDataType();
                const DataType labelsDataType = hasDensePredictions ? _labels.value().getDataType() : _raggedLabels->getValuesDataType();
                THOR_THROW_IF_FALSE(labelsDataType == logitsDataType || labelsDataType == DataType::FP32);
            }
        } else {
            if (hasDensePredictions) {
                THOR_THROW_IF_FALSE(sparseLabelDimensionsMatchPredictionPrefix(predictionDimensions, labelDimensions));
            } else if (!sparseRaggedValueIsScalar(labelDimensions)) {
                throw std::invalid_argument(
                    "SparseCategoricalCrossEntropy ragged labels must be scalar per active token (trailing shape [] or [1]).");
            }
            DataType labelsDataType = hasDensePredictions ? _labels.value().getDataType() : _raggedLabels->getValuesDataType();
            THOR_THROW_IF_FALSE(labelsDataType == DataType::UINT8 || labelsDataType == DataType::UINT16 ||
                                labelsDataType == DataType::UINT32);
            THOR_THROW_IF_FALSE(sparseNumClasses.has_value());
            THOR_THROW_IF_FALSE(sparseNumClasses.value() > 1);
            THOR_THROW_IF_FALSE(predictionDimensions.back() == sparseNumClasses.value());
            if (hasDensePredictions && _mask.has_value()) {
                THOR_THROW_IF_FALSE(sparseLabelDimensionsMatchPredictionPrefix(predictionDimensions, _mask.value().getDimensions()));
                DataType maskDataType = _mask.value().getDataType();
                THOR_THROW_IF_FALSE(maskDataType == DataType::BOOLEAN || maskDataType == DataType::UINT8 ||
                                    maskDataType == DataType::FP16 || maskDataType == DataType::FP32);
            } else if (hasRaggedPredictions && _raggedMask.has_value()) {
                const RaggedTensor& predictions = _raggedPredictions.value();
                const RaggedTensor& mask = _raggedMask.value();
                if (!predictions.sharesPartitionWith(mask))
                    throw std::invalid_argument(
                        "SparseCategoricalCrossEntropy ragged predictions and mask must use the exact same row partition.");
                if (predictions.getMaxValuesPerRow() != mask.getMaxValuesPerRow() ||
                    predictions.getOffsetsDataType() != mask.getOffsetsDataType())
                    throw std::invalid_argument(
                        "SparseCategoricalCrossEntropy ragged predictions and mask must share semantic M and offsets dtype.");
                if (!sparseRaggedValueIsScalar(mask.getTrailingDimensions()))
                    throw std::invalid_argument(
                        "SparseCategoricalCrossEntropy ragged mask must be scalar per active token (trailing shape [] or [1]).");
                DataType maskDataType = mask.getValuesDataType();
                THOR_THROW_IF_FALSE(maskDataType == DataType::BOOLEAN || maskDataType == DataType::UINT8 ||
                                    maskDataType == DataType::FP16 || maskDataType == DataType::FP32);
            }
            categoricalCrossEntropy.numClasses = sparseNumClasses.value();
        }

        if (_labelSmoothing.has_value() && labelType != LabelType::SPARSE)
            throw std::invalid_argument("CategoricalCrossEntropy: label smoothing is a sparse-label option (smooth dense labels "
                                        "themselves).");
        categoricalCrossEntropy.labelSmoothing = _labelSmoothing.value_or(0.0f);
        categoricalCrossEntropy.logitsNativeLossAddedToNetwork = _logitsNativeLossAddedToNetwork.value_or(false);
        categoricalCrossEntropy.ignoreIndex = _ignoreIndex;
        categoricalCrossEntropy.maskTensor = _mask;
        if (hasDensePredictions) {
            categoricalCrossEntropy.predictionsTensor = _predictions.value();
            categoricalCrossEntropy.labelsTensor = _labels.value();
        } else {
            const RaggedTensor& predictions = _raggedPredictions.value();
            const RaggedTensor& labels = _raggedLabels.value();
            categoricalCrossEntropy.predictionsTensor = predictions.getValues();
            categoricalCrossEntropy.labelsTensor = labels.getValues();
            categoricalCrossEntropy.raggedPredictionsTensor = predictions;
            categoricalCrossEntropy.raggedLabelsTensor = labels;
            if (_raggedMask.has_value()) {
                categoricalCrossEntropy.raggedMaskTensor = _raggedMask.value();
                categoricalCrossEntropy.maskTensor = _raggedMask->getValues();
            }
            if (_lossShape.value_or(LossShape::BATCH) == LossShape::PER_OUTPUT)
                throw std::invalid_argument(labelType == LabelType::SPARSE
                                                ? "SparseCategoricalCrossEntropy LossShape::PER_OUTPUT is undefined for ragged sequences."
                                                : "CategoricalCrossEntropy LossShape::PER_OUTPUT is undefined for ragged sequences.");
        }
        if (categoricalCrossEntropy.logitsNativeLossAddedToNetwork)
            categoricalCrossEntropy.softmaxOutput = categoricalCrossEntropy.predictionsTensor;
        if (categoricalCrossEntropy.logitsNativeLossAddedToNetwork && hasDensePredictions) {
            // The loss on the logits also stores their softmax when something consumes it: the predictions (in the
            // logits' type, FP16 for FP8 logits).
            categoricalCrossEntropy.probabilitiesTensor = Tensor(
                ThorImplementation::LossDType::probabilitiesDTypeOf(categoricalCrossEntropy.predictionsTensor.getDataType()), predictionDimensions);
            categoricalCrossEntropy.softmaxOutput = categoricalCrossEntropy.probabilitiesTensor.value();
        } else if (categoricalCrossEntropy.logitsNativeLossAddedToNetwork) {
            // Ragged: the same, packed on the logits' partition (the active tokens).
            const RaggedTensor& predictions = _raggedPredictions.value();
            categoricalCrossEntropy.probabilitiesTensor = Tensor(
                ThorImplementation::LossDType::probabilitiesDTypeOf(predictions.getValuesDataType()), predictions.getValues().getDimensions());
            categoricalCrossEntropy.raggedProbabilitiesTensor = predictions.withValues(categoricalCrossEntropy.probabilitiesTensor.value());
            categoricalCrossEntropy.softmaxOutput = categoricalCrossEntropy.probabilitiesTensor.value();
        }

        categoricalCrossEntropy.lossWeight = ThorImplementation::normalizeLossWeight(_lossWeight);

        if (!_lossShape.has_value()) _lossShape = LossShape::BATCH;
        THOR_THROW_IF_FALSE(_lossShape.value() == LossShape::NONE || _lossShape.value() == LossShape::BATCH ||
                            _lossShape.value() == LossShape::PER_OUTPUT || _lossShape.value() == LossShape::PER_EXAMPLE ||
                            _lossShape.value() == LossShape::RAW);
        categoricalCrossEntropy.lossShape = _lossShape.value();
        categoricalCrossEntropy.labelType = labelType;
        categoricalCrossEntropy.initialized = true;
        categoricalCrossEntropy.network = _network.value();

        if (categoricalCrossEntropy.isMultiLayer()) {
            categoricalCrossEntropy.buildSupportLayersAndAddToNetwork();
        } else {
            THOR_THROW_IF_FALSE(categoricalCrossEntropy.lossShape == LossShape::RAW);
            std::vector<uint64_t> rawLossDimensions = categoricalCrossEntropy.isRagged()
                ? std::vector<uint64_t>{categoricalCrossEntropy.raggedPredictionsTensor->getMaxValuesPerRow()}
                : predictionDimensions;
            if (categoricalCrossEntropy.logitsNativeLossAddedToNetwork) {  // one loss a row (sparse or dense labels)
                if (categoricalCrossEntropy.isRagged()) {
                    // One scalar logical loss per token: [M]. Physical output
                    // capacity [B*M] is derived by placement, not saved here.
                } else if (rawLossDimensions.size() == 1)
                    rawLossDimensions = {1};
                else
                    rawLossDimensions.pop_back();
            }
            categoricalCrossEntropy.lossTensor = Tensor(DataType::FP32, rawLossDimensions);
            categoricalCrossEntropy.lossShaperInput = categoricalCrossEntropy.lossTensor;
            if (categoricalCrossEntropy.isRagged())
                categoricalCrossEntropy.raggedRawLossTensor =
                    categoricalCrossEntropy.raggedPredictionsTensor->withValues(categoricalCrossEntropy.lossTensor);
            categoricalCrossEntropy.addToNetwork(_network.value());
        }
    }

    virtual CategoricalCrossEntropy::Builder &logitsNativeLossAddedToNetwork() {
        THOR_THROW_IF_FALSE(!_logitsNativeLossAddedToNetwork.has_value());
        _logitsNativeLossAddedToNetwork = true;
        return *this;
    }

    std::optional<Network *> _network;
    std::optional<Tensor> _predictions;
    std::optional<Tensor> _labels;
    std::optional<RaggedTensor> _raggedPredictions;
    std::optional<RaggedTensor> _raggedLabels;
    std::optional<RaggedTensor> _raggedMask;
    std::optional<LossShape> _lossShape;
    std::optional<float> _lossWeight;
    std::optional<bool> _logitsNativeLossAddedToNetwork;
    std::optional<uint32_t> _ignoreIndex;
    std::optional<Tensor> _mask;
    std::optional<float> _labelSmoothing;

    friend class CategoricalCrossEntropy;
    friend class SparseCategoricalCrossEntropy;
};

class SparseCategoricalCrossEntropy : public CategoricalCrossEntropy {
   public:
    class Builder;
    SparseCategoricalCrossEntropy() {}

    ~SparseCategoricalCrossEntropy() override {}

    std::shared_ptr<Layer> clone() const override { return std::make_shared<SparseCategoricalCrossEntropy>(*this); }

    std::string getLayerType() const override { return "SparseCategoricalCrossEntropy"; }

    static void deserialize(const nlohmann::json &j, Network *network);
};

class SparseCategoricalCrossEntropy::Builder : public CategoricalCrossEntropy::Builder {
   public:
    SparseCategoricalCrossEntropy build() {
        SparseCategoricalCrossEntropy sparseCategoricalCrossEntropy;
        populateAndAdd(sparseCategoricalCrossEntropy, LabelType::SPARSE, _numClasses);
        return sparseCategoricalCrossEntropy;
    }

    virtual SparseCategoricalCrossEntropy::Builder &network(Network &_network) {
        CategoricalCrossEntropy::Builder::network(_network);
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &predictions(Tensor _predictions) {
        CategoricalCrossEntropy::Builder::predictions(_predictions);
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &predictions(RaggedTensor _predictions) {
        CategoricalCrossEntropy::Builder::predictions(std::move(_predictions));
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &labels(Tensor _labels) {
        CategoricalCrossEntropy::Builder::labels(_labels);
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &labels(RaggedTensor _labels) {
        CategoricalCrossEntropy::Builder::labels(std::move(_labels));
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &numClasses(uint32_t _numClasses) {
        THOR_THROW_IF_FALSE(!this->_numClasses.has_value());
        THOR_THROW_IF_FALSE(_numClasses > 1);
        this->_numClasses = _numClasses;
        return *this;
    }

    /**
     * Label smoothing epsilon, 0 .. 1: the target is (1 - epsilon) at the label plus epsilon / numClasses at every class,
     * so the loss is (1 - epsilon)(-log p[label]) + epsilon mean_c(-log p[c]). Applies to training and the reported loss
     * alike; 0 is none. Rows the ignore index or mask skips still have no loss and no gradient.
     */
    virtual SparseCategoricalCrossEntropy::Builder &labelSmoothing(float epsilon) {
        THOR_THROW_IF_FALSE(!this->_labelSmoothing.has_value());
        if (!(epsilon >= 0.0f && epsilon <= 1.0f))
            throw std::invalid_argument("SparseCategoricalCrossEntropy: labelSmoothing is 0 .. 1, got " + std::to_string(epsilon) + ".");
        if (epsilon != 0.0f) this->_labelSmoothing = epsilon;
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &ignoreIndex(uint32_t _ignoreIndex) {
        THOR_THROW_IF_FALSE(!this->_ignoreIndex.has_value());
        this->_ignoreIndex = _ignoreIndex;
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &mask(Tensor _mask) {
        THOR_THROW_IF_FALSE(!this->_raggedMask.has_value());
        THOR_THROW_IF_FALSE(!this->_mask.has_value());
        THOR_THROW_IF_FALSE(!_mask.getDimensions().empty());
        this->_mask = _mask;
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &mask(RaggedTensor _mask) {
        THOR_THROW_IF_FALSE(!this->_mask.has_value());
        THOR_THROW_IF_FALSE(!this->_raggedMask.has_value());
        THOR_THROW_IF_FALSE(_mask.isInitialized());
        this->_raggedMask = std::move(_mask);
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &reportsBatchLoss() {
        CategoricalCrossEntropy::Builder::reportsBatchLoss();
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &reportsPerOutputLoss() {
        CategoricalCrossEntropy::Builder::reportsPerOutputLoss();
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &reportsPerExampleLoss() {
        CategoricalCrossEntropy::Builder::reportsPerExampleLoss();
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &reportsNoLoss() {
        CategoricalCrossEntropy::Builder::reportsNoLoss();
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &reportsRawLoss() {
        CategoricalCrossEntropy::Builder::reportsRawLoss();
        return *this;
    }

    virtual SparseCategoricalCrossEntropy::Builder &lossWeight(float lossWeight) {
        CategoricalCrossEntropy::Builder::lossWeight(lossWeight);
        return *this;
    }

   protected:
    virtual SparseCategoricalCrossEntropy::Builder &logitsNativeLossAddedToNetwork() {
        CategoricalCrossEntropy::Builder::logitsNativeLossAddedToNetwork();
        return *this;
    }

   private:
    std::optional<uint32_t> _numClasses;

    friend class CategoricalCrossEntropy;
    friend class SparseCategoricalCrossEntropy;
};

}  // namespace Thor

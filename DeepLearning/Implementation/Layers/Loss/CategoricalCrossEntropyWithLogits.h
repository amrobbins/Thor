#pragma once

#include <optional>

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Loss/LossWeight.h"
#include "Utilities/TensorOperations/Loss/CategoricalCrossEntropyWithLogitsLoss.h"

namespace ThorImplementation {

// Categorical cross-entropy on logits with one label a class (one-hot rows, smoothed or soft labels), its gradient
// and, when connected, the probabilities, in one launch (launchCategoricalCrossEntropyWithLogits).
//
// predictions: logits [..., classes] (FP16, BF16, FP32). labels: the same dimensions, in the logits' type or FP32.
// featureOutput (the raw loss): one value a row, [...] ([1] for a single row [classes]): -sum y log softmax(z), times
// the loss weight. errorOutput: (softmax(z) sum y - y) x lossScalingFactor x lossWeight, written by the forward launch
// of a training pass; a validation pass computes the loss alone. A partial batch launches its valid examples' rows
// only; the rest of the loss, gradient and probabilities tensors is zero.
//
// Ragged (raggedBatchSize set): logits and labels are packed [capacity, classes] values on a row partition whose active
// count arrives on ACTIVE_COUNT_CONNECTION_TYPE; the loss [capacity] and the gradient and probabilities cover the
// active tokens, from the host count the partition's input publishes (the device count where none is published).
// Nothing past them is read or written, and no example tail is masked: the active count is the batch's extent.
class CategoricalCrossEntropyWithLogits : public Loss {
   public:
    static constexpr int ACTIVE_COUNT_CONNECTION_TYPE = 9342;  // as the sparse-label loss's

    explicit CategoricalCrossEntropyWithLogits(DataType lossDataType,
                                               std::optional<float> lossWeight = std::nullopt,
                                               std::optional<uint32_t> raggedBatchSize = std::nullopt);
    ~CategoricalCrossEntropyWithLogits() override {}

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError) override;

    std::optional<Tensor> connectToPreviousLayer(Layer *previousLayer,
                                                 std::optional<Tensor> featureInput,
                                                 Stream stream,
                                                 bool backPropagateError,
                                                 int connectionType) override;
    std::optional<Tensor> connectToActiveCountInputLayer(Layer *activeCountLayer,
                                                         std::optional<Tensor> activeCount,
                                                         Stream activeCountStream);

    void initialize() override;
    void cleanup() override;
    void compileImpl() override;
    void infer(std::optional<Tensor> logits, std::optional<Tensor> loss, Stream stream) override;
    void backProp(std::optional<Tensor> labels, std::optional<Tensor> logits, std::optional<Tensor> lossGradient, Stream stream) override;
    void forward(std::optional<Tensor> inputTensor, bool validationPass, uint32_t validExampleCount = 0) override;
    void backward(std::optional<Tensor> errorInput, uint32_t validExampleCount = 0) override;
    uint64_t logicalByteCountForward(uint64_t validExampleCount) override;
    uint64_t logicalByteCountBackward(uint64_t validExampleCount) override;
    void ensureNoDeviceCrossing() override;
    std::string getType() override;
    bool providesProbabilities() const override { return true; }

    // Ragged logits are packed on the partition of the managed active count; the gradient covers the active rows.
    std::vector<PackedRowsLayout> getPackedRowsLayoutsOfInput(const Tensor &input) const override {
        if (!usesRaggedActiveCount() || !featureInput.has_value() || featureInput.value() != input ||
            !activeCountInput.has_value())
            return {};
        const std::vector<uint64_t> dimensions = input.getDimensions();
        if (dimensions.empty() || dimensions[0] == 0 || input.getTotalNumElements() % dimensions[0] != 0) return {};
        return {PackedRowsLayout{activeCountInput.value(), dimensions[0], input.getTotalNumElements() / dimensions[0]}};
    }
    std::vector<Stream> getProcessingStreams() override;
    std::vector<Event> getSynchronizeEvents() override;

    static std::vector<uint64_t> rawLossDimensionsForFeatureInput(const std::vector<uint64_t> &featureInputDimensions);

   protected:
    void advanceDataIfReady(bool validationPass) override;

   private:
    [[nodiscard]] uint64_t validRowsThisBatch() const;
    [[nodiscard]] bool usesRaggedActiveCount() const { return raggedBatchSize.has_value(); }
    [[nodiscard]] uint32_t resolveRaggedValidExampleCount(uint32_t validExampleCount) const;
    // The active rows of the examples before validExamples (0: all), from the published host partition; nullopt
    // where it is not published or does not fit the capacity.
    [[nodiscard]] std::optional<uint64_t> publishedActiveRows(uint64_t validExamples) const;

    uint64_t numRows = 0;
    uint32_t numClasses = 0;
    bool gradientWantedThisPass = true;  // false in a validation pass (set before forward runs infer)
    std::optional<float> lossWeight;
    std::optional<uint32_t> raggedBatchSize;
    std::optional<Tensor> activeCountInput;
    Stream activeCountStream;
    Event activeCountReadyEvent;
    bool activeCountReceived = false;
    Event auxiliaryInputsReusableEvent;
};

}  // namespace ThorImplementation

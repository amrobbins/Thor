#pragma once

#include <optional>

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Loss/LossWeight.h"
#include "Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsLoss.h"

namespace ThorImplementation {

class SparseCategoricalCrossEntropyWithLogits : public Loss {
   public:
    static constexpr int MASK_CONNECTION_TYPE = 9341;
    static constexpr int ACTIVE_COUNT_CONNECTION_TYPE = 9342;

    SparseCategoricalCrossEntropyWithLogits(DataType lossDataType,
                                            std::optional<float> lossWeight = std::nullopt,
                                            std::optional<uint32_t> ignoreIndex = std::nullopt,
                                            std::optional<uint32_t> raggedBatchSize = std::nullopt,
                                            float labelSmoothing = 0.0f);
    ~SparseCategoricalCrossEntropyWithLogits() override {}

    // Label smoothing epsilon, 0 .. 1 (0: none): target (1 - epsilon) at the label plus epsilon / classes at every class.
    [[nodiscard]] float getLabelSmoothing() const { return labelSmoothing; }

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError) override;

    std::optional<Tensor> connectToPreviousLayer(Layer *previousLayer,
                                                 std::optional<Tensor> featureInput,
                                                 Stream stream,
                                                 bool backPropagateError,
                                                 int connectionType) override;

    std::optional<Tensor> connectToMaskInputLayer(Layer *maskLayer, std::optional<Tensor> mask, Stream maskStream);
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
    // softmax(logits), written by the loss's launch when a consumer is connected (every row before the active count).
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

   protected:
    void advanceDataIfReady(bool validationPass) override;

   private:
    static bool sparseLabelOrMaskDimensionsMatchFeaturePrefix(const std::vector<uint64_t> &candidateDimensions,
                                                              const std::vector<uint64_t> &featureInputDimensions);
    static std::vector<uint64_t> rawLossDimensionsForFeatureInput(const std::vector<uint64_t> &featureInputDimensions);
    void launchForCurrentTypes();
    [[nodiscard]] bool usesRaggedActiveCount() const { return raggedBatchSize.has_value(); }
    uint32_t resolveRaggedValidExampleCount(uint32_t validExampleCount) const;
    [[nodiscard]] uint64_t validRowsThisBatch() const;
    void recordCurrentBatchCardinality(uint32_t validExampleCount);
    void finishCurrentBatchCardinality();

    std::optional<Tensor> maskInput;
    Stream maskStream;
    Event maskReadyEvent;
    bool maskReceived = false;
    std::optional<Tensor> activeCountInput;
    Stream activeCountStream;
    Event activeCountReadyEvent;
    bool activeCountReceived = false;
    Event auxiliaryInputsReusableEvent;
    uint32_t numRows = 0;
    uint32_t numClasses = 0;
    bool gradientWantedThisPass = true;  // false in a validation pass (set by forward before infer)
    std::optional<uint32_t> ignoreIndex;
    std::optional<float> lossWeight;
    std::optional<uint32_t> raggedBatchSize;
    float labelSmoothing = 0.0f;
};

}  // namespace ThorImplementation

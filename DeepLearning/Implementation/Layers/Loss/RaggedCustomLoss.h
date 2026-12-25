#pragma once

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/TensorOperations/Ragged/RowPartition.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <set>
#include <unordered_map>
#include <vector>

namespace ThorImplementation {

inline constexpr RaggedPartitionRequirement kRaggedCustomLossPartitionRequirement =
    RaggedPartitionRequirement::DEVICE_ACTIVE_COUNT;

// Internal valuewise loss execution primitive for rank-1 ragged sequences.
//
// Predictions and labels are packed values with physical shape
//   [max_total_values, ...trailing value dimensions...]
// and the structural input is Thor's managed [1] DEVICE_ACTIVE_COUNT carrier.
// That scalar, not packed capacity, controls the device-side execution extent:
// only [0, active_value_count) is read or written. Inactive packed capacity is
// deliberately left untouched.
//
// The logical batch cardinality is carried independently from
// max_total_values.  This is important for Thor's optimizer semantics: valid
// examples are logical rows, never packed tokens.  For a partial batch, the
// canonical partition must represent invalid tail rows [valid_examples, B) as
// empty, matching Thor's ragged batch materialization contract.  RaggedLossShaper
// owns reduction/shaping semantics; this layer intentionally produces only the raw packed
// valuewise loss and packed gradients for configured differentiable value inputs. The
// secondary inputs cover distribution losses with additional learned token-varying
// parameters. Every configured secondary is differentiable and uses the same packed
// geometry as predictions.
class RaggedCustomLoss : public Loss {
   public:
    static constexpr const char* RAGGED_OFFSETS_INPUT_NAME = "__thor_ragged_offsets";

    enum class InputConnection : int {
        PREDICTIONS = 0,
        LABELS = 1,
        OFFSETS = 2,
        EXAMPLE_WEIGHTS = 3,
        SECONDARY_INPUT = 4,
        SECONDARY_INPUT_BASE = SECONDARY_INPUT,
    };

    // The gradients (of predictions and of each secondary input) are derived by autodiff from the loss expression unless
    // gradientExpression supplies them: d loss / d input, outputs `<input>_grad` (lossGradientName). Either way they are
    // scaled by the loss weight and the loss scaling factor here.
    RaggedCustomLoss(DynamicExpression lossExpression,
                     std::optional<DynamicExpression> gradientExpression,
                     uint64_t batchSize,
                     uint64_t maxTotalValues,
                     std::string predictionsName = "predictions",
                     std::string labelsName = "labels",
                     std::string lossName = "loss",
                     std::optional<float> lossWeight = std::nullopt,
                     std::optional<std::string> exampleWeightsName = std::nullopt,
                     std::vector<std::string> secondaryInputNames = {});

    ~RaggedCustomLoss() override = default;

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> connectToPreviousLayer(Layer* previousLayer,
                                                 std::optional<Tensor> featureInput,
                                                 Stream stream,
                                                 bool backPropagateError,
                                                 int connectionType = 0) override;

    void compileImpl() override;
    void initialize() override;
    void cleanup() override;
    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override;
    void pruneTrainingBackpropPathIfInactive() override;
    void forward(std::optional<Tensor> inputTensor, bool validationPass, uint32_t validExampleCount = 0) override;
    void backward(std::optional<Tensor> errorInput, uint32_t validExampleCount = 0) override;

    std::vector<Stream> getProcessingStreams() override;
    std::vector<Event> getSynchronizeEvents() override;
    void ensureNoDeviceCrossing() override;

    std::string getType() override { return "RaggedCustomLoss"; }

    // The packed predictions on the partition of the offsets input. Secondary inputs are not declared: they may be
    // dense per-row tensors.
    std::vector<PackedRowsLayout> getPackedRowsLayoutsOfInput(const Tensor& input) const override {
        if (!featureInput.has_value() || featureInput.value() != input || !offsetsInput.has_value() ||
            maxTotalValues == 0 || input.getTotalNumElements() % maxTotalValues != 0)
            return {};
        for (const SecondaryInputState& secondary : secondaryInputs)
            if (secondary.input.has_value() && secondary.input.value() == input) return {};
        return {PackedRowsLayout{offsetsInput.value(), maxTotalValues, input.getTotalNumElements() / maxTotalValues}};
    }
    bool supportsPartialBatches() const override { return true; }

    [[nodiscard]] uint64_t getLogicalBatchSize() const { return batchSize; }
    [[nodiscard]] uint64_t getMaxTotalValues() const { return maxTotalValues; }
    [[nodiscard]] std::optional<Tensor> getOffsetsInput() const { return offsetsInput; }
    [[nodiscard]] std::optional<Tensor> getExampleWeightsInput() const { return exampleWeightsInput; }
    [[nodiscard]] std::optional<Tensor> getSecondaryInput() const {
        return secondaryInputs.empty() ? std::nullopt : secondaryInputs.front().input;
    }
    [[nodiscard]] std::optional<Tensor> getSecondaryErrorOutput() const {
        return secondaryInputs.empty() ? std::nullopt : secondaryInputs.front().errorOutput;
    }
    [[nodiscard]] size_t getNumSecondaryInputs() const { return secondaryInputs.size(); }
    [[nodiscard]] std::optional<Tensor> getSecondaryInput(size_t index) const {
        if (index >= secondaryInputs.size()) return std::nullopt;
        return secondaryInputs[index].input;
    }
    [[nodiscard]] std::optional<Tensor> getSecondaryErrorOutput(size_t index) const {
        if (index >= secondaryInputs.size()) return std::nullopt;
        return secondaryInputs[index].errorOutput;
    }

    uint64_t logicalByteCountForward(uint64_t validExampleCount) override;
    uint64_t logicalByteCountBackward(uint64_t validExampleCount) override;

   protected:
    void advanceDataIfReady(bool validationPass) override;

   private:
    using TensorMap = std::unordered_map<std::string, Tensor>;

    DynamicExpression withRaggedExtent(const DynamicExpression& expression,
                                       const std::unordered_map<std::string, DataType>& outputDataTypes,
                                       const char* what) const;
    void validateExpressionContract(const DynamicExpression& expression,
                                    const std::set<std::string>& expectedOutputNames,
                                    const char* what) const;
    TensorMap buildInputs() const;
    DynamicExpression weightedLossExpression() const;
    std::unordered_map<std::string, DataType> gradientDataTypes() const;
    std::vector<std::string> differentiableInputNames() const;
    // The weighted, scaled gradients: derived from the weighted loss, or the supplied ones.
    DynamicExpression weightedGradientExpression() const;
    // The weighted loss and gradients over the active prefix as one build writing `outputs`, or nullopt when supplied
    // gradients can't share the loss's graph.
    std::optional<DynamicExpressionBuild> buildWeightedLossAndGradient(const TensorMap& inputs, const TensorMap& outputs);
    uint64_t elementsPerValue() const;
    uint32_t resolveValidExampleCount(uint32_t validExampleCount) const;
    void recordLogicalBatchCardinality(uint32_t validExampleCount);
    void synchronizeComputeStreamForInputs();
    void markAuxiliaryInputsReusableAfterCompute();

    void infer(std::optional<Tensor> predictions, std::optional<Tensor> loss, Stream stream) override;
    void backProp(std::optional<Tensor> labels,
                  std::optional<Tensor> predictions,
                  std::optional<Tensor> lossGradient,
                  Stream stream) override;

    DynamicExpression lossExpression;
    std::optional<DynamicExpression> gradientExpression;
    uint64_t batchSize;
    uint64_t maxTotalValues;
    std::string predictionsName;
    std::string labelsName;
    std::string lossName;
    std::string gradientName;  // lossGradientName(predictionsName)
    std::optional<float> lossWeight;
    std::optional<std::string> exampleWeightsName;

    struct SecondaryInputState {
        std::string inputName;
        std::string gradientName;  // lossGradientName(inputName)
        std::optional<Tensor> input;
        std::optional<Tensor> errorOutput;
        std::optional<Layer*> previousLayer;
        Stream stream;
        Event readyEvent;
        bool received = false;
    };
    std::vector<SecondaryInputState> secondaryInputs;

    std::optional<Tensor> offsetsInput;
    Stream offsetsStream;
    Event offsetsReadyEvent;
    bool offsetsReceived = false;

    std::optional<Tensor> exampleWeightsInput;
    Stream exampleWeightsStream;
    Event exampleWeightsReadyEvent;
    bool exampleWeightsReceived = false;

    Event auxiliaryInputsReusableEvent;

    std::shared_ptr<PreparedDynamicExpression> lossPrepared;
    std::shared_ptr<StampedExecutionPlan> lossStamped;
    std::function<void(Stream&)> lossPreRunHook;

    // Used in training passes: one plan computes the loss and its gradients in the forward pass, reading the inputs
    // once. Supplied gradients that can't share the loss's graph run as the gradient plan below, in backward. Where nothing
    // reads the raw loss (rawLossIsRead) there is only the gradient plan.
    std::shared_ptr<PreparedDynamicExpression> lossAndGradientPrepared;
    std::shared_ptr<StampedExecutionPlan> lossAndGradientStamped;
    std::function<void(Stream&)> lossAndGradientPreRunHook;

    std::shared_ptr<PreparedDynamicExpression> gradientPrepared;
    std::shared_ptr<StampedExecutionPlan> gradientStamped;
    std::function<void(Stream&)> gradientPreRunHook;

    bool hasGradientPlan() const { return lossAndGradientStamped != nullptr || gradientStamped != nullptr; }
};

}  // namespace ThorImplementation

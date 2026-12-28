#pragma once

#include "DeepLearning/Api/BatchValidity.h"
#include "Utilities/TensorOperations/Masking/BatchValidity.h"
#include "DeepLearning/Implementation/Layers/Loss.h"
#include "Utilities/Expression/DynamicExpression.h"

#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace ThorImplementation {

class MultiInputCustomLoss : public Loss {
   public:
    // The gradients are derived by autodiff from the loss expression unless gradientExpression supplies them: d loss /
    // d input for each differentiable input, outputs `<input>_grad` (lossGradientName). Either way they are scaled by the
    // loss weight here.
    MultiInputCustomLoss(DynamicExpression lossExpression,
                         std::optional<DynamicExpression> gradientExpression,
                         std::vector<std::string> inputNames,
                         std::vector<bool> differentiable,
                         std::string lossName = "loss",
                         std::optional<float> lossWeight = std::nullopt,
                         bool usesBatchValidity = false,
                         bool requiresFullBatch = false);

    ~MultiInputCustomLoss() override = default;

    std::optional<Tensor> createFeatureOutputTensor() override;
    void connectToNextLayer(Layer* nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override;
    std::optional<Tensor> connectToPreviousLayer(
        Layer* previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType = 0) override;
    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override;
    void compileImpl() override;
    void cleanup() override;
    void initialize() override;

    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t validExampleCount = 0) override;
    void backward(std::optional<Tensor> errorInput, uint32_t validExampleCount = 0) override;

    std::string getType() override { return "MultiInputCustomLoss"; }
    bool supportsPartialBatches() const override { return !fullBatchRequired; }
    std::optional<Tensor> getErrorOutput(uint32_t inputIndex) const;
    std::vector<std::optional<Tensor>> getErrorOutputs() const { return errorOutputs; }
    Stream getStream() override;
    std::vector<Stream> getProcessingStreams() override;
    std::vector<Event> getSynchronizeEvents() override;
    void pruneTrainingBackpropPathIfInactive() override;

   protected:
    using TensorMap = std::unordered_map<std::string, Tensor>;

    TensorMap buildLossInputs() const;
    TensorMap buildLossOutputs() const;
    TensorMap buildGradientOutputs() const;

    void validateExpressionOutputNames(const DynamicExpression& expression,
                                       const std::set<std::string>& expectedOutputNames,
                                       const std::string& what) const;
    DynamicExpression weightedLossExpression() const;
    // The weighted, scaled gradients, each stored in its input's dtype: derived from the weighted loss, or the supplied ones.
    DynamicExpression weightedGradientExpression() const;
    // The weighted loss and gradients as one build writing `outputs`, or nullopt when supplied gradients can't share the
    // loss's graph.
    std::optional<DynamicExpressionBuild> buildWeightedLossAndGradient(const TensorMap& inputs, const TensorMap& outputs);
    std::unordered_map<std::string, DataType> gradientDataTypes() const;

    std::pair<std::vector<uint64_t>, DataType> inferExpressionOutputDescriptor(const DynamicExpression& expression,
                                                                                const std::string& outputName,
                                                                                const std::string& what) const;

    DynamicExpression lossExpression;
    std::optional<DynamicExpression> gradientExpression;
    std::vector<std::string> inputNames;
    // lossGradientName(inputNames[i]) for a differentiable input, nullopt for an auxiliary one.
    std::vector<std::optional<std::string>> gradientNames;
    std::string lossName;
    std::optional<float> lossWeight;
    bool batchValidityMaskEnabled = false;
    bool fullBatchRequired = false;
    Tensor batchValidityMask;
    BatchValidityMaskWritten batchValidityMaskWritten;

    std::vector<std::optional<Tensor>> featureInputs;
    std::vector<std::optional<Tensor>> errorOutputs;
    std::vector<Stream> inputStreams;
    std::vector<Event> inputReadyEvents;
    Event inputsReusableEvent;
    std::vector<std::optional<Layer*>> previousLayers;

    std::set<unsigned long> allForwardInputTensorIds;
    std::set<unsigned long> stillWaitingForForwardInputTensorIds;
    uint32_t currentValidExampleCount = 0;
    bool batchCardinalitySet = false;

    std::shared_ptr<PreparedDynamicExpression> lossPrepared;
    std::shared_ptr<StampedExecutionPlan> lossStamped;
    std::function<void(Stream&)> lossPreRunHook;

    // Used in training passes: one plan computes the loss and its gradients, reading the inputs once. Supplied gradients
    // that can't share the loss's graph run as the gradient plan below, after the loss plan. Where nothing reads the raw
    // loss (rawLossIsRead) there is only the gradient plan.
    std::shared_ptr<PreparedDynamicExpression> lossAndGradientPrepared;
    std::shared_ptr<StampedExecutionPlan> lossAndGradientStamped;
    std::function<void(Stream&)> lossAndGradientPreRunHook;

    std::shared_ptr<PreparedDynamicExpression> gradientPrepared;
    std::shared_ptr<StampedExecutionPlan> gradientStamped;
    std::function<void(Stream&)> gradientPreRunHook;

    [[nodiscard]] std::vector<std::shared_ptr<StampedExecutionPlan>> lossPlans() const override { return {lossStamped, lossAndGradientStamped}; }
    // Its differentiable inputs: what layers before it compute (a GAN's scores, a ranking's pair). Not its auxiliary ones
    // (labels, weights, a mask), which come in with the batch.
    [[nodiscard]] std::vector<Tensor> justWrittenInputs() const override {
        std::vector<Tensor> written;
        for (size_t i = 0; i < featureInputs.size(); ++i)
            if (i < gradientNames.size() && gradientNames[i].has_value() && featureInputs[i].has_value()) written.push_back(featureInputs[i].value());
        return written;
    }
    bool hasGradientPlan() const { return lossAndGradientStamped != nullptr || gradientStamped != nullptr; }

   private:
    static std::string joinNames(const std::set<std::string>& names);
    static std::set<std::string> presentNames(const std::vector<std::optional<std::string>>& names);
    uint32_t requireInputIndexFromConnectionType(int connectionType) const;
    Stream& computeStream();
    const Stream& computeStream() const;
    void synchronizeComputeStreamForInputs();
    void resetForwardBookkeeping();
    uint32_t getPhysicalBatchCapacity() const;
    uint32_t getValidExampleCount() const;
    void recordBatchCardinality(uint32_t validExampleCount);
    void maskInvalidBatchTail(Tensor& tensor, const char* tensorRole);

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) override;
    void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) override;
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError) override;
};

}  // namespace ThorImplementation

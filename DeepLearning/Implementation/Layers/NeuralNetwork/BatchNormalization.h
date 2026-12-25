#pragma once

#include <optional>
#include <vector>
#include "DeepLearning/Implementation/Layers/NeuralNetwork/FusableNormApply.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include <memory>

namespace ThorImplementation {

class BatchNormEpilogueKernels;
class BatchNormFold;

/**
 * Parameter epsilon is used in the batch normalization formula and must be >= 0.00001.
 * Parameter exponentialRunningAverageFactor is the steady-state floor for the running-stat update factor. Training begins with an exact
 * cumulative moving average using factor 1 / numItemsObserved, then switches to the configured EMA factor once that factor is larger.
 * cuDNN applies the selected factor via: runningMean = runningMean*(1-factor) + newMean*factor.
 *
 * This layer will serialize processing of each input by synchronizing all streams with stream[0] when multiple connections are present.
 *
 * Every connection runs on Thor's batch normalization kernels (BatchNormKernels.h): the training forward, the backward and the forward on
 * the running statistics, for FP16, BF16 or FP32 inputs of any channel count; their 16-byte packet form where the tensors allow it.
 *
 * An activation, when given, runs in the same kernels: the layer's output is activation(BN(x)), and its backward takes the
 * gradient of that output (BatchNormEpilogueKernels.h). It is an expression of one input, z (kDirectConv1dEpilogueInput, the
 * normalized value), pointwise in z (batchNormKernelsTakeEpilogue); the kernels are compiled for it when the layer is.
 *
 * Batch Normalization supports rank-2 [N, C], rank-3 [N, W, C], rank-4 [N, H, W, C], or rank-5 [N, D, H, W, C] input tensors: channels-last,
 * each channel normalized over every other axis.
 *
 * Full-capacity training batches use live batch statistics and update scale, bias, and running statistics. Validation, inference-only
 * execution, and partial-capacity training batches use the fixed running statistics. A partial-capacity training batch still propagates dx,
 * but it does not produce or apply BatchNormalization parameter gradients.
 *
 * Folded into the convolution in front of it (foldInto; an inference-only layer of one connection): the convolution's kernels give this
 * layer's output, from a filter and a bias with the normalization folded in (BatchNormFold.h) and with this layer's activation, so
 * this layer's output tensor is its input's and its forward launches nothing. The four parameters stay this layer's: it compiles,
 * initializes, loads, saves and returns them as it does unfolded.
 */
class BatchNormalization : public TrainableLayer, public FusableNormApply {
   public:
    ~BatchNormalization() override;

    BatchNormalization(const TensorPlacement& placement,
                       bool inferenceOnly,
                       uint64_t numItemsObserved,
                       std::optional<double> exponentialRunningAverageFactor = std::nullopt,
                       std::optional<double> epsilon = std::nullopt,
                       std::optional<DataType> storageDataType = std::nullopt,
                       std::vector<std::shared_ptr<PhysicalParameter>> physicalParameters = {},
                       int64_t stampedId = -1,
                       std::optional<Expression> activation = std::nullopt);

    double getExponentialRunningAverageFactor() const { return exponentialRunningAverageFactor; }
    void setExponentialRunningAverageFactor(double exponentialRunningAverageFactor) {
        THOR_THROW_IF_FALSE(exponentialRunningAverageFactor > 0.0);
        THOR_THROW_IF_FALSE(exponentialRunningAverageFactor <= 1.0);
        this->exponentialRunningAverageFactor = exponentialRunningAverageFactor;
    }

    double getEpsilon() const { return epsilon; }
    void setEpsilon(double epsilon) { this->epsilon = epsilon; }

    std::string getLayerType() override { return "BatchNormalization"; }

    // The activation the kernels apply after the normalization (an expression of z), if any.
    const std::optional<Expression>& getActivation() const { return activation; }
    // After compile, with an activation: the kernels compiled for a connection (their registers and compile time).
    std::shared_ptr<const BatchNormEpilogueKernels> getEpilogueKernels(uint32_t connectionNumber = 0) const {
        return connectionNumber < epilogueKernels.size() ? epilogueKernels[connectionNumber] : nullptr;
    }

    // After compile: the kernels' plan of a connection (its form, partition and workspace).
    std::optional<BatchNormKernelPlan> getKernelPlan(uint32_t connectionNumber = 0) const {
        return connectionNumber < kernelPlans.size() ? kernelPlans[connectionNumber] : std::nullopt;
    }

    // Before the layer connects: hands its four parameters and its epsilon to `fold`, the convolution's in front of it,
    // which takes the normalization (and whose layer runs this one's activation). Throws for a layer that trains.
    void foldInto(std::shared_ptr<BatchNormFold> fold);
    [[nodiscard]] bool isFolded() const { return fold != nullptr; }
    bool handsFeatureInputOn() const override { return isFolded(); }

    uint64_t getNumItemsObserved() const { return itemsObserved; }
    void setNumItemsObserved(uint64_t numItemsObserved) { itemsObserved = numItemsObserved; }

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) override;
    void forward(std::optional<Tensor> featureInput, bool isValidation, uint32_t validExampleCount = 0) override;
    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override;

    uint64_t flopCountForward() override;
    uint64_t flopCountBackward() override;
    uint64_t logicalByteCountForward() override;
    uint64_t logicalByteCountBackward() override;

    void cleanup() override;

   protected:
    void compileImpl() override;

   private:
    void computeFeatureOut(uint32_t connectionNumber) override;
    bool usesFusedBackwardImplementation() const override { return true; }
    std::optional<detail::ProducerCompletionEvent> computeErrorOutAccumulateWeightsGradienFused(uint32_t connectionNumber, bool clearWeightsGradientFirstIfFused) override;
    void accumulateWeightsGradient(uint32_t connectionNumber, bool clearGradientFirst) override;
    bool shouldApplyParameterUpdatesForBatch(uint32_t validExampleCount) const override;
    BatchNormKernelPlan planFor(uint32_t connectionNumber) const;
    [[nodiscard]] std::string ownKernelsLabel() const override { return "BatchNormalization#" + std::to_string(getId()); }
    [[nodiscard]] std::optional<NormInPass> normIn(LayerPass pass) const override;

    void runForward(std::optional<Tensor> inputTensor,
                    std::optional<Tensor> outputTensor,
                    Stream stream,
                    unsigned int connectionNumber,
                    Tensor weights,
                    std::optional<Tensor> biases);

   protected:
    Tensor weights;
    Tensor biases;
    Tensor resultRunningMean;
    Tensor resultRunningVariance;

   private:
    unsigned int batchSize = 0;
    unsigned int numChannels = 0;

    double exponentialRunningAverageFactor;
    uint64_t itemsObserved = 0;
    double epsilon;
    std::optional<Expression> activation;
    // foldInto: the fold of the convolution in front of this layer, which gives its output.
    std::shared_ptr<BatchNormFold> fold;

    std::vector<Tensor> resultSaveMean;
    std::vector<Tensor> resultSaveInvVariance;
    std::vector<bool> forwardUsedTrainingStatistics;
    LayerPass forwardPass = LayerPass::Training;  // of the last forward
    std::vector<Tensor> scratchDScale;
    std::vector<Tensor> scratchDBias;

    // A connection's plan of Thor's kernels, and a workspace for each call (partials and coefficients, nothing kept
    // between calls) leased on the stream the call runs on. The forward's serves the forward on the running statistics
    // too; an inference-only layer has no backward one.
    std::vector<std::optional<BatchNormKernelPlan>> kernelPlans;
    std::vector<StageScratch> forwardWorkspaces;
    std::vector<StageScratch> backwardWorkspaces;
    // With an activation: a connection's kernels (equal ones are one compile: the direct kernels' cache).
    std::vector<std::shared_ptr<const BatchNormEpilogueKernels>> epilogueKernels;

    // One stable dependency event per connection. The returned Event copy is
    // consumed immediately by TrainableLayer; subsequent passes re-record the
    // same cudaEvent_t after all waits for the previous generation were issued.
    std::vector<Event> backwardCompletionEvents;
};

}  // namespace ThorImplementation

#pragma once

#include "DeepLearning/Implementation/Layers/NeuralNetwork/FusableNormApply.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include <optional>
#include <vector>

namespace ThorImplementation {

// Group normalization of channels-last inputs [N, spatial..., C]: each sample's channels in `groupCount` groups of
// neighbouring channels, a group normalized by its mean and variance over its channels and every spatial position, then
// a scale and a bias a channel. Training and inference alike (no running statistics). Instance normalization is this
// layer with a group a channel (groupCount == channelCount), which is what Thor::InstanceNorm stamps.
// On Thor's normalization kernels (BatchNormKernels.h: planGroupNormKernels).
class GroupNorm : public TrainableLayer, public FusableNormApply {
   public:
    ~GroupNorm() override;

    GroupNorm(const TensorPlacement& placement,
              bool inferenceOnly,
              uint64_t channelCount,
              uint64_t groupCount,
              std::optional<double> epsilon = std::nullopt,
              std::optional<DataType> parameterDataType = std::nullopt,
              std::vector<std::shared_ptr<PhysicalParameter>> physicalParameters = {},
              int64_t stampedId = -1);

    std::string getLayerType() override { return groupCount == channelCount ? "InstanceNorm" : "GroupNorm"; }

    uint64_t getChannelCount() const { return channelCount; }
    uint64_t getGroupCount() const { return groupCount; }
    double getEpsilon() const { return epsilon; }
    void setEpsilon(double value);

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) override;
    void forward(std::optional<Tensor> featureInput, bool isValidation, uint32_t batchSize = 0) override;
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
    std::optional<detail::ProducerCompletionEvent> computeErrorOutAccumulateWeightsGradienFused(uint32_t connectionNumber,
                                                                      bool clearWeightsGradientFirstIfFused) override;
    void accumulateWeightsGradient(uint32_t connectionNumber, bool clearGradientFirst) override;

    [[nodiscard]] std::string ownKernelsLabel() const override {
        return (groupCount == channelCount ? "InstanceNorm#" : "GroupNorm#") + std::to_string(getId());
    }
    [[nodiscard]] std::optional<NormInPass> normIn(LayerPass pass) const override;

    static uint64_t checkedChannelCount(uint64_t channelCount);
    static uint64_t checkedGroupCount(uint64_t groupCount, uint64_t channelCount);
    void validateConfiguredInput(const Tensor& input) const;
    uint64_t computeSpatialElementCount(const Tensor& input) const;

    uint64_t channelCount = 0;
    uint64_t groupCount = 0;
    uint64_t batchSize = 0;
    uint64_t spatialElementCount = 0;
    double epsilon = 1.0e-5;
    DataType parameterDataType = DataType::FP32;

    Tensor weights;
    Tensor biases;

    LayerPass forwardPass = LayerPass::Training;  // of the last forward
    std::vector<Tensor> saveMean;
    std::vector<Tensor> saveInvVariance;
    std::vector<Tensor> scratchDScale;
    std::vector<Tensor> scratchDBias;
    std::optional<Tensor> scratchErrorOutput;
    // One stable dependency event per connection. The returned Event copy is
    // consumed immediately by TrainableLayer; subsequent passes re-record the
    // same cudaEvent_t after all waits for the previous generation were issued.
    std::vector<Event> backwardCompletionEvents;

    // GroupNorm is a MultiConnectionLayer: every connection has its own plan and workspace.
    // A connection's plan on Thor's normalization kernels (planGroupNormKernels: each sample its own statistics, a group's).
    std::vector<std::optional<BatchNormKernelPlan>> kernelPlans;
    std::vector<StageScratch> forwardWorkspaces;
    std::vector<StageScratch> backwardWorkspaces;
};

}  // namespace ThorImplementation

#pragma once

#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnLayerNorm.h"

#include <optional>
#include <vector>

namespace ThorImplementation {

class LayerNorm : public TrainableLayer {
   public:
    ~LayerNorm() override;

    LayerNorm(const TensorPlacement& placement,
              bool inferenceOnly,
              std::vector<uint64_t> normalizedShape,
              std::optional<double> epsilon = std::nullopt,
              std::optional<DataType> parameterDataType = std::nullopt,
              std::vector<std::shared_ptr<PhysicalParameter>> physicalParameters = {},
              int64_t stampedId = -1);

    std::string getLayerType() override { return "LayerNorm"; }

    const std::vector<uint64_t>& getNormalizedShape() const { return normalizedShape; }
    uint64_t getNormalizedFeatureCount() const { return normalizedFeatureCount; }
    double getEpsilon() const { return epsilon; }
    void setEpsilon(double value);

    std::optional<Tensor> createFeatureOutputTensor() override;
    std::optional<Tensor> createErrorOutputTensor(bool backPropagateError, uint32_t connectionNumber) override;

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

    static uint64_t checkedNormalizedFeatureCount(const std::vector<uint64_t>& normalizedShape);
    void validateConfiguredInput(const Tensor& input) const;
    uint64_t computeOuterSize(const Tensor& input) const;

    std::vector<uint64_t> normalizedShape;
    uint64_t normalizedFeatureCount = 0;
    uint64_t outerSize = 0;
    double epsilon = 1.0e-5;
    DataType parameterDataType = DataType::FP32;

    Tensor weights;
    Tensor biases;

    std::vector<Tensor> saveMean;
    std::vector<Tensor> saveInvVariance;
    std::vector<Tensor> scratchDScale;
    std::vector<Tensor> scratchDBias;
    std::optional<Tensor> scratchErrorOutput;
    // One stable dependency event per connection. The returned Event copy is
    // consumed immediately by TrainableLayer; subsequent passes re-record the
    // same cudaEvent_t after all waits for the previous generation were issued.
    std::vector<Event> backwardCompletionEvents;

    // LayerNorm is a MultiConnectionLayer. Every connection owns both its
    // finalized cuDNN Frontend executable and its mutable workspace. Equivalent
    // connections may share only the immutable global selection recipe.
    std::vector<std::optional<CudnnLayerNormExecutablePlan>> forwardPlans;
    std::vector<std::optional<CudnnLayerNormExecutablePlan>> backwardPlans;
    std::vector<StageScratch> forwardWorkspaces;
    std::vector<StageScratch> backwardWorkspaces;
};

}  // namespace ThorImplementation

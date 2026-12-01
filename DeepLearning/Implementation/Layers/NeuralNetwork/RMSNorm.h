#pragma once

#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnRmsNorm.h"

#include <optional>
#include <vector>

namespace ThorImplementation {

class RMSNorm : public TrainableLayer {
   public:
    ~RMSNorm() override;

    RMSNorm(const TensorPlacement& placement,
            bool inferenceOnly,
            std::vector<uint64_t> normalizedShape,
            std::optional<double> epsilon = std::nullopt,
            std::optional<DataType> parameterDataType = std::nullopt,
            CudnnRmsNormFusedActivation fusedActivation = CudnnRmsNormFusedActivation::NONE,
            std::vector<std::shared_ptr<PhysicalParameter>> physicalParameters = {},
            int64_t stampedId = -1);

    std::string getLayerType() override { return "RMSNorm"; }

    const std::vector<uint64_t>& getNormalizedShape() const { return normalizedShape; }
    uint64_t getNormalizedFeatureCount() const { return normalizedFeatureCount; }
    double getEpsilon() const { return epsilon; }
    CudnnRmsNormFusedActivation getFusedActivation() const { return fusedActivation; }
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
    CudnnRmsNormFusedActivation fusedActivation = CudnnRmsNormFusedActivation::NONE;

    Tensor weights;

    std::vector<Tensor> saveInvVariance;
    std::vector<Tensor> scratchDScale;
    std::optional<Tensor> scratchErrorOutput;
    // One stable dependency event per connection. The returned Event copy is
    // consumed immediately by TrainableLayer; subsequent passes re-record the
    // same cudaEvent_t after all waits for the previous generation were issued.
    std::vector<Event> backwardCompletionEvents;
    // Every independently scheduled connection owns its own finalized cuDNN
    // Frontend executable(s) and scratch. Equivalent connections may share only
    // immutable process-global selection recipes.
    std::vector<std::optional<CudnnRmsNormExecutablePlan>> forwardExecutablePlans;
    std::vector<std::optional<CudnnRmsNormExecutablePlan>> backwardExecutablePlans;
    std::vector<StageScratch> forwardWorkspaces;
    std::vector<StageScratch> backwardWorkspaces;
};

}  // namespace ThorImplementation

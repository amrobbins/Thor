#pragma once

#include "DeepLearning/Implementation/Layers/Optimizers/Optimizer.h"
#include "Utilities/Expression/NewtonSchulzOrthogonalization.h"

#include <memory>
#include <string>
#include <unordered_map>

namespace ThorImplementation {

// How the orthogonalized update is scaled for the matrix's shape. An orthogonalized m x n update has per-element RMS
// 1/sqrt(max(m, n)), so without a shape factor wider layers take proportionally smaller steps.
//   None:          no factor (the update as Newton-Schulz returns it).
//   Original:      sqrt(max(1, fanOut / fanIn)), Keller Jordan's reference Muon. Thor stores rank-2 weights as
//                  [fanIn, fanOut] (FullyConnected's layout), so this is sqrt(max(1, cols / rows)).
//   MatchAdamWRms: 0.2 * sqrt(max(m, n)) (Moonshot), so the update's RMS is about 0.2, as an AdamW update's typically
//                  is: AdamW-like learning rates and weight decay carry over. It doesn't depend on the weights' layout.
enum class MuonUpdateScale : uint8_t { None = 0, Original = 1, MatchAdamWRms = 2 };

class Muon final : public Optimizer {
   public:
    // fallbackOnly: the fallback optimizer updates these weights whatever their shape (for embedding tables and output
    // heads, which Muon's matrix update is not meant for).
    Muon(uint64_t id,
         float alpha,
         float beta,
         float epsilon,
         float weightDecay,
         bool nesterov,
         NewtonSchulzOrthogonalizationOptions orthogonalizationOptions,
         std::shared_ptr<Optimizer> fallbackOptimizer,
         MuonUpdateScale updateScale = MuonUpdateScale::None,
         bool fallbackOnly = false);

    // The factor the orthogonalized update of a rows x cols weight matrix is multiplied by.
    [[nodiscard]] static float updateScaleFactor(MuonUpdateScale updateScale, uint64_t rows, uint64_t cols);

    void compile(const Tensor& weights, Stream& gradientUpdateStream, bool materializeDenseGradient = true) override;
    SparseRowGradient compileSparseRows(const Tensor& weights, uint64_t maxSparseRows, Stream& gradientUpdateStream) override;

    [[nodiscard]] bool supportsSparseRowGradients() const override;
    [[nodiscard]] bool supportsSparseRowUpdateFusion() const override;
    [[nodiscard]] bool supportsDenseUpdateFusion() const override;

    [[nodiscard]] DenseOptimizerExpression toDenseUpdateExpression(const Tensor& weights,
                                                                   const Expression& gradient,
                                                                   const std::string& namePrefix) override;
    [[nodiscard]] SparseRowOptimizerExpression toSparseRowUpdateExpression(const Tensor& weights,
                                                                           SparseRowGradient& sparseRowGradient) override;

    [[nodiscard]] std::unordered_map<std::string, float> denseUpdateRuntimeScalars(uint32_t batchSize,
                                                                                   const std::string& namePrefix) override;
    [[nodiscard]] std::unordered_map<std::string, float> sparseRowUpdateRuntimeScalars(uint32_t batchSize) override;

    void updateWeights(uint32_t batchSize) override;
    void updateSparseRows(uint32_t batchSize) override;

    std::unordered_map<std::string, float> updateHyperParameters(uint64_t epoch, uint64_t batch, uint64_t batchesPerEpoch) override;
    std::unordered_map<std::string, float> getAllHyperParameters() override;
    void restoreHyperParameters(const std::unordered_map<std::string, float>& hyperParameters) override;

    float getAlpha() const;
    float getBeta() const;
    float getEpsilon() const;
    float getWeightDecay() const;
    bool getNesterov() const;
    const NewtonSchulzOrthogonalizationOptions& getOrthogonalizationOptions() const;
    MuonUpdateScale getUpdateScale() const;
    bool isFallbackOnly() const;

    void setAlpha(float alpha);
    void setBeta(float beta);
    void setEpsilon(float epsilon);
    void setWeightDecay(float weightDecay);
    void setNesterov(bool nesterov);

    [[nodiscard]] bool isUsingMuonMatrixPath() const { return usingMuonMatrixPath_; }
    [[nodiscard]] bool isUsingFallbackPath() const { return selectedOptimizer_ != nullptr && !usingMuonMatrixPath_; }
    [[nodiscard]] std::shared_ptr<Optimizer> getSelectedOptimizer() const { return selectedOptimizer_; }
    Optimizer& stateOptimizer() override { return selectedOptimizer_ != nullptr ? selectedOptimizer_->stateOptimizer() : *this; }
    [[nodiscard]] std::shared_ptr<Optimizer> getFallbackOptimizer() const { return fallbackOptimizer_; }

    // The state dtype and the rounding step apply to the selected optimizer (the matrix path's or the fallback's).
    void setStateDataType(std::optional<DataType> stateDataType) override;
    [[nodiscard]] uint32_t getStateRoundStep() const override;
    void setStateRoundStep(uint32_t step) override;

    std::shared_ptr<Optimizer> clone() const override;

    struct RuntimeState;

   private:
    Muon(uint64_t id,
         std::shared_ptr<RuntimeState> runtimeState,
         NewtonSchulzOrthogonalizationOptions orthogonalizationOptions,
         std::shared_ptr<Optimizer> fallbackOptimizer,
         MuonUpdateScale updateScale,
         bool fallbackOnly);

    [[nodiscard]] bool shouldUseMuonMatrixPath(const Tensor& weights) const;
    [[nodiscard]] std::shared_ptr<Optimizer> makeMuonMatrixOptimizer() const;
    void selectOptimizerForDenseWeights(const Tensor& weights);
    void selectFallbackOptimizer();
    void mirrorSelectedOptimizerState();

    std::shared_ptr<RuntimeState> runtimeState_;
    NewtonSchulzOrthogonalizationOptions orthogonalizationOptions_;
    std::shared_ptr<Optimizer> fallbackOptimizer_;
    std::shared_ptr<Optimizer> selectedOptimizer_;
    MuonUpdateScale updateScale_ = MuonUpdateScale::None;
    bool fallbackOnly_ = false;
    bool usingMuonMatrixPath_ = false;
};

}  // namespace ThorImplementation

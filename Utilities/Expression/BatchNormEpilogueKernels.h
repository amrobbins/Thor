#pragma once

#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include <optional>
#include <string>

namespace ThorImplementation {

/**
 * Thor's batch normalization with an activation in its kernels (BatchNormKernels.h), the activation given as an
 * expression.
 *
 * The epilogue is an expression of one input, "z" (kDirectConv1dEpilogueInput): the normalized value
 * a * (x - mean) + beta, in FP32. It must be pointwise, as a direct convolution kernel's epilogue is
 * (DirectConv1dEpilogue.h): arithmetic, comparisons, where, min / max and the unary math functions of z and constants.
 * The forward stores epilogue(z); the backward multiplies dy by d epilogue / d z at the z it recomputes from x (AutoDiff
 * of the expression), so nothing between the normalization and the activation is stored or read.
 *
 * The three kernels that touch the epilogue (the apply, the backward sums, the backward apply) are BatchNormKernels.cuh's,
 * compiled at construction with the epilogue's text, through the direct kernels' compile and cache (compileDirectKernel:
 * equal epilogues, types and forms on one GPU compile once). The statistics, the finishes and the coefficients are the
 * plan's kernels.
 */
enum class BatchNormEpilogueKernel { Apply, BackwardSums, BackwardApply };

// Whether the kernels can run `epilogue`: pointwise in z, with a derivative the backward can compute from z (what
// directConv1dKernelEpilogue accepts). A check on the expression alone: it compiles nothing.
[[nodiscard]] bool batchNormKernelsTakeEpilogue(const Expression& epilogue);

// The JIT source of one of the kernels and its name: a function of the epilogue's text, the element type and the form.
[[nodiscard]] std::string batchNormEpilogueKernelSource(const DirectConv1d::Epilogue& epilogue,
                                                        DataType dtype,
                                                        BatchNormKernelForm form,
                                                        BatchNormEpilogueKernel kernel);
[[nodiscard]] std::string batchNormEpilogueKernelName(BatchNormEpilogueKernel kernel);

class BatchNormEpilogueKernels {
   public:
    // Compiles the kernels for rows of dtype in `form` on deviceNum's GPU (the backward's two only with withBackward).
    // Throws std::invalid_argument for an epilogue the kernels cannot run.
    BatchNormEpilogueKernels(const Expression& epilogue, DataType dtype, BatchNormKernelForm form, int deviceNum, bool withBackward = true);
    ~BatchNormEpilogueKernels();
    BatchNormEpilogueKernels(const BatchNormEpilogueKernels&) = delete;
    BatchNormEpilogueKernels& operator=(const BatchNormEpilogueKernels&) = delete;

    // As launchBatchNormForwardTraining, launchBatchNormForwardInference and launchBatchNormBackward
    // (BatchNormKernels.h), with the epilogue: y = epilogue(BN(x)), and dy the gradient of that y. The plan must be of
    // this object's type, form and GPU.
    void forwardTraining(const BatchNormKernelPlan& plan,
                         const Tensor& x,
                         Tensor& y,
                         const Tensor& gamma,
                         const Tensor& beta,
                         Tensor& runningMean,
                         Tensor& runningVariance,
                         Tensor& saveMean,
                         Tensor& saveInvStd,
                         double exponentialAverageFactor,
                         double epsilon,
                         const Tensor& workspace,
                         Stream stream) const;
    void forwardInference(const BatchNormKernelPlan& plan,
                          const Tensor& x,
                          Tensor& y,
                          const Tensor& gamma,
                          const Tensor& beta,
                          const Tensor& runningMean,
                          const Tensor& runningVariance,
                          double epsilon,
                          const Tensor& workspace,
                          Stream stream) const;
    // Instance or group normalization (planInstanceNormKernels, planGroupNormKernels): each sample on its own
    // statistics, which it saves ([samples, channels]); the backward is backward() on the same plan.
    void instanceNormForward(const BatchNormKernelPlan& plan,
                             const Tensor& x,
                             Tensor& y,
                             const Tensor& gamma,
                             const Tensor& beta,
                             Tensor& saveMean,
                             Tensor& saveInvStd,
                             double epsilon,
                             const Tensor& workspace,
                             Stream stream) const;
    // summed: a fused kernel has made the backward sums' partials (fusableBackwardSums).
    void backward(const BatchNormKernelPlan& plan,
                  const Tensor& x,
                  const Tensor& dy,
                  std::optional<Tensor> dx,
                  const Tensor& gamma,
                  const Tensor& beta,
                  const Tensor& saveMean,
                  const Tensor& saveInvStd,
                  Tensor& dGamma,
                  Tensor& dBeta,
                  const Tensor& workspace,
                  Stream stream,
                  bool summed = false) const;
    // The backward of a forward on the running statistics (validation, a partial training batch): dx = a * dy *
    // epilogue'(z) at the z that forward computed; the statistics are constants, and there are no parameter gradients.
    void backwardOnRunningStatistics(const BatchNormKernelPlan& plan,
                                     const Tensor& x,
                                     const Tensor& dy,
                                     Tensor& dx,
                                     const Tensor& gamma,
                                     const Tensor& beta,
                                     const Tensor& runningMean,
                                     const Tensor& runningVariance,
                                     double epsilon,
                                     const Tensor& workspace,
                                     Stream stream) const;

    // The forward's last launch by itself: y = epilogue(a * (x - mean) + beta) from the coefficients that
    // launchBatchNormStatistics, launchBatchNormSampleStatistics or launchBatchNormInferenceCoefficients left in the
    // workspace. And the same launch in the kernel stitcher's form (fusableBatchNormApply).
    void apply(const BatchNormKernelPlan& plan, const Tensor& x, Tensor& y, const Tensor& workspace, Stream stream) const;
    [[nodiscard]] FusableKernel fusableApply(const BatchNormKernelPlan& plan, const BatchNormApplyFusion& apply) const;
    // The backward's first launch in that form (fusableBatchNormBackwardSums), and its last (fusableBatchNormBackwardApply).
    [[nodiscard]] FusableKernel fusableBackwardSums(const BatchNormKernelPlan& plan, const BatchNormBackwardSumsFusion& sums) const;
    [[nodiscard]] FusableKernel fusableBackwardApply(const BatchNormKernelPlan& plan, const BatchNormBackwardApplyFusion& apply) const;

    [[nodiscard]] bool hasBackward() const { return withBackward_; }
    // The compiled kernels (registers, blocks an SM, compile time), for benchmarks and tests.
    [[nodiscard]] const DirectConv1dKernel& applyKernel() const { return apply_; }
    [[nodiscard]] const DirectConv1dKernel& backwardSumsKernel() const { return backwardSums_; }
    [[nodiscard]] const DirectConv1dKernel& backwardApplyKernel() const { return backwardApply_; }

   private:
    void requirePlan(const BatchNormKernelPlan& plan) const;
    void launchBackwardApply(const BatchNormKernelPlan& plan, const Tensor& x, const Tensor& dy, Tensor& dx, const Tensor& workspace,
                             Stream& stream) const;

    std::string epilogue_;  // its text, as the kernels take it
    DataType dtype_;
    BatchNormKernelForm form_;
    int deviceNum_;
    bool withBackward_;
    DirectConv1dKernel apply_;
    DirectConv1dKernel backwardSums_;
    DirectConv1dKernel backwardApply_;
};

}  // namespace ThorImplementation

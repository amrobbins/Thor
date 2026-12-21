#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumBackwardPlanner.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ThorImplementation {

class StampedExecutionPlan;

// The gradient of one einsum operand, stamped: the gradient contraction EinsumBackwardPlanner plans (dOutput and the
// other operands contracted to this operand's unique labels), stamped as an einsum, then, where the plan needs it, one
// post-processing plan that restores the operand's shape: keep-axis sums for labels the operand broadcast as a
// singleton, a broadcast for labels it alone held (reduced away in the forward) or held only as singletons elsewhere,
// and a scatter onto the diagonal of repeated labels.
//
// EinsumLayer stamps one per operand that wants a gradient; the Expression einsum's backward stage will too, so the
// two run the same plans.
//
// leadingBatchCapacity: the layer's implicit batch axis. When set, every tensor (dOutput, the operands, the gradient)
// carries it first and no label of the equation names it; examples are never contracted with one another. Unset, the
// equation describes the tensors as they are.
class StampedEinsumOperandBackward {
   public:
    // plan: EinsumBackwardPlanner::parseAndPlan(equation, dims), dims without the leading batch axis when there is one.
    // operands: every forward operand, in equation order (only the others are read). operandGradient: written whole.
    [[nodiscard]] static std::shared_ptr<StampedEinsumOperandBackward> stamp(const EinsumLayerBackwardPlan& plan,
                                                                             uint32_t operandIndex,
                                                                             std::optional<uint64_t> leadingBatchCapacity,
                                                                             const Tensor& outputGradient,
                                                                             const std::vector<Tensor>& operands,
                                                                             const Tensor& operandGradient,
                                                                             Stream& stream);

    void runOn(Stream& runStream) const;
    // For a stage that runs this inside a plan captured as a CUDA graph (StampedStage::privatizeScratchForGraphCapture).
    void privatizeScratchForGraphCapture() const;

    [[nodiscard]] std::shared_ptr<StampedEinsum> getContraction() const { return contraction; }
    [[nodiscard]] bool hasPostprocess() const { return postprocess != nullptr; }

    // Whether the operand's gradient needs the post-processing plan, or the contraction writes it as it is.
    [[nodiscard]] static bool needsPostprocess(const EinsumOperandBackwardPlan& gradient);

   private:
    StampedEinsumOperandBackward(std::shared_ptr<StampedEinsum> contraction, std::shared_ptr<StampedExecutionPlan> postprocess)
        : contraction(std::move(contraction)), postprocess(std::move(postprocess)) {}

    std::shared_ptr<StampedEinsum> contraction;
    std::shared_ptr<StampedExecutionPlan> postprocess;
};

}  // namespace ThorImplementation

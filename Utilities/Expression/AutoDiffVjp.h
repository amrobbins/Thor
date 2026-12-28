#pragma once

// AutoDiff's VJP rules: VjpContext, what every rule reads, and the nine op-family functions that
// buildFlatBackwardOutputsImpl's switch (AutoDiff.cpp) sends each differentiable op to. Each family function takes the
// node's index, the node, its incoming gradient and its forward dims, and adds the node's operands' gradient
// contributions to the backward graph. Internal to AutoDiff; not part of Thor's API.

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

#include "Utilities/Expression/BackwardGraphBuilder.h"

namespace ThorImplementation::autodiff_detail {

// The dtype a forward node's gradient takes: its backward output dtype, else its output dtype.
[[nodiscard]] std::optional<DataType> preferredGradValueDType(const ExprNode& forward_node);

// That of a forward value a sum gives the gradient of (a convolution's filter, a bias broadcast over the positions). A reshape,
// a squeeze or an unsqueeze declares no gradient dtype of its own, and may not say what it is stored in: over an FP16
// value it is that value's. The sum is then written in the FP32 a parameter's gradient is declared in, once, and not rounded to
// FP16 (its range lost) and cast.
[[nodiscard]] std::optional<DataType> gradValueDTypeUnderViews(const PhysicalExpression& forward_expr, uint32_t value);

// contrib, of dims contrib_dims, summed over its broadcast axes down to target_dims (cast to target_dtype if given).
[[nodiscard]] uint32_t sumToShape(BackwardGraphBuilder& builder,
                                  uint32_t contrib,
                                  const std::vector<uint64_t>& contrib_dims,
                                  const std::vector<uint64_t>& target_dims,
                                  std::optional<DataType> target_dtype = std::nullopt);

// An EMBEDDING_LOOKUP's gradient for its table, kept as the route to Thor's embedding backward (AutoDiff.h,
// EmbeddingTableGradientRoute) and not added to the table's adjoint.
struct EmbeddingLookupTableGradient {
    uint32_t table_node = UINT32_MAX;    // forward INPUT node
    uint32_t indices_node = UINT32_MAX;  // forward INPUT node
    uint32_t lookup_grad = UINT32_MAX;   // backward node: the lookup output's gradient
    std::optional<DataType> lookup_grad_dtype;  // the lookup output's gradient dtype (preferredGradValueDType)
    std::optional<uint64_t> padding_index;
};

// What every VJP rule reads: the backward graph being built, the forward graph and its dims (empty for a shape-deferred
// backward), which forward nodes lead to a requested input, and the gradient-shaping helpers the rules share.
struct VjpContext {
    BackwardGraphBuilder& builder;
    const PhysicalExpression& forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims;
    const bool has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs;
    const bool allow_shape_deferred_placeholders;
    // Where EMBEDDING_LOOKUP's rule records a table's gradient; null when the caller takes no such route.
    std::vector<EmbeddingLookupTableGradient>* const embedding_lookup_table_gradients;

    void addContributionToChild(uint32_t child_idx,
                                uint32_t contrib,
                                const std::vector<uint64_t>& contrib_dims,
                                std::optional<DataType> target_grad_dtype = std::nullopt) {
        uint32_t adjusted_contrib = contrib;
        if (has_forward_dims) {
            const std::vector<uint64_t>& child_dims = forward_node_dims.at(child_idx);
            if (!child_dims.empty()) {
                adjusted_contrib = sumToShape(builder,
                                              contrib,
                                              contrib_dims,
                                              child_dims,
                                              target_grad_dtype.has_value()
                                                  ? target_grad_dtype
                                                  : gradValueDTypeUnderViews(forward_expr, child_idx));
            }
        }
        builder.addContribution(child_idx, adjusted_contrib);
    }

    // A dedicated backward stage's route (a norm's, a direct convolution's): it writes `derivative` in the operand's
    // storage dtype, `operand_value`'s output dtype, and the gradient joins the operand's sum in its preferred gradient
    // dtype (preferredGradValueDType), cast where the two differ.
    void addRouteContribution(uint32_t child_idx,
                              uint32_t derivative,
                              const ExprNode& operand_value,
                              const std::vector<uint64_t>& dims) {
        const std::optional<DataType> preferred_dtype = preferredGradValueDType(operand_value);
        if (preferred_dtype.has_value() && preferred_dtype != operand_value.output_dtype) {
            derivative = builder.cast(derivative, preferred_dtype.value());
        }
        addContributionToChild(child_idx, derivative, dims);
    }

    // The rule of a stage whose backward needs shapes, in compileBackward's shape-deferred template (rebuilt with
    // shapes before it is planned or run). It routes grad to the children that reach a requested input, which keeps
    // the template's inputs and outputs, and makes the forward reads the real rule makes: forwardValue of
    // `forward_reads`, retainedForwardValue of `retained_reads`. Those reads are what decide whether the backward is
    // linked to the real forward (saved-forward inputs), so the template must make them too.
    void deferredShapePlaceholder(uint32_t grad,
                                  std::initializer_list<uint32_t> children,
                                  std::initializer_list<uint32_t> forward_reads,
                                  std::initializer_list<uint32_t> retained_reads = {}) {
        for (const uint32_t forward_node : forward_reads) {
            (void)builder.forwardValue(forward_node);
        }
        for (const uint32_t forward_node : retained_reads) {
            (void)builder.retainedForwardValue(forward_node);
        }
        for (const uint32_t child : children) {
            if (child != UINT32_MAX && node_reaches_requested_inputs.at(child)) {
                builder.addContribution(child, grad);
            }
        }
    }

    // Dense gradient shape expansion is a mathematical broadcast, so represent
    // it explicitly. Constant-like gradients may still fold directly to FILL;
    // that is genuine constant creation rather than arithmetic used to induce a
    // broadcast. Ragged row-wise expansion remains SEGMENTED_BROADCAST.
    uint32_t broadcastGradToDims(uint32_t grad_value,
                                 const std::vector<uint64_t>& target_dims,
                                 std::optional<DataType> as_type = std::nullopt) {
        if (!has_forward_dims || target_dims.empty()) {
            return grad_value;
        }

        double grad_constant = 0.0;
        if (builder.tryGetConstantLikeValue(grad_value, grad_constant)) {
            return builder.fill(grad_constant, target_dims, as_type);
        }

        return builder.broadcastTo(grad_value, target_dims);
    }

    uint32_t shapeGradLikeNodeOutput(uint32_t grad_value,
                                     uint32_t forward_node_idx,
                                     const std::vector<uint64_t>& forward_node_output_dims) {
        if (!has_forward_dims || forward_node_output_dims.empty()) {
            return grad_value;
        }

        double constant_value = 0.0;
        std::vector<uint64_t> constant_dims;
        if (!builder.tryGetConstantLike(grad_value, constant_value, constant_dims)) {
            // Tensor-valued upstream gradients usually already have the shape of the forward node output.
            // Only add a metadata reshape when we can prove the gradient's logical shape and it differs.
            // Blindly wrapping unknown tensor gradients is unsafe: the same runtime input can then appear
            // both through that reshape's output domain and through its natural broadcast domain in one
            // fused stage, which gives the broadcast planner incompatible logical shapes for one slot.
            const auto inferred_grad_dims = builder.tryInferKnownGradientDims(grad_value);
            if (!inferred_grad_dims.has_value() || inferred_grad_dims.value() == forward_node_output_dims) {
                return grad_value;
            }
            return builder.reshape(grad_value, forward_node_output_dims);
        }

        if (constant_dims == forward_node_output_dims) {
            return grad_value;
        }

        return builder.fill(constant_value,
                            forward_node_output_dims,
                            preferredGradValueDType(forward_expr.nodes.at(forward_node_idx)));
    }

    uint32_t shapeAttentionOutputGrad(uint32_t grad_value,
                                      uint32_t forward_node_idx,
                                      const std::vector<uint64_t>& forward_node_output_dims) {
        if (!has_forward_dims || forward_node_output_dims.empty()) {
            return grad_value;
        }

        double constant_value = 0.0;
        std::vector<uint64_t> constant_dims;
        if (!builder.tryGetConstantLike(grad_value, constant_value, constant_dims)) {
            // Non-constant upstream gradients are already tensor-valued gradients for
            // the attention output. Do not add a synthetic shape-materialization node
            // just to stamp cuDNN attention backward; that wrapper is a no-op for the
            // common training path and incorrectly hides the single-stage
            // attention-backward plan behind a synthetic fused stage.
            return grad_value;
        }

        if (constant_dims == forward_node_output_dims) {
            return grad_value;
        }

        return builder.fill(constant_value,
                            forward_node_output_dims,
                            preferredGradValueDType(forward_expr.nodes.at(forward_node_idx)));
    }
};

// The VJP families (AutoDiffVjp.cpp). Each refuses, with std::logic_error, an op outside its family.

// The gradient of an activation, for its operand, at its result, which the caller has at hand (AutoDiff.h, GradientAtResult).
void gradientAtResultVjp(VjpContext& ctx, int64_t node_idx, const GradientAtResult& at_result, uint32_t grad, const std::vector<uint64_t>& node_dims);

// The elementwise ops' gradients: arithmetic (ADD, SUB, MUL, DIV, NEG, ABS, POW, MIN, MAX), WHERE, DROPOUT, and CAST and
// the STOCHASTIC_ROUND_* conversions (straight through).
// Rounding, comparison and logical ops, and the MIN/MAX gradient masks, have no gradient and are refused.
void elementwiseVjp(VjpContext& ctx,
                    int64_t node_idx,
                    const ExprNode& node,
                    uint32_t grad,
                    const std::vector<uint64_t>& node_dims);

// The unary math ops' gradients: trigonometric and hyperbolic, the error functions, the gamma functions, exponentials,
// logarithms, SQRT, TANH, NORMCDF and SIGMOID, each the incoming gradient times the op's derivative. DIGAMMA is
// refused (its derivative, trigamma, isn't an op).
void unaryMathVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims);

// The shape ops' gradients: TRANSPOSE transposes the gradient back; RESHAPE, UNSQUEEZE and SQUEEZE give it the input's
// dims back; STRIDED_VIEW scatters it into the source (dense or ragged); BROADCAST_TO sums it back to the input's dims.
// STRIDED_VIEW_BACKWARD reads the gradient back through its view. EMBEDDING_LOOKUP's gradient for its table is
// row-sparse: it is recorded as the route to the embedding backward (ctx.embedding_lookup_table_gradients) and refused
// by name without one; the indices have no gradient. TAKE_ALONG_AXIS's gradient for its source is
// TAKE_ALONG_AXIS_BACKWARD of the incoming gradient and the forward's indices (dense only; a ragged one is refused by
// name); the indices have none. TAKE_ALONG_AXIS_BACKWARD's own gradient (a second derivative) is refused by name.
// POOL's gradient for its input is POOL_BACKWARD of the incoming gradient and, for a maximum, what tells where each
// one is: the places its forward kept beside its output where windows share positions (a Preactivation requirement on
// the node), else the forward's input. UPSAMPLE's is a sum where it only repeats its input, else UPSAMPLE_BACKWARD.
// POOL_BACKWARD's and UPSAMPLE_BACKWARD's own gradients are refused by name.
void shapeVjp(VjpContext& ctx, int64_t node_idx, const ExprNode& node, uint32_t grad, const std::vector<uint64_t>& node_dims);

// The reductions' gradients: the incoming gradient, unsqueezed back over any squeezed axes and broadcast to the input's
// dims, times each reduction's local derivative. REDUCE_MIN and REDUCE_MAX route it to the forward's winners
// (REDUCE_MIN/MAX_BACKWARD). ARGMIN and ARGMAX have no gradient and are refused, and so is a second order through
// REDUCE_MIN/MAX_BACKWARD.
void reductionVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims);

// The normalization ops' gradients. ROPE rotates the gradient back (the inverse rotation). SOFTMAX builds its gradient
// from the forward output (dense, plain or log) or through RAGGED_SOFTMAX_BACKWARD (ragged). RMSNORM and LAYERNORM go
// through their backward ops. Those backward ops have no second-order rule and are refused.
void normalizationVjp(VjpContext& ctx,
                      int64_t node_idx,
                      const ExprNode& node,
                      uint32_t grad,
                      const std::vector<uint64_t>& node_dims);

// The matmul and convolution ops' gradients: MATMUL and GEMM (dense, packed-row and column-grouped, with their fused
// epilogues), CONV2D/3D through their backward-data and backward-filter ops, and DIRECT_CONV1D through its own
// backward ops. Those backward ops, and the CONV2D/3D backward-data and backward-filter ops, have no second-order rule
// and are refused.
void matmulConvolutionVjp(VjpContext& ctx,
                          int64_t node_idx,
                          const ExprNode& node,
                          uint32_t grad,
                          const std::vector<uint64_t>& node_dims);

// Attention's gradients: dQ, dK, dV and, with a score bias, dBias, each an ATTENTION_BACKWARD_* op. FP8 attention, and
// paged-KV attention unless the experimental cuDNN support-surface probe is on, are forward-only: refused when a
// gradient would flow through them. The backward ops have no second-order rule and are refused.
void attentionVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims);

// The ragged and scan ops' gradients: RAGGED_VALUEWISE_EXTENT re-wraps the gradient in the row partition;
// SEGMENTED_REDUCE_SUM/MEAN broadcast it back over each segment (MEAN divided by the segment's length) and
// SEGMENTED_BROADCAST sums it back per segment; SEGMENTED_REDUCE_MIN/MAX route it to the forward's winners; SCAN and
// SEGMENTED_SCAN take the reverse sum scan, or for min/max scans route it to the running winners. The segmented reduce
// and the scan min/max backward ops have no second-order rule and are refused.
void segmentedVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims);

// A CudaKernelExpression output's gradient: its registered backward kernel, fed the upstream gradient and the forward
// values it names, whose outputs must have the matching forward inputs' shapes.
void cudaKernelVjp(VjpContext& ctx,
                   int64_t node_idx,
                   const ExprNode& node,
                   uint32_t grad,
                   const std::vector<uint64_t>& node_dims);

// An EINSUM's gradient: an EINSUM_BACKWARD for each operand that reaches a requested input, whose stage runs the Einsum
// layer's backward for that operand (StampedEinsumOperandBackward), from the upstream gradient and the forward's
// operands. An EINSUM_BACKWARD's own gradient (second order) is refused.
void einsumVjp(VjpContext& ctx,
               int64_t node_idx,
               const ExprNode& node,
               uint32_t grad,
               const std::vector<uint64_t>& node_dims);

}  // namespace ThorImplementation::autodiff_detail

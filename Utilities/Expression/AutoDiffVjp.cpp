#include "Utilities/Expression/AutoDiffVjp.h"

#include "Utilities/Expression/BackwardGraphBuilder.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/DirectConvNdStage.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <optional>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/GeneralFormLowering.h"
#include "Utilities/Expression/StampedEquation.h"

namespace ThorImplementation::autodiff_detail {

std::optional<DataType> preferredGradValueDType(const ExprNode& forward_node) {
    if (forward_node.backward_output_dtype.has_value()) {
        return forward_node.backward_output_dtype;
    }
    if (forward_node.output_dtype.has_value()) {
        return forward_node.output_dtype;
    }
    return std::nullopt;
}

std::optional<DataType> gradValueDTypeUnderViews(const PhysicalExpression& forward_expr, uint32_t value) {
    const std::optional<DataType> dtype = preferredGradValueDType(forward_expr.nodes.at(value));
    if (dtype.has_value() && dtype != DataType::FP16) return dtype;
    const auto isView = [](ExprOp op) { return op == ExprOp::RESHAPE || op == ExprOp::UNSQUEEZE || op == ExprOp::SQUEEZE; };
    while (isView(forward_expr.nodes.at(value).op)) value = forward_expr.nodes.at(value).lhs;
    const ExprNode& viewed = forward_expr.nodes.at(value);
    return viewed.output_dtype == DataType::FP16 ? preferredGradValueDType(viewed) : dtype;
}

namespace {

// The compute dtype of a convolution's filter gradient: the convolution's, but that no compute dtype narrower than FP32 writes FP32.
std::optional<DataType> filterGradComputeDType(const ExprNode& convolution, std::optional<DataType> gradient_dtype) {
    return convolution.compute_dtype == DataType::FP16 && gradient_dtype == DataType::FP32 ? DataType::FP32 : convolution.compute_dtype;
}

// The dtype a direct convolution's backward stage writes a route in: x's own of dX, and of a parameter its gradient's, which the
// stage's sums, FP32, are rounded to once.
std::optional<DataType> directConvolutionRouteDType(ExprOp route, const ExprNode& operand_value) {
    const bool input_gradient = route == ExprOp::DIRECT_CONVND_BACKWARD_X || route == ExprOp::DIRECT_CONV1D_BACKWARD_X;
    return input_gradient ? operand_value.output_dtype : preferredGradValueDType(operand_value);
}

std::optional<DataType> matmulLowPrecisionOperandDType(const PhysicalExpression& forward_expr,
                                                        const ExprNode& matmul_node) {
    if (matmul_node.op != ExprOp::MATMUL && matmul_node.op != ExprOp::GEMM) {
        throw std::invalid_argument("matmulLowPrecisionOperandDType requires a MATMUL or GEMM node.");
    }
    if (matmul_node.lhs >= forward_expr.nodes.size() || matmul_node.rhs >= forward_expr.nodes.size()) {
        throw std::runtime_error("Matmul autodiff encountered an invalid matrix operand node index.");
    }

    const std::optional<DataType> lhs_dtype = materializedValueStorageDType(forward_expr, matmul_node.lhs);
    const std::optional<DataType> rhs_dtype = materializedValueStorageDType(forward_expr, matmul_node.rhs);
    if (!lhs_dtype.has_value() || !rhs_dtype.has_value() || lhs_dtype.value() != rhs_dtype.value()) {
        return std::nullopt;
    }
    if (lhs_dtype.value() != DataType::BF16 && lhs_dtype.value() != DataType::FP16) {
        return std::nullopt;
    }
    return lhs_dtype.value();
}

std::vector<uint64_t> rawBatchedMatmulOperandGradientDims(const std::vector<uint64_t>& output_dims,
                                                          const std::vector<uint64_t>& operand_dims) {
    if (output_dims.size() < 2 || operand_dims.size() < 2) {
        throw std::runtime_error("Autodiff batched matmul operand-gradient shape inference requires rank >= 2 tensors.");
    }

    std::vector<uint64_t> grad_dims(output_dims.begin(), output_dims.end() - 2);
    grad_dims.push_back(operand_dims[operand_dims.size() - 2]);
    grad_dims.push_back(operand_dims.back());
    return grad_dims;
}

}  // namespace

uint32_t sumToShape(BackwardGraphBuilder& builder,
                    uint32_t contrib,
                    const std::vector<uint64_t>& contrib_dims,
                    const std::vector<uint64_t>& target_dims,
                    std::optional<DataType> target_dtype) {
    if (contrib_dims == target_dims) {
        return contrib;
    }

    if (contrib_dims.empty() || target_dims.empty()) {
        throw std::runtime_error("Phase-1 autodiff broadcast backward requires tensor-valued shapes.");
    }

    if (contrib_dims.size() < target_dims.size()) {
        throw std::runtime_error("Autodiff cannot sum a contribution to a higher-rank target shape.");
    }

    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> squeeze_axes;

    int64_t contrib_axis = static_cast<int64_t>(contrib_dims.size()) - 1;
    int64_t target_axis = static_cast<int64_t>(target_dims.size()) - 1;

    while (contrib_axis >= 0 && target_axis >= 0) {
        const uint64_t contrib_dim = contrib_dims[static_cast<size_t>(contrib_axis)];
        const uint64_t target_dim = target_dims[static_cast<size_t>(target_axis)];

        if (contrib_dim == target_dim) {
            --contrib_axis;
            --target_axis;
            continue;
        }

        if (contrib_dim == 1) {
            reduction_axes.push_back(static_cast<uint64_t>(contrib_axis));
            squeeze_axes.push_back(static_cast<uint64_t>(contrib_axis));
            --contrib_axis;
            continue;
        }

        if (target_dim == 1) {
            reduction_axes.push_back(static_cast<uint64_t>(contrib_axis));
            --contrib_axis;
            --target_axis;
            continue;
        }

        throw std::runtime_error("Autodiff broadcast backward found incompatible target shape while summing to input shape.");
    }

    while (contrib_axis >= 0) {
        reduction_axes.push_back(static_cast<uint64_t>(contrib_axis));
        squeeze_axes.push_back(static_cast<uint64_t>(contrib_axis));
        --contrib_axis;
    }

    if (target_axis >= 0) {
        auto formatDims = [](const std::vector<uint64_t>& dims) {
            std::ostringstream oss;
            oss << "[";
            for (size_t i = 0; i < dims.size(); ++i) {
                if (i > 0) {
                    oss << ", ";
                }
                oss << dims[i];
            }
            oss << "]";
            return oss.str();
        };

        auto formatAxes = [](const std::vector<uint64_t>& axes) {
            std::ostringstream oss;
            oss << "[";
            for (size_t i = 0; i < axes.size(); ++i) {
                if (i > 0) {
                    oss << ", ";
                }
                oss << axes[i];
            }
            oss << "]";
            return oss.str();
        };

        throw std::runtime_error(
            "Autodiff could not match all target axes while summing to input shape. "
            "contribution shape = " +
            formatDims(contrib_dims) + ", target shape = " + formatDims(target_dims) + ", reduction_axes = " + formatAxes(reduction_axes) +
            ", squeeze_axes = " + formatAxes(squeeze_axes) + ".");
    }

    if (reduction_axes.empty()) {
        return contrib;
    }

    std::sort(reduction_axes.begin(), reduction_axes.end());
    std::sort(squeeze_axes.begin(), squeeze_axes.end());

    bool has_numeric_reduction = false;
    for (uint64_t axis : reduction_axes) {
        if (axis >= contrib_dims.size()) {
            throw std::runtime_error("Autodiff sumToShape produced reduction axis out of range.");
        }
        if (contrib_dims[axis] != 1) {
            has_numeric_reduction = true;
            break;
        }
    }

    if (!has_numeric_reduction) {
        return builder.squeeze(contrib, squeeze_axes);
    }

    // A broadcast gradient that still carries a ragged runtime extent must never
    // reduce the packed-capacity axis as an ordinary dense axis: doing so would
    // include storage-only rows beyond offsets[-1].  Consume that axis through a
    // segmented sum first, which produces one dense value per ragged segment, then
    // apply the ordinary dense reduction over the segment axis (and any other
    // broadcasted axes).  This is algebraically the same sum over logical packed
    // values while keeping unused capacity out of parameter/input gradients.
    const std::optional<RaggedGradientExtent> ragged_extent = builder.tryGetFrontierRaggedExtent(contrib);
    if (ragged_extent.has_value() &&
        std::find(reduction_axes.begin(), reduction_axes.end(), 0) != reduction_axes.end()) {
        if (contrib_dims.empty() || contrib_dims.front() != ragged_extent->maxActiveValues) {
            throw std::runtime_error(
                "Autodiff ragged broadcast backward requires packed capacity as contribution dimension zero.");
        }

        uint64_t elements_per_value = 1;
        for (size_t axis = 1; axis < contrib_dims.size(); ++axis) {
            elements_per_value *= contrib_dims[axis];
        }
        if (elements_per_value != ragged_extent->elementsPerValue) {
            throw std::runtime_error(
                "Autodiff ragged broadcast backward contribution width does not match its runtime extent.");
        }

        const uint32_t per_segment = builder.segmentedReduce(contrib,
                                                             ragged_extent->offsetsNode,
                                                             ExprOp::SEGMENTED_REDUCE_SUM,
                                                             ragged_extent->batchSize,
                                                             ragged_extent->maxActiveValues,
                                                             ragged_extent->elementsPerValue);
        return builder.reduction(ExprOp::REDUCE_SUM,
                                 per_segment,
                                 reduction_axes,
                                 squeeze_axes,
                                 std::nullopt,
                                 target_dtype);
    }

    double contrib_constant = 0.0;
    if (builder.tryGetConstantLikeValue(contrib, contrib_constant)) {
        double reduction_scale = 1.0;
        for (uint64_t axis : reduction_axes) {
            if (axis >= contrib_dims.size()) {
                throw std::runtime_error("Autodiff sumToShape produced reduction axis out of range.");
            }
            reduction_scale *= static_cast<double>(contrib_dims[axis]);
        }
        return builder.fill(contrib_constant * reduction_scale, target_dims, target_dtype);
    }

    return builder.reduction(ExprOp::REDUCE_SUM, contrib, reduction_axes, squeeze_axes, std::nullopt, target_dtype);
}

namespace {

uint64_t reductionElementCount(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& reduction_axes) {
    if (input_dims.empty()) {
        throw std::runtime_error("Phase-1 autodiff reduce_mean backward requires tensor-valued input shapes.");
    }

    uint64_t count = 1;
    if (reduction_axes.empty()) {
        for (uint64_t dim : input_dims) {
            count *= dim;
        }
        return count;
    }

    for (uint64_t axis : reduction_axes) {
        if (axis >= input_dims.size()) {
            throw std::runtime_error("Phase-1 autodiff reduce_mean backward saw reduction axis out of range.");
        }
        count *= input_dims[axis];
    }
    return count;
}

}  // namespace

static std::optional<std::vector<uint64_t>> inferPackedDenseSourceDimsForStridedViewBackward(const ExprNode& node) {
    const std::vector<uint64_t>& dims = node.view_dims;
    const std::vector<uint64_t>& strides = node.view_strides;
    if (dims.empty() || dims.size() != strides.size()) {
        return std::nullopt;
    }
    for (uint64_t dim : dims) {
        if (dim == 0) {
            return std::nullopt;
        }
    }
    for (uint64_t stride : strides) {
        if (stride == 0) {
            return std::nullopt;
        }
    }

    // A full strided permutation of a packed dense source is unambiguous even
    // without separately supplied forward dimensions. Reconstruct the source
    // logical dimensions by walking axes in packed-storage order. This is the
    // shape-free case used by trailing transpose, e.g.
    //   view dims    [9, 2, 4, 3]
    //   view strides [24, 12, 1, 4]
    // which uniquely reconstructs source dims [9, 2, 3, 4].
    // Require offset zero and exactly packed storage strides so slices/gapped
    // aliases continue through the more specialized inference paths below.
    if (node.view_element_offset == 0 && dims.size() >= 2) {
        std::vector<size_t> axes_by_stride(dims.size());
        for (size_t axis = 0; axis < axes_by_stride.size(); ++axis) axes_by_stride[axis] = axis;
        std::sort(axes_by_stride.begin(), axes_by_stride.end(), [&](size_t lhs, size_t rhs) {
            if (strides[lhs] != strides[rhs]) {
                return strides[lhs] < strides[rhs];
            }
            const bool lhs_is_unit = dims[lhs] == 1;
            const bool rhs_is_unit = dims[rhs] == 1;
            if (lhs_is_unit != rhs_is_unit) return lhs_is_unit;
            return lhs < rhs;
        });

        uint64_t expected_stride = 1;
        bool packed_permutation = true;
        for (size_t axis : axes_by_stride) {
            if (strides[axis] != expected_stride) {
                packed_permutation = false;
                break;
            }
            if (expected_stride > std::numeric_limits<uint64_t>::max() / dims[axis]) {
                packed_permutation = false;
                break;
            }
            expected_stride *= dims[axis];
        }
        if (packed_permutation) {
            std::vector<uint64_t> source_dims;
            source_dims.reserve(dims.size());
            for (auto it = axes_by_stride.rbegin(); it != axes_by_stride.rend(); ++it) {
                source_dims.push_back(dims[*it]);
            }
            return source_dims;
        }
    }

    // Common column views over a dense 2-D parent are expressed as a 1-D view
    // with a row stride and an in-row offset, for example source [N, 4] and
    // view x[:, 1]: dims=[N], strides=[4], offset=1. Without runtime forward
    // shape information, infer the minimal dense 2-D parent that can represent
    // this alias. This keeps ordinary column-slice backward graphs shape-safe
    // while still rejecting ambiguous/non-packed aliases below.
    if (dims.size() == 1) {
        const uint64_t row_width = strides[0];
        if (node.view_element_offset >= row_width) {
            return std::nullopt;
        }
        return std::vector<uint64_t>{dims[0], row_width};
    }

    // Column-slice views are often expressed as a higher-rank logical view over a
    // dense 2-D parent [outer, inner], where some prefix axes collapse into
    // `outer`, and the remaining suffix axes address a dense slice within each
    // row of width `inner`.  Example: a [B, S, H, D] view of columns
    // [start, start + H*D) of a [B*S, W] parent:
    //   dims    = [B, S, H, D]
    //   strides = [S*W, W, D, 1]
    //   offset  = start
    // which infers source dims [B*S, W].
    for (size_t collapsed_last_axis = 0; collapsed_last_axis + 1 < dims.size(); ++collapsed_last_axis) {
        bool ok = true;

        uint64_t expected_suffix_stride = 1;
        for (size_t axis = dims.size(); axis-- > collapsed_last_axis + 1;) {
            if (strides[axis] != expected_suffix_stride) {
                ok = false;
                break;
            }
            expected_suffix_stride *= dims[axis];
        }
        if (!ok) {
            continue;
        }

        uint64_t expected_prefix_stride = strides[collapsed_last_axis];
        for (size_t axis = collapsed_last_axis; axis-- > 0;) {
            expected_prefix_stride *= dims[axis + 1];
            if (strides[axis] != expected_prefix_stride) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        const uint64_t inner_width = strides[collapsed_last_axis];
        uint64_t suffix_span = 1;
        for (size_t axis = collapsed_last_axis + 1; axis < dims.size(); ++axis) {
            suffix_span += (dims[axis] - 1) * strides[axis];
        }
        if (node.view_element_offset >= inner_width || node.view_element_offset + suffix_span > inner_width) {
            continue;
        }

        uint64_t outer = 1;
        for (size_t axis = 0; axis <= collapsed_last_axis; ++axis) {
            outer *= dims[axis];
        }
        return std::vector<uint64_t>{outer, inner_width};
    }

    return std::nullopt;
}

void elementwiseVjp(VjpContext& ctx,
                    int64_t node_idx,
                    const ExprNode& node,
                    uint32_t grad,
                    const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    const bool allow_shape_deferred_placeholders = ctx.allow_shape_deferred_placeholders;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };

    switch (node.op) {
        case ExprOp::ADD:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                addContributionToChild(node.lhs, grad, node_dims);
            }
            if (node_reaches_requested_inputs.at(node.rhs)) {
                addContributionToChild(node.rhs, grad, node_dims);
            }
            break;

        case ExprOp::SUB:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                addContributionToChild(node.lhs, grad, node_dims);
            }
            if (node_reaches_requested_inputs.at(node.rhs)) {
                addContributionToChild(node.rhs, builder.neg(grad), node_dims);
            }
            break;

        case ExprOp::MUL: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t rhs = builder.forwardValue(node.rhs);
                addContributionToChild(node.lhs, builder.mul(grad, rhs), node_dims);
            }
            if (node_reaches_requested_inputs.at(node.rhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                addContributionToChild(node.rhs, builder.mul(grad, lhs), node_dims);
            }
            break;
        }

        case ExprOp::DIV: {
            // d(a / b) / da = 1 / b and d(a / b) / db = -a / b^2 = -(1 / b) (a / b): the upstream gradient over b serves
            // both, and b's term multiplies it by the quotient itself. One division instead of two (and no b^2, which
            // overflows and underflows long before b does); a loss with many quotients (BoxIoU's CIoU has eight)
            // spends most of its arithmetic in divisions.
            const bool to_lhs = node_reaches_requested_inputs.at(node.lhs);
            const bool to_rhs = node_reaches_requested_inputs.at(node.rhs);
            if (!to_lhs && !to_rhs) {
                break;
            }
            const uint32_t rhs = builder.forwardValue(node.rhs);
            const uint32_t grad_over_rhs = builder.div(grad, rhs);
            if (to_lhs) {
                addContributionToChild(node.lhs, grad_over_rhs, node_dims);
            }
            if (to_rhs) {
                const uint32_t quotient = builder.forwardValue(static_cast<uint32_t>(node_idx));
                addContributionToChild(node.rhs, builder.neg(builder.mul(grad_over_rhs, quotient)), node_dims);
            }
            break;
        }

        case ExprOp::NEG:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                addContributionToChild(node.lhs, builder.neg(grad), node_dims);
            }
            break;

        case ExprOp::ABS: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t neg_lhs = builder.neg(lhs);

                // sign(lhs) with safe 0 handling:
                //   x > 0  ->  1
                //   x < 0  -> -1
                //   x == 0 ->  0
                const uint32_t sign_lhs = builder.sub(builder.binary(ExprOp::MAX_GRAD_LEFT, lhs, neg_lhs),
                                                      builder.binary(ExprOp::MAX_GRAD_RIGHT, lhs, neg_lhs));

                const uint32_t scaled = builder.mul(grad, sign_lhs);
                addContributionToChild(node.lhs, scaled, node_dims);
            }
            break;
        }

        case ExprOp::DROPOUT: {
            // d dropout(x) / dx is the same mask and scale: the incoming gradient dropped where x was.
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t seed = builder.forwardValue(node.rhs);
                const uint32_t sequence = builder.forwardValue(node.aux);
                addContributionToChild(node.lhs, builder.dropout(grad, seed, sequence, node.scalar_fp), node_dims);
            }
            break;
        }

        case ExprOp::SCALE_GRADIENT: {
            // The forward is the value itself; its gradient is the incoming gradient times the scale. The scale is a
            // Control operand: it gets no gradient.
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t scale = builder.forwardValue(node.rhs);
                addContributionToChild(node.lhs, builder.mul(grad, scale), node_dims);
            }
            break;
        }

        case ExprOp::WHERE: {
            const uint32_t cond = builder.forwardValue(node.lhs);
            const uint32_t zero = builder.scalar(0.0);
            if (node_reaches_requested_inputs.at(node.rhs)) {
                const uint32_t true_contrib = builder.where(cond, grad, zero);
                addContributionToChild(node.rhs, true_contrib, node_dims);
            }
            if (node_reaches_requested_inputs.at(node.aux)) {
                const uint32_t false_contrib = builder.where(cond, zero, grad);
                addContributionToChild(node.aux, false_contrib, node_dims);
            }
            break;
        }

        case ExprOp::CEIL:
        case ExprOp::FLOOR:
        case ExprOp::ROUND:
        case ExprOp::TRUNC:
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR:
        case ExprOp::LOGICAL_NOT:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
            throw std::runtime_error("Thor expressions autodiff does not support backward for op " + opName(node.op) + ".");

        case ExprOp::CAST:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::FP8_QUANTIZE_BLOCKS: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                // Type conversion is straight through: the incoming gradient is converted back
                // into the source tensor dtype.  The TypeConverter layer is this CAST, so
                // graph-level type conversion uses the normal Expression/autodiff engine.
                // A stochastic round is a conversion too (its seed, rhs, is not differentiable), and so is a block
                // quantization (the straight-through estimator every FP8 training recipe uses).
                const ExprNode& lhs_node = forward_expr.nodes.at(node.lhs);
                const std::optional<DataType> source_dtype = preferredGradValueDType(lhs_node);
                if (!source_dtype.has_value()) {
                    if (allow_shape_deferred_placeholders) {
                        // FusedEquation::compileBackward builds an initial backward template before
                        // runtime forward-input dtypes are known.  That template is rebuilt from a
                        // dtype-resolved forward graph during stamp-time specialization, at which
                        // point the real cast-back to the source gradient dtype is inserted.  Keep
                        // the deferred template buildable without guessing a dtype here.
                        addContributionToChild(node.lhs, grad, node_dims);
                        break;
                    }
                    throw std::runtime_error(opName(node.op) +
                                             " autodiff requires the source value dtype to be resolved before building backward "
                                             "outputs.");
                }
                addContributionToChild(node.lhs, builder.cast(grad, source_dtype.value()), node_dims);
            }
            break;
        }

        case ExprOp::POW: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t rhs = builder.forwardValue(node.rhs);
                const uint32_t rhs_minus_one = builder.sub(rhs, builder.scalar(1.0));
                const uint32_t lhs_pow_rhs_minus_one = builder.binary(ExprOp::POW, lhs, rhs_minus_one);
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(rhs, lhs_pow_rhs_minus_one)), node_dims);
            }
            if (node_reaches_requested_inputs.at(node.rhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                addContributionToChild(node.rhs, builder.mul(grad, builder.mul(out, builder.unary(ExprOp::LN, lhs))), node_dims);
            }
            break;
        }

        // A tie splits the gradient between the operands (MIN/MAX_GRAD_*: 1/2 each), which keeps compositions whose kinks
        // cancel exact (softplus's max(x, 0) + log1p(exp(-|x|)) has the derivative 1/2 at 0). A node marked
        // tie_passes_no_gradient (ReLU's, ReLU6's, hard tanh's) gives neither operand anything at the tie: floor takes the
        // mask's 1/2 to 0 and keeps 1 and 0, in the ops every emitter form has. Where the caller has such a node's result at
        // hand, gradientAtResultVjp takes the masks there instead.
        case ExprOp::MIN:
        case ExprOp::MAX: {
            const bool is_max = node.op == ExprOp::MAX;
            const uint32_t lhs = builder.forwardValue(node.lhs);
            const uint32_t rhs = builder.forwardValue(node.rhs);
            auto contribute = [&](uint32_t child, ExprOp mask_op) {
                if (!node_reaches_requested_inputs.at(child)) {
                    return;
                }
                uint32_t mask = builder.binary(mask_op, lhs, rhs);
                if (node.tie_passes_no_gradient) {
                    mask = builder.unary(ExprOp::FLOOR, mask);
                }
                addContributionToChild(child, builder.mul(grad, mask), node_dims);
            };
            contribute(node.lhs, is_max ? ExprOp::MAX_GRAD_LEFT : ExprOp::MIN_GRAD_LEFT);
            contribute(node.rhs, is_max ? ExprOp::MAX_GRAD_RIGHT : ExprOp::MIN_GRAD_RIGHT);
            break;
        }

        default:
            throw std::logic_error("elementwiseVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void gradientAtResultVjp(VjpContext& ctx, int64_t node_idx, const GradientAtResult& at_result, uint32_t grad, const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const uint32_t y = builder.forwardValue(static_cast<uint32_t>(node_idx));
    if (const auto* bounded = std::get_if<GradientAtResult::Bounded>(&at_result.derivative)) {
        // The rules of MIN and MAX with tie_passes_no_gradient (elementwiseVjp), at y.
        const auto within = [&](ExprOp mask, double bound) {
            grad = builder.mul(grad, builder.unary(ExprOp::FLOOR, builder.binary(mask, y, builder.scalar(bound))));
        };
        if (bounded->upper.has_value()) within(ExprOp::MIN_GRAD_LEFT, *bounded->upper);
        if (bounded->lower.has_value()) within(ExprOp::MAX_GRAD_LEFT, *bounded->lower);
    } else {
        const auto& exponential = std::get<GradientAtResult::Exponential>(at_result.derivative);
        // slope where y > 0, else y + alpha, without a comparison: a BOOLEAN value would keep the emitter from its forms for
        // stages of one dtype.
        const uint32_t zero = builder.scalar(0.0);
        uint32_t derivative = builder.add(builder.binary(ExprOp::MIN, y, zero), builder.scalar(exponential.alpha));
        if (exponential.slope != exponential.alpha) {
            const uint32_t positive = builder.unary(ExprOp::FLOOR, builder.binary(ExprOp::MAX_GRAD_LEFT, y, zero));
            derivative = builder.add(derivative, builder.mul(positive, builder.scalar(exponential.slope - exponential.alpha)));
        }
        grad = builder.mul(grad, derivative);
    }
    ctx.addContributionToChild(at_result.operand, grad, node_dims);
}

void unaryMathVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };

    switch (node.op) {
        case ExprOp::SIN: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                addContributionToChild(node.lhs, builder.mul(grad, builder.cos(lhs)), node_dims);
            }
            break;
        }

        case ExprOp::COS: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                addContributionToChild(node.lhs, builder.mul(builder.neg(grad), builder.sin(lhs)), node_dims);
            }
            break;
        }

        case ExprOp::TAN: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t one_plus_out_squared = builder.add(builder.scalar(1.0), builder.mul(out, out));
                addContributionToChild(node.lhs, builder.mul(grad, one_plus_out_squared), node_dims);
            }
            break;
        }

        case ExprOp::ASIN: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t one_minus_lhs_squared = builder.sub(builder.scalar(1.0), builder.mul(lhs, lhs));
                addContributionToChild(node.lhs, builder.div(grad, builder.sqrt(one_minus_lhs_squared)), node_dims);
            }
            break;
        }

        case ExprOp::ACOS: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t one_minus_lhs_squared = builder.sub(builder.scalar(1.0), builder.mul(lhs, lhs));
                addContributionToChild(node.lhs, builder.div(builder.neg(grad), builder.sqrt(one_minus_lhs_squared)), node_dims);
            }
            break;
        }

        case ExprOp::ATAN: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t one_plus_lhs_squared = builder.add(builder.scalar(1.0), builder.mul(lhs, lhs));
                addContributionToChild(node.lhs, builder.div(grad, one_plus_lhs_squared), node_dims);
            }
            break;
        }

        case ExprOp::SINH: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                addContributionToChild(node.lhs, builder.mul(grad, builder.cosh(lhs)), node_dims);
            }
            break;
        }

        case ExprOp::COSH: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                addContributionToChild(node.lhs, builder.mul(grad, builder.sinh(lhs)), node_dims);
            }
            break;
        }

        case ExprOp::ASINH: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t denom = builder.sqrt(builder.add(builder.mul(lhs, lhs), builder.scalar(1.0)));
                addContributionToChild(node.lhs, builder.div(grad, denom), node_dims);
            }
            break;
        }

        case ExprOp::ACOSH: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t denom = builder.mul(builder.sqrt(builder.sub(lhs, builder.scalar(1.0))),
                                                   builder.sqrt(builder.add(lhs, builder.scalar(1.0))));
                addContributionToChild(node.lhs, builder.div(grad, denom), node_dims);
            }
            break;
        }

        case ExprOp::ATANH: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t denom = builder.sub(builder.scalar(1.0), builder.mul(lhs, lhs));
                addContributionToChild(node.lhs, builder.div(grad, denom), node_dims);
            }
            break;
        }

        case ExprOp::ERF: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t lhs_squared = builder.mul(lhs, lhs);
                const uint32_t scale = builder.scalar(1.1283791670955126);  // 2 / sqrt(pi)
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(scale, builder.exp(builder.neg(lhs_squared)))), node_dims);
            }
            break;
        }

        case ExprOp::ERFC: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t lhs_squared = builder.mul(lhs, lhs);
                const uint32_t scale = builder.scalar(-1.1283791670955126);  // -2 / sqrt(pi)
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(scale, builder.exp(builder.neg(lhs_squared)))), node_dims);
            }
            break;
        }

        case ExprOp::ERFCX: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t two_x_erfcx = builder.mul(builder.scalar(2.0), builder.mul(lhs, out));
                const uint32_t two_over_sqrt_pi = builder.scalar(1.1283791670955126);
                addContributionToChild(node.lhs, builder.mul(grad, builder.sub(two_x_erfcx, two_over_sqrt_pi)), node_dims);
            }
            break;
        }

        case ExprOp::ERFINV: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t scale = builder.scalar(0.8862269254527580);  // sqrt(pi) / 2
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(scale, builder.exp(builder.mul(out, out)))), node_dims);
            }
            break;
        }

        case ExprOp::ERFCINV: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t scale = builder.scalar(-0.8862269254527580);  // -sqrt(pi) / 2
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(scale, builder.exp(builder.mul(out, out)))), node_dims);
            }
            break;
        }

        case ExprOp::TGAMMA: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(out, builder.digamma(lhs))), node_dims);
            }
            break;
        }

        case ExprOp::LGAMMA: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                addContributionToChild(node.lhs, builder.mul(grad, builder.digamma(lhs)), node_dims);
            }
            break;
        }

        case ExprOp::DIGAMMA:
            throw std::runtime_error("Thor expressions autodiff does not support backward for digamma yet; digamma backward requires trigamma.");

        case ExprOp::EXP: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                addContributionToChild(node.lhs, builder.mul(grad, out), node_dims);
            }
            break;
        }

        case ExprOp::EXPM1: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                // d/dx expm1(x) = exp(x) = expm1(x) + 1. Consume the
                // real forward output instead of launching another EXP in
                // backward merely to reconstruct the derivative factor.
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t exp_x = builder.add(out, builder.scalar(1.0));
                addContributionToChild(node.lhs, builder.mul(grad, exp_x), node_dims);
            }
            break;
        }

        case ExprOp::EXP2: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t scale = builder.scalar(std::log(2.0));
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(out, scale)), node_dims);
            }
            break;
        }

        case ExprOp::EXP10: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t scale = builder.scalar(std::log(10.0));
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(out, scale)), node_dims);
            }
            break;
        }

        case ExprOp::LN: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                addContributionToChild(node.lhs, builder.div(grad, lhs), node_dims);
            }
            break;
        }

        case ExprOp::LOG1P: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t denom = builder.add(builder.scalar(1.0), lhs);
                addContributionToChild(node.lhs, builder.div(grad, denom), node_dims);
            }
            break;
        }

        case ExprOp::LOG2: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t denom = builder.mul(lhs, builder.scalar(std::log(2.0)));
                addContributionToChild(node.lhs, builder.div(grad, denom), node_dims);
            }
            break;
        }

        case ExprOp::LOG10: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t denom = builder.mul(lhs, builder.scalar(std::log(10.0)));
                addContributionToChild(node.lhs, builder.div(grad, denom), node_dims);
            }
            break;
        }

        case ExprOp::SQRT: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t denom = builder.mul(builder.scalar(2.0), out);
                addContributionToChild(node.lhs, builder.div(grad, denom), node_dims);
            }
            break;
        }

        case ExprOp::TANH: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t one = builder.scalar(1.0);
                const uint32_t one_minus_out_squared = builder.sub(one, builder.mul(out, out));
                addContributionToChild(node.lhs, builder.mul(grad, one_minus_out_squared), node_dims);
            }
            break;
        }

        case ExprOp::SIGMOID: {
            // s (1 - s), from the forward's value, as TANH's: a backward given the value (a convolution that stores it)
            // takes the derivative from it, and one that recomputes it computes one logistic for both.
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t one_minus_out = builder.sub(builder.scalar(1.0), out);
                addContributionToChild(node.lhs, builder.mul(grad, builder.mul(out, one_minus_out)), node_dims);
            }
            break;
        }

        case ExprOp::NORMCDF: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t neg_half = builder.scalar(-0.5);
                const uint32_t inv_sqrt_two_pi = builder.scalar(0.3989422804014327);
                const uint32_t pdf = builder.mul(inv_sqrt_two_pi, builder.exp(builder.mul(neg_half, builder.mul(lhs, lhs))));
                addContributionToChild(node.lhs, builder.mul(grad, pdf), node_dims);
            }
            break;
        }

        default:
            throw std::logic_error("unaryMathVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void shapeVjp(VjpContext& ctx, int64_t node_idx, const ExprNode& node, uint32_t grad, const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims = ctx.forward_node_dims;
    const bool has_forward_dims = ctx.has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    const bool allow_shape_deferred_placeholders = ctx.allow_shape_deferred_placeholders;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };

    switch (node.op) {
        case ExprOp::TRANSPOSE: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                if (has_forward_dims) {
                    // The gradient's transpose has the operand's dims, or [1, K] for a rank-1 operand taken as a row
                    // (transpose_vector_as_row), which the sum to the operand's shape folds back to [K].
                    addContributionToChild(node.lhs, builder.unary(ExprOp::TRANSPOSE, grad), inferTransposeOutputDims(node_dims));
                } else {
                    builder.addContribution(node.lhs, builder.unary(ExprOp::TRANSPOSE, grad));
                }
            }
            break;
        }

        case ExprOp::RESHAPE: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                if (has_forward_dims) {
                    builder.addContribution(node.lhs, builder.reshape(grad, forward_node_dims.at(node.lhs)));
                } else if (allow_shape_deferred_placeholders) {
                    // FusedEquation::compileBackward builds an initial template before runtime
                    // forward input shapes are known.  The template is only used to expose
                    // root inputs/output names and is rebuilt with concrete forward dims at
                    // stamp time, so keep the graph buildable without guessing a reshape
                    // target here.  buildBackwardOutputsWithForwardValueRequirements(...) still rejects
                    // this path unless the caller supplies forward_input_dims.
                    builder.addContribution(node.lhs, grad);
                } else {
                    throw std::runtime_error("AutoDiff reshape backward requires forward shape information.");
                }
            }
            break;
        }

        case ExprOp::STRIDED_VIEW:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                std::vector<uint64_t> source_dims;
                if (has_forward_dims) {
                    source_dims = forward_node_dims.at(node.lhs);
                } else {
                    const auto inferred_source_dims = inferPackedDenseSourceDimsForStridedViewBackward(node);
                    if (!inferred_source_dims.has_value()) {
                        if (allow_shape_deferred_placeholders) {
                            // See RESHAPE above: this placeholder only keeps the initial
                            // deferred backward template buildable.  The stamped backward
                            // graph is rebuilt with concrete forward input dims.
                            builder.addContribution(node.lhs, grad);
                            break;
                        }
                        throw std::runtime_error("AutoDiff strided_view backward requires forward shape information.");
                    }
                    source_dims = inferred_source_dims.value();
                }
                uint32_t strided_view_grad =
                    builder.stridedViewBackward(grad,
                                                source_dims,
                                                node.view_dims,
                                                node.view_strides,
                                                node.view_element_offset,
                                                preferredGradValueDType(forward_expr.nodes.at(node.lhs)),
                                                preferredGradValueDType(forward_expr.nodes.at(node.lhs)));

                // A trailing ragged slice changes the number of elements represented by
                // each packed row.  The incoming gradient carries the sliced width, while
                // STRIDED_VIEW_BACKWARD scatters into the wider source-row domain.  Re-wrap
                // that scatter in the same row partition using the source width so the fused
                // kernel launches over active_rows * source_elements_per_value rather than
                // accidentally reusing the narrower sliced launch extent.
                const std::optional<RaggedGradientExtent> ragged_extent = builder.tryGetFrontierRaggedExtent(grad);
                if (ragged_extent.has_value()) {
                    if (source_dims.empty() || node.view_dims.empty() ||
                        source_dims.front() != ragged_extent->maxActiveValues ||
                        node.view_dims.front() != ragged_extent->maxActiveValues) {
                        throw std::runtime_error(
                            "AutoDiff ragged strided_view backward requires the packed-row capacity as dimension zero.");
                    }

                    const std::vector<uint64_t> source_trailing_dims(source_dims.begin() + 1, source_dims.end());
                    const std::vector<uint64_t> view_trailing_dims(node.view_dims.begin() + 1, node.view_dims.end());
                    const uint64_t source_elements_per_value =
                        source_trailing_dims.empty() ? 1 : dimsNumelForRuntimeAlias(source_trailing_dims, "ragged strided_view source");
                    const uint64_t view_elements_per_value =
                        view_trailing_dims.empty() ? 1 : dimsNumelForRuntimeAlias(view_trailing_dims, "ragged strided_view view");
                    if (ragged_extent->elementsPerValue != view_elements_per_value) {
                        throw std::runtime_error(
                            "AutoDiff ragged strided_view backward received a gradient extent that does not match the view width.");
                    }
                    strided_view_grad = builder.raggedValuewiseExtent(
                        strided_view_grad,
                        ragged_extent->offsetsNode,
                        ragged_extent->batchSize,
                        ragged_extent->maxActiveValues,
                        source_elements_per_value,
                        preferredGradValueDType(forward_expr.nodes.at(node.lhs)),
                        ragged_extent->source);
                }

                builder.addContribution(node.lhs, strided_view_grad);
            }
            break;

        case ExprOp::UNSQUEEZE: {
            if (has_forward_dims) {
                const std::vector<uint64_t>& lhs_dims = forward_node_dims.at(node.lhs);
                const std::vector<uint64_t> actual_unsqueeze_axes = normalizeUnsqueezeAxesForInputDims(lhs_dims, node.unsqueeze_axes);
                const uint32_t squeezed_grad = builder.squeeze(grad, actual_unsqueeze_axes);
                if (node_reaches_requested_inputs.at(node.lhs)) {
                    builder.addContribution(node.lhs, squeezed_grad);
                }
            } else {
                const uint32_t squeezed_grad = builder.squeeze(grad, node.unsqueeze_axes);
                if (node_reaches_requested_inputs.at(node.lhs)) {
                    builder.addContribution(node.lhs, squeezed_grad);
                }
            }
            break;
        }

        case ExprOp::SQUEEZE: {
            if (has_forward_dims) {
                const std::vector<uint64_t>& lhs_dims = forward_node_dims.at(node.lhs);
                // A squeeze of every dim gives [1], so the gradient unsqueezes by one axis fewer.
                const std::vector<uint64_t> actual_squeeze_axes = normalizedSqueezeUnsqueezeAxes(lhs_dims, node.squeeze_axes);

                const uint32_t unsqueezed_grad = builder.unsqueeze(grad, actual_squeeze_axes);

                if (node_reaches_requested_inputs.at(node.lhs)) {
                    builder.addContribution(node.lhs, unsqueezed_grad);
                }
            } else {
                const uint32_t unsqueezed_grad = builder.unsqueeze(grad, node.squeeze_axes);

                if (node_reaches_requested_inputs.at(node.lhs)) {
                    builder.addContribution(node.lhs, unsqueezed_grad);
                }
            }
            break;
        }

        case ExprOp::BROADCAST_TO:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                if (!has_forward_dims) {
                    if (allow_shape_deferred_placeholders) {
                        // FusedEquation::compileBackward builds a shape-deferred template first.
                        // Stamp-time specialization rebuilds it with concrete forward dimensions,
                        // at which point sumToShape inserts the required reduction.
                        addContributionToChild(node.lhs, grad, node_dims);
                        break;
                    }
                    throw std::runtime_error(
                        "BROADCAST_TO autodiff requires resolved forward shapes to reduce the gradient to the input shape.");
                }
                const std::vector<uint64_t>& lhs_dims = forward_node_dims.at(node.lhs);
                const std::optional<DataType> lhs_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
                const uint32_t lhs_grad = sumToShape(builder, grad, node_dims, lhs_dims, lhs_grad_dtype);
                addContributionToChild(node.lhs, lhs_grad, lhs_dims, lhs_grad_dtype);
            }
            break;

        case ExprOp::EMBEDDING_LOOKUP: {
            // out[t, :] = table[indices[t], :] (lhs: the indices, which have no gradient; rhs: the table). The table's
            // gradient is row-sparse: row t of the incoming gradient belongs to table row indices[t]. It is not summed
            // into a dense [vocabulary_size, embedding_dim] adjoint; it is recorded as the route to Thor's embedding
            // backward, which reduces the rows by index and updates only the rows hit (AutoDiff.h).
            if (!node_reaches_requested_inputs.at(node.rhs)) {
                break;
            }
            const ExprNode& table = forward_expr.nodes.at(node.rhs);
            if (table.op != ExprOp::INPUT) {
                throw std::runtime_error(
                    "Thor expressions autodiff does not support the gradient of an EMBEDDING_LOOKUP whose table is computed by "
                    "the expression yet; the table must be an input.");
            }
            if (ctx.embedding_lookup_table_gradients == nullptr) {
                std::string table_name;
                for (const NamedInput& input : forward_expr.inputs) {
                    if (input.slot == table.input_slot) table_name = input.name;
                }
                throw std::runtime_error(
                    "Thor expressions autodiff does not build a dense gradient for an EMBEDDING_LOOKUP's table ('" + table_name +
                    "'): the gradient is row-sparse and goes to Thor's embedding backward, a route this backward build does not "
                    "take. Train the table with the Embedding layer.");
            }
            if (forward_expr.nodes.at(node.lhs).op != ExprOp::INPUT) {
                throw std::runtime_error(
                    "Thor expressions autodiff does not support the table gradient of an EMBEDDING_LOOKUP whose indices are "
                    "computed by the expression yet; the indices must be an input.");
            }
            if (!has_forward_dims) {
                throw std::runtime_error("AutoDiff EMBEDDING_LOOKUP table gradient requires forward shape information.");
            }
            if (builder.tryGetFrontierRaggedExtent(grad).has_value()) {
                throw std::runtime_error(
                    "Thor expressions autodiff does not support the table gradient of a ragged EMBEDDING_LOOKUP yet.");
            }
            ctx.embedding_lookup_table_gradients->push_back(EmbeddingLookupTableGradient{
                .table_node = node.rhs,
                .indices_node = node.lhs,
                .lookup_grad = grad,
                .lookup_grad_dtype = preferredGradValueDType(node),
                .padding_index =
                    node.embedding_has_padding_index ? std::optional<uint64_t>(node.embedding_padding_index) : std::nullopt,
            });
            break;
        }

        case ExprOp::STRIDED_VIEW_BACKWARD:
            // The scatter's transpose: the incoming gradient, which has the source's dims, read back through the same
            // view. The view doesn't overlap itself (Expression::stridedViewBackward checks), so each element of the
            // input gets exactly the gradient of the source element it was scattered to.
            if (node_reaches_requested_inputs.at(node.lhs)) {
                if (builder.tryGetFrontierRaggedExtent(grad).has_value()) {
                    throw std::runtime_error(
                        "Thor expressions autodiff does not support backward through a ragged STRIDED_VIEW_BACKWARD yet.");
                }
                const uint32_t viewed_grad =
                    builder.stridedView(grad, node.view_dims, node.view_strides, node.view_element_offset);
                addContributionToChild(node.lhs, viewed_grad, node.view_dims);
            }
            break;

        case ExprOp::TAKE_ALONG_AXIS: {
            // out[o, j, i] = source[o, indices[o, j, i], i]: the source's gradient sums the incoming gradient into the
            // positions the indices name (TAKE_ALONG_AXIS_BACKWARD, its own stage). The indices have no gradient; the
            // backward reads them as the forward had them.
            if (!node_reaches_requested_inputs.at(node.lhs)) {
                break;
            }
            if (builder.tryGetFrontierRaggedExtent(grad).has_value()) {
                throw std::runtime_error("Thor expressions autodiff does not support backward through a ragged take_along_axis yet.");
            }
            const std::optional<DataType> source_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
            const uint32_t indices = builder.forwardValue(node.rhs);
            if (!has_forward_dims) {
                if (!allow_shape_deferred_placeholders) {
                    throw std::runtime_error("AutoDiff take_along_axis backward requires forward shape information.");
                }
                // FusedEquation::compileBackward's shape-deferred template (see RESHAPE): the source's length on the
                // gather axis is not known yet, so it is left 0; the template is rebuilt with it before it is planned.
                // The node is still built, so the template reads the indices as the real backward will.
                builder.addContribution(node.lhs,
                                        builder.takeAlongAxisBackward(grad, indices, node.reduction_axes, 0, source_grad_dtype));
                break;
            }
            const std::vector<uint64_t>& source_dims = forward_node_dims.at(node.lhs);
            const uint64_t axis = normalizedTakeAlongAxis(node, static_cast<uint64_t>(source_dims.size()));
            const uint32_t source_grad =
                builder.takeAlongAxisBackward(grad, indices, node.reduction_axes, source_dims.at(axis), source_grad_dtype);
            addContributionToChild(node.lhs, source_grad, source_dims, source_grad_dtype);
            break;
        }

        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                throw std::runtime_error(
                    "Thor expressions autodiff does not support second derivatives through take_along_axis_backward yet.");
            }
            break;

        case ExprOp::POOL: {
            // The input's gradient gives each output's gradient back to its window: all of it to the maximum (the
            // first of equal ones in row order), or a share to every position inside (POOL_BACKWARD, its own stage, but
            // where the windows of an average tile the input).
            // What tells where a maximum is, is chosen by the node alone (poolKeepsPlaces), so the template built
            // before the dims are known asks its forward for the same: the places the forward keeps beside its output
            // where windows share positions, else the forward's input. An average reads neither.
            if (!node_reaches_requested_inputs.at(node.lhs)) {
                break;
            }
            if (builder.tryGetFrontierRaggedExtent(grad).has_value()) {
                throw std::runtime_error("Thor expressions autodiff does not support backward through a ragged pooling.");
            }
            const std::optional<DataType> input_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
            uint32_t locator = UINT32_MAX;
            if (!node.pool_average) {
                locator = poolKeepsPlaces(node) ? builder.forwardPreactivation(static_cast<uint32_t>(node_idx)) : builder.forwardValue(node.lhs);
            }
            if (!has_forward_dims) {
                if (!allow_shape_deferred_placeholders) {
                    throw std::runtime_error("AutoDiff pooling backward requires forward shape information.");
                }
                // FusedEquation::compileBackward's shape-deferred template (see RESHAPE): the input's dims are not
                // known yet, so they are left empty; the template is rebuilt with them before it is planned. The node is
                // still built, so the template reads what the real backward will.
                builder.addContribution(node.lhs, builder.poolBackward(grad, locator, node, {}, input_grad_dtype));
                break;
            }
            const std::vector<uint64_t>& input_dims = forward_node_dims.at(node.lhs);
            if (const std::optional<PoolingTiles> tiles = poolingTilesOf(node, input_dims)) {
                // An average over windows that tile the input is a mean over each, and its gradient a broadcast
                // (GeneralFormLowering.h: the forward is lowered by the same rule), as REDUCE_AVG's.
                const uint32_t shares = ctx.broadcastGradToDims(builder.reshape(grad, tiles->perWindow()), tiles->apart, input_grad_dtype);
                const uint32_t share = builder.div(shares, builder.scalar(static_cast<double>(tiles->positions)));
                addContributionToChild(node.lhs, builder.reshape(share, input_dims), input_dims);
                break;
            }
            const uint32_t input_grad = builder.poolBackward(grad, locator, node, input_dims, input_grad_dtype);
            addContributionToChild(node.lhs, input_grad, input_dims, input_grad_dtype);
            break;
        }

        case ExprOp::POOL_BACKWARD:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                throw std::runtime_error("Thor expressions autodiff does not support second derivatives through pool_backward yet.");
            }
            break;

        case ExprOp::UPSAMPLE: {
            // Each output's gradient goes back to the input positions it was made from, by their weights. Where the
            // upsampling only repeats its input that is a sum over each input position's repeats, on Thor's reducer
            // (GeneralFormLowering.h: the forward is lowered by the same rule); else UPSAMPLE_BACKWARD, its own stage.
            // Neither reads a value of the forward.
            if (!node_reaches_requested_inputs.at(node.lhs)) {
                break;
            }
            if (builder.tryGetFrontierRaggedExtent(grad).has_value()) {
                throw std::runtime_error("Thor expressions autodiff does not support backward through a ragged upsampling.");
            }
            const std::optional<DataType> input_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
            if (!has_forward_dims) {
                if (!allow_shape_deferred_placeholders) {
                    throw std::runtime_error("AutoDiff upsampling backward requires forward shape information.");
                }
                // FusedEquation::compileBackward's shape-deferred template (see POOL): rebuilt with the input's dims
                // before it is planned.
                builder.addContribution(node.lhs, builder.upsampleBackward(grad, node, {}, input_grad_dtype));
                break;
            }
            const std::vector<uint64_t>& input_dims = forward_node_dims.at(node.lhs);
            uint32_t input_grad = UINT32_MAX;
            if (const std::optional<UpsamplingRepeat> repeat = upsamplingRepeatOf(node, input_dims)) {
                const uint32_t repeats = builder.reshape(grad, repeat->repeated);
                const uint32_t summed = sumToShape(builder, repeats, repeat->repeated, repeat->apart, input_grad_dtype);
                input_grad = builder.reshape(summed, input_dims);
            } else {
                input_grad = builder.upsampleBackward(grad, node, input_dims, input_grad_dtype);
            }
            addContributionToChild(node.lhs, input_grad, input_dims, input_grad_dtype);
            break;
        }

        case ExprOp::UPSAMPLE_BACKWARD:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                throw std::runtime_error("Thor expressions autodiff does not support second derivatives through upsample_backward yet.");
            }
            break;

        default:
            throw std::logic_error("shapeVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void reductionVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims = ctx.forward_node_dims;
    const bool has_forward_dims = ctx.has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };
    auto broadcastGradToDims = [&](auto&&... args) {
        return ctx.broadcastGradToDims(std::forward<decltype(args)>(args)...);
    };
    auto shapeGradLikeNodeOutput = [&](auto&&... args) {
        return ctx.shapeGradLikeNodeOutput(std::forward<decltype(args)>(args)...);
    };

    switch (node.op) {
        // The gradient back over the reduced axes (unsqueezed where the forward squeezed them, then broadcast to the
        // input's dims), times each reduction's local derivative.
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_SUM_SQUARES:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_NORM1: {
            if (!node_reaches_requested_inputs.at(node.lhs)) {
                break;
            }
            const std::vector<uint64_t> lhs_dims = has_forward_dims ? forward_node_dims.at(node.lhs) : node_dims;
            const std::vector<uint64_t> unsqueeze_axes =
                has_forward_dims && !node.squeeze_axes.empty()
                    ? normalizedReductionUnsqueezeAxes(lhs_dims, node.reduction_axes, node.squeeze_axes)
                    : std::vector<uint64_t>{};
            // A per-output value with the reduced axes back as size-1 axes, so that it broadcasts against the input.
            auto alongInput = [&](uint32_t per_output) {
                return unsqueeze_axes.empty() ? per_output : builder.unsqueeze(per_output, unsqueeze_axes);
            };
            const uint32_t g = broadcastGradToDims(alongInput(shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims)),
                                                   lhs_dims,
                                                   preferredGradValueDType(forward_expr.nodes.at(node.lhs)));
            uint32_t contribution = UINT32_MAX;
            switch (node.op) {
                case ExprOp::REDUCE_SUM:
                    contribution = g;
                    break;
                case ExprOp::REDUCE_AVG:
                    // The count is only known with dims; the shape-deferred template is rebuilt with them.
                    contribution = has_forward_dims
                        ? builder.div(g, builder.scalar(static_cast<double>(reductionElementCount(lhs_dims, node.reduction_axes))))
                        : g;
                    break;
                case ExprOp::REDUCE_SUM_SQUARES:
                    contribution = builder.mul(builder.scalar(2.0), builder.mul(g, builder.forwardValue(node.lhs)));
                    break;
                case ExprOp::REDUCE_NORM2:
                    // x / ||x||.
                    contribution = builder.div(builder.mul(g, builder.forwardValue(node.lhs)),
                                               alongInput(builder.forwardValue(static_cast<uint32_t>(node_idx))));
                    break;
                case ExprOp::REDUCE_PROD:
                    // prod / x. Safe-case assumption: reduced product inputs are nonzero where this backward is used.
                    contribution = builder.div(builder.mul(g, alongInput(builder.forwardValue(static_cast<uint32_t>(node_idx)))),
                                               builder.forwardValue(node.lhs));
                    break;
                case ExprOp::REDUCE_NORM1: {
                    // sign(x), as max'(x, -x) - max'(-x, x): 0 at 0.
                    const uint32_t lhs = builder.forwardValue(node.lhs);
                    const uint32_t neg_lhs = builder.neg(lhs);
                    contribution = builder.mul(g,
                                               builder.sub(builder.binary(ExprOp::MAX_GRAD_LEFT, lhs, neg_lhs),
                                                           builder.binary(ExprOp::MAX_GRAD_RIGHT, lhs, neg_lhs)));
                    break;
                }
                default:
                    throw std::logic_error("reductionVjp's expand rule received " + opName(node.op) + ".");
            }
            addContributionToChild(node.lhs, contribution, lhs_dims);
            break;
        }

        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const std::vector<uint64_t> lhs_dims = has_forward_dims ? forward_node_dims.at(node.lhs) : std::vector<uint64_t>{};
                uint32_t grad_like_output = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
                const uint32_t routed = builder.reduceMinMaxBackward(
                    node.op == ExprOp::REDUCE_MIN ? ExprOp::REDUCE_MIN_BACKWARD : ExprOp::REDUCE_MAX_BACKWARD,
                    // The forward's own input tensor, so backward links to the forward reduction's winners.
                    builder.retainedForwardValue(node.lhs),
                    grad_like_output,
                    node.reduction_axes,
                    node.squeeze_axes,
                    preferredGradValueDType(forward_expr.nodes.at(node.lhs)),
                    node.compute_dtype);
                addContributionToChild(node.lhs, routed, lhs_dims);
            }
            break;
        }

        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
            throw std::runtime_error("Thor expressions autodiff does not support backward for op " + opName(node.op) + ".");

        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
            throw std::runtime_error(
                "Thor expressions autodiff does not support second derivatives through reduce min/max backward yet.");

        default:
            throw std::logic_error("reductionVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void normalizationVjp(VjpContext& ctx,
                      int64_t node_idx,
                      const ExprNode& node,
                      uint32_t grad,
                      const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims = ctx.forward_node_dims;
    const bool has_forward_dims = ctx.has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    const bool allow_shape_deferred_placeholders = ctx.allow_shape_deferred_placeholders;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };
    auto shapeGradLikeNodeOutput = [&](auto&&... args) {
        return ctx.shapeGradLikeNodeOutput(std::forward<decltype(args)>(args)...);
    };

    switch (node.op) {
        case ExprOp::ROPE: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t effective_sequence_length =
                    node.rope_effective_sequence_length_node == UINT32_MAX
                        ? UINT32_MAX
                        : builder.forwardValue(node.rope_effective_sequence_length_node);
                const uint32_t position_ids =
                    node.rope_position_ids_node == UINT32_MAX
                        ? UINT32_MAX
                        : builder.forwardValue(node.rope_position_ids_node);
                const uint32_t lhs_grad = builder.rotaryPositionEmbedding(
                    grad,
                    node,
                    !node.rope->inverse,
                    effective_sequence_length,
                    position_ids,
                    preferredGradValueDType(forward_expr.nodes.at(node.lhs)),
                    node.compute_dtype);
                addContributionToChild(node.lhs, lhs_grad, node_dims);
            }
            break;
        }

        case ExprOp::SOFTMAX: {
            if (node_reaches_requested_inputs.at(node.lhs)) {
                const ExprNode& forward_input = forward_expr.nodes.at(node.lhs);
                if (forward_input.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
                    if (!has_forward_dims) {
                        if (allow_shape_deferred_placeholders) {
                            ctx.deferredShapePlaceholder(grad, {node.lhs}, {static_cast<uint32_t>(node_idx), forward_input.rhs});
                            break;
                        }
                        throw std::runtime_error("Ragged Softmax autodiff requires resolved forward dimensions.");
                    }
                    if (node.softmax_mode != CUDNN_SOFTMAX_MODE_CHANNEL ||
                        forward_input.ragged_runtime_batch_size == 0 ||
                        forward_input.ragged_runtime_max_active_values == 0 ||
                        forward_input.ragged_runtime_elements_per_value == 0) {
                        throw std::runtime_error("Ragged Softmax autodiff encountered invalid runtime-extent metadata.");
                    }
                    uint32_t grad_like_output = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
                    const ExprNode& forward_values = forward_expr.nodes.at(forward_input.lhs);
                    if (!forward_values.output_dtype.has_value()) {
                        throw std::runtime_error("Ragged Softmax autodiff requires resolved packed-value dtype.");
                    }
                    if (!node.output_dtype.has_value()) {
                        throw std::runtime_error("Ragged Softmax autodiff requires resolved output dtype.");
                    }
                    // The fixed-function cuDNN backward requires Y and dY to use the
                    // same storage dtype.  Shape-specialized autodiff may otherwise carry
                    // an FP32 accumulator into an FP16/BF16 forward, so make the boundary
                    // dtype explicit just as the RMSNorm backward path does.
                    grad_like_output = builder.cast(grad_like_output, node.output_dtype.value());
                    const uint32_t y = builder.forwardValue(static_cast<uint32_t>(node_idx));
                    const uint32_t offsets = builder.forwardValue(forward_input.rhs);
                    uint32_t dx = builder.raggedSoftmaxBackward(y,
                                                               grad_like_output,
                                                               offsets,
                                                               node.softmax_algorithm,
                                                               forward_input.ragged_runtime_batch_size,
                                                               forward_input.ragged_runtime_max_active_values,
                                                               forward_input.ragged_runtime_elements_per_value,
                                                               forward_values.output_dtype);
                    const std::optional<DataType> target_dx_dtype = preferredGradValueDType(forward_values);
                    if (target_dx_dtype.has_value() && target_dx_dtype.value() != forward_values.output_dtype.value()) {
                        dx = builder.cast(dx, target_dx_dtype.value());
                    }
                    addContributionToChild(node.lhs, dx, node_dims);
                    break;
                }

                if (!has_forward_dims) {
                    // The rank decides the reduced axes. compileBackward's template has no shapes: it reads the
                    // forward output as the real rule does (so the template is linked to the forward), and the rule is
                    // built when the template is rebuilt with shapes. It threw here before, for every dense softmax.
                    if (allow_shape_deferred_placeholders) {
                        ctx.deferredShapePlaceholder(grad, {node.lhs}, {static_cast<uint32_t>(node_idx)});
                        break;
                    }
                    throw std::runtime_error("Softmax autodiff requires resolved forward dimensions.");
                }
                const std::vector<uint64_t>& lhs_dims = forward_node_dims.at(node.lhs);

                if (lhs_dims.size() < 2) {
                    throw std::runtime_error("Autodiff for cuDNN softmax currently expects rank >= 2 tensors.");
                }

                std::vector<uint64_t> axes;
                if (node.softmax_mode == CUDNN_SOFTMAX_MODE_CHANNEL) {
                    axes = {1};
                } else if (node.softmax_mode == CUDNN_SOFTMAX_MODE_INSTANCE) {
                    for (uint64_t axis = 1; axis < lhs_dims.size(); ++axis) {
                        axes.push_back(axis);
                    }
                } else {
                    throw std::runtime_error("Autodiff for cuDNN softmax received unsupported mode.");
                }

                if (node.softmax_algorithm == CUDNN_SOFTMAX_LOG) {
                    // d log_softmax(x) consumes softmax(x). Since the real
                    // forward already materialized log_softmax(x), recover
                    // the probability pointwise as exp(forward_output)
                    // instead of launching a second cuDNN Softmax from x.
                    const uint32_t log_softmax_out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                    const uint32_t ordinary_softmax = builder.exp(log_softmax_out);
                    const uint32_t sum_grad = builder.reduction(ExprOp::REDUCE_SUM, grad, axes, {});
                    const uint32_t correction = builder.mul(ordinary_softmax, sum_grad);
                    addContributionToChild(node.lhs, builder.sub(grad, correction), node_dims);
                } else {
                    const uint32_t out = builder.forwardValue(static_cast<uint32_t>(node_idx));
                    const uint32_t sum_grad_times_out = builder.reduction(ExprOp::REDUCE_SUM, builder.mul(grad, out), axes, {});
                    addContributionToChild(node.lhs, builder.mul(out, builder.sub(grad, sum_grad_times_out)), node_dims);
                }
            }
            break;
        }

        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
            throw std::runtime_error("Second-order autodiff through ragged Softmax backward is not supported.");

        // RMSNorm and LayerNorm: x [outer, hidden], scale [hidden], LayerNorm's scale and bias [hidden] or [samples, hidden].
        // Each requested operand gets one route of the norm's backward stage, built from the retained x and scale and dY in
        // the norm's output dtype, written in the operand's storage dtype (a packed norm's x behind its ragged extent marker).
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM: {
            const bool rms = node.op == ExprOp::RMSNORM;
            const char* norm = rms ? "RMSNorm" : "LayerNorm";
            if (!has_forward_dims) {
                if (allow_shape_deferred_placeholders) {
                    // The backward needs the dims to build its operators: the template keeps the requested routes and
                    // the retained reads (x, scale); buildShapeSpecializedOutputs() rebuilds it with dims.
                    if (rms) {
                        ctx.deferredShapePlaceholder(grad, {node.lhs, node.rhs}, {}, {node.lhs, node.rhs});
                    } else {
                        ctx.deferredShapePlaceholder(grad, {node.lhs, node.rhs, node.aux}, {}, {node.lhs, node.rhs});
                    }
                    break;
                }
                throw std::runtime_error(std::string("Autodiff ") + norm + " backward requires forward shape information.");
            }
            const uint64_t hidden = rms ? node.rms_norm_normalized_feature_count : node.layer_norm_normalized_feature_count;
            const uint64_t packed_row_capacity = rms ? node.rms_norm_packed_row_capacity : node.layer_norm_packed_row_capacity;
            const std::vector<uint64_t>& x_dims = forward_node_dims.at(node.lhs);
            const std::vector<uint64_t>& scale_dims = forward_node_dims.at(node.rhs);
            const bool scale_fits = rms ? scale_dims == std::vector<uint64_t>{hidden} : !scale_dims.empty() && scale_dims.back() == hidden;
            if (x_dims.size() != 2 || x_dims[1] != hidden || !scale_fits || (!rms && forward_node_dims.at(node.aux) != scale_dims)) {
                throw std::runtime_error(std::string("Autodiff ") + norm + " expects x [outer, hidden] and " +
                                         (rms ? "scale [hidden]." : "gamma/beta [hidden] or [samples, hidden]."));
            }
            if (packed_row_capacity != 0) {
                // A plain ragged LayerNorm binds HOST_EXTENT and must not require device offsets; an adaptive one carries
                // DEVICE_OFFSETS for its adjacent segmented broadcasts. Each graph's source is kept as it is.
                const ExprNode& marked_x = forward_expr.nodes.at(node.lhs);
                if (marked_x.op != ExprOp::RAGGED_VALUEWISE_EXTENT || marked_x.ragged_runtime_max_active_values != packed_row_capacity) {
                    throw std::runtime_error(std::string("Autodiff packed ") + norm +
                                             " requires a direct ragged runtime extent matching its packed capacity.");
                }
            }
            struct Route {
                uint32_t child;
                ExprOp op;
            };
            std::vector<Route> routes;
            if (rms) {
                routes = {{node.lhs, ExprOp::RMSNORM_BACKWARD_X}, {node.rhs, ExprOp::RMSNORM_BACKWARD_SCALE}};
            } else {
                routes = {{node.lhs, ExprOp::LAYERNORM_BACKWARD_X},
                          {node.rhs, ExprOp::LAYERNORM_BACKWARD_SCALE},
                          {node.aux, ExprOp::LAYERNORM_BACKWARD_BIAS}};
            }
            auto operandValue = [&](uint32_t child) -> const ExprNode& {
                return child == node.lhs && packed_row_capacity != 0 ? forward_expr.nodes.at(forward_expr.nodes.at(node.lhs).lhs)
                                                                     : forward_expr.nodes.at(child);
            };
            for (const Route& route : routes) {
                if (!operandValue(route.child).output_dtype.has_value()) {
                    throw std::runtime_error(std::string("Autodiff ") + norm + " requires resolved operand storage dtypes.");
                }
            }

            uint32_t dY = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            if (node.output_dtype.has_value()) {
                dY = builder.cast(dY, node.output_dtype.value());
            }
            const uint32_t x = builder.retainedForwardValue(node.lhs);
            const uint32_t scale = builder.retainedForwardValue(node.rhs);
            for (const Route& route : routes) {
                if (!node_reaches_requested_inputs.at(route.child)) {
                    continue;
                }
                const ExprNode& operand_value = operandValue(route.child);
                const uint32_t derivative =
                    rms ? builder.rmsNormBackward(route.op, x, scale, dY, node, operand_value.output_dtype, node.compute_dtype)
                        : builder.layerNormBackward(route.op, x, scale, dY, node, operand_value.output_dtype, node.compute_dtype);
                ctx.addRouteContribution(route.child, derivative, operand_value, forward_node_dims.at(route.child));
            }
            break;
        }

        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
            throw std::runtime_error("Second-order autodiff through LayerNorm backward is not supported.");

        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
            throw std::runtime_error("Thor expressions autodiff does not support second derivatives for RMSNorm backward yet.");

        default:
            throw std::logic_error("normalizationVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void matmulConvolutionVjp(VjpContext& ctx,
                          int64_t node_idx,
                          const ExprNode& node,
                          uint32_t grad,
                          const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims = ctx.forward_node_dims;
    const bool has_forward_dims = ctx.has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    const bool allow_shape_deferred_placeholders = ctx.allow_shape_deferred_placeholders;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };
    auto broadcastGradToDims = [&](auto&&... args) {
        return ctx.broadcastGradToDims(std::forward<decltype(args)>(args)...);
    };
    auto shapeGradLikeNodeOutput = [&](auto&&... args) {
        return ctx.shapeGradLikeNodeOutput(std::forward<decltype(args)>(args)...);
    };
    // GEMM computes alpha_fp * alpha * op(A) op(B) + beta_fp * beta * op(C), alpha and beta optional dynamic scales
    // (Expression::gemm splits c * s into alpha_fp = c and alpha_node = s). MATMUL is op(A) op(B): alpha_fp 1, no alpha.
    //
    // dA and dB, for both ops (GEMM's addend has its own gradient). Returns each as built before its alpha scaling
    // (g op(B)^T in A's layout, op(A)^T g in B's layout; UINT32_MAX where not built): the alpha gradient reuses them.
    struct UnscaledOperandGradients {
        uint32_t lhs = UINT32_MAX;
        uint32_t rhs = UINT32_MAX;
    };
    auto addMatmulOperandGradients = [&](uint32_t grad_like_output) -> UnscaledOperandGradients {
        UnscaledOperandGradients unscaled;
        const bool need_lhs = node_reaches_requested_inputs.at(node.lhs);
        const bool need_rhs = node_reaches_requested_inputs.at(node.rhs);
        if (!need_lhs && !need_rhs) {
            return unscaled;
        }
        // cuBLASLt requires the two regular dense matrix operands to have the same FP16/BF16 dtype. The upstream
        // gradient can still be an untyped synthetic CustomLayer input while this graph is built and only resolve to
        // FP32 during stamping, so the low-precision matrix-operand boundary is always established here. The helper
        // elides the conversion only when the producer is known to be materially in that dtype; this one result is
        // shared by dL/dlhs and dL/drhs.
        // A block-quantized operand (quantizeFp8Blocks) is read by the backward GEMMs as the matrix it quantized: the
        // forward's FP8 copies are the forward GEMM's, and a backward GEMM that is to run FP8 quantizes its own operands
        // (the layer's per-GEMM setting). The gradient still reaches the quantization, which passes it straight through.
        const auto unquantized = [&](uint32_t operand) {
            const ExprNode& source = forward_expr.nodes.at(operand);
            return isFp8QuantizeBlocksOp(source.op) ? source.lhs : operand;
        };
        ExprNode read = node;
        read.lhs = unquantized(node.lhs);
        read.rhs = unquantized(node.rhs);
        const std::optional<DataType> low_precision_operand_dtype = matmulLowPrecisionOperandDType(forward_expr, read);
        const uint32_t matrix_grad_like_output =
            low_precision_operand_dtype.has_value()
                ? builder.materializeMatmulOperandCast(grad_like_output, low_precision_operand_dtype.value())
                : grad_like_output;
        // A forward operand may be backed by BF16/FP16 storage while deliberately exposing an FP32 logical value.
        // Reusing that logical value as a backward matrix operand requires an explicit down-conversion, independently
        // of the upstream-gradient conversion above.
        auto asMatrixOperand = [&](uint32_t value) {
            return low_precision_operand_dtype.has_value() ? builder.cast(value, low_precision_operand_dtype.value()) : value;
        };
        const std::vector<uint64_t> lhs_dims = has_forward_dims ? forward_node_dims.at(node.lhs) : std::vector<uint64_t>{};
        const std::vector<uint64_t> rhs_dims = has_forward_dims ? forward_node_dims.at(node.rhs) : std::vector<uint64_t>{};
        const auto lhs_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(read.lhs));
        const auto rhs_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(read.rhs));

        // A packed-row MATMUL's A behind its ragged extent marker: dA's rows and the A that dB reads keep the marker. A
        // block-scaled one reads A quantized, the marker under the quantization (read.lhs).
        const bool packed_rows = node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsA && node.matmul_packed_row_capacity != 0;
        const ExprNode* lhs_ragged_marker = nullptr;
        if (read.lhs < forward_expr.nodes.size() && forward_expr.nodes.at(read.lhs).op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            const ExprNode& candidate = forward_expr.nodes.at(read.lhs);
            if (candidate.rhs == UINT32_MAX || candidate.ragged_runtime_batch_size == 0 ||
                candidate.ragged_runtime_max_active_values == 0 || candidate.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error("Autodiff found malformed ragged runtime extent on MATMUL operand.");
            }
            lhs_ragged_marker = &candidate;
        }
        auto wrap_with_marker = [&](uint32_t value, const ExprNode& marker, uint64_t elements_per_value) {
            return builder.raggedValuewiseExtent(value,
                                                 builder.forwardValue(marker.rhs),
                                                 marker.ragged_runtime_batch_size,
                                                 marker.ragged_runtime_max_active_values,
                                                 elements_per_value,
                                                 std::nullopt,
                                                 marker.ragged_runtime_extent_source);
        };
        auto trailing_elements_per_packed_row = [&](const std::vector<uint64_t>& dims, const ExprNode& marker) {
            if (node.matmul_packed_row_capacity == 0) {
                throw std::runtime_error("Packed MATMUL autodiff is missing its packed row capacity.");
            }
            if (dims.empty()) {
                if (allow_shape_deferred_placeholders) {
                    // compileBackward() first builds a shape-deferred template which is never executed directly. Keep
                    // the row-partition dependency alive in that template; buildShapeSpecializedOutputs() will rebuild
                    // this graph with concrete forward dimensions before compilation/execution.
                    return marker.ragged_runtime_elements_per_value;
                }
                throw std::runtime_error("Packed MATMUL autodiff cannot resolve row width without output geometry.");
            }
            if (dims[0] != node.matmul_packed_row_capacity) {
                throw std::runtime_error("Packed MATMUL autodiff output geometry does not match its packed row capacity.");
            }
            uint64_t elements = 1;
            for (size_t axis = 1; axis < dims.size(); ++axis) {
                if (dims[axis] == 0 || elements > std::numeric_limits<uint64_t>::max() / dims[axis]) {
                    throw std::runtime_error("Packed MATMUL autodiff row width overflows uint64_t.");
                }
                elements *= dims[axis];
            }
            return elements;
        };

        // A gradient GEMM the matmul's FP8 recipe names (Expression::fp8BlockMatmul) reads both its operands quantized:
        // the planner stores each by the blocks its K runs along, as for the forward, and the GEMM computes in FP32. A
        // packed-row operand is quantized behind its marker (the quantization of the marked rows), as the forward's is:
        // the planner stores its copies over the rows of the GEMM's bucket (Fp8BlockLowering.h).
        // An operand the forward read quantized with stored copies (StoredFp8Blocks) is quantized as the forward's: a
        // gradient GEMM reading it along a stored axis reads the stored copy.
        // A recipe of tensor-scaled FP16 GEMMs (Expression::fp16ScaledMatmul) quantizes the same operands the same way,
        // to FP16 under one scale each (quantizeFp16TensorScaled): the element type is the only difference here.
        const DataType recipe_element = node.matmul_gradients_fp16_scaled ? DataType::FP16 : DataType::FP8_E4M3;
        const auto fp8 = [&](bool quantized, uint32_t value, uint32_t forward_operand = UINT32_MAX, DataType element = DataType::FP8_E4M3) {
            if (!quantized) {
                return value;
            }
            if (forward_operand != UINT32_MAX && isFp8QuantizeBlocksOp(forward_expr.nodes.at(forward_operand).op)) {
                return builder.quantizeFp8BlocksLike(value, forward_expr.nodes.at(forward_operand));
            }
            return builder.quantizeFp8Blocks(value, element);
        };

        // A forward operand stored as FP8 (the owner's rule, 27 Dec 2026): the gradient GEMM that reads it reads it as it is,
        // and quantizes the upstream gradient it multiplies (a wider tensor), here, where a layer's backward can ask the
        // layer computing that gradient for its copies and a pointwise producer in the plan can join its store.
        // quantizeFp8Blocks of a tensor stored as FP8 is the tensor itself (Fp8BlockLowering.h).
        const auto storedAsFp8 = [&](uint32_t operand) {
            if (operand >= forward_expr.nodes.size()) return false;
            const ExprNode& value = forward_expr.nodes.at(operand);
            const uint32_t matrix = isFp8QuantizeBlocksOp(value.op) ? value.lhs : operand;
            const std::optional<DataType> stored = materializedValueStorageDType(forward_expr, matrix);
            return stored == DataType::FP8_E4M3 || stored == DataType::FP8_E5M2;
        };
        const bool lhs_gradient_fp8 = node.matmul_fp8_lhs_gradient || storedAsFp8(read.rhs);
        const bool rhs_gradient_fp8 = node.matmul_fp8_rhs_gradient || storedAsFp8(read.lhs);

        if (need_lhs) {
            const uint32_t rhs = fp8(node.matmul_fp8_lhs_gradient, asMatrixOperand(builder.forwardValue(read.rhs)), node.rhs, recipe_element);
            uint32_t row_grad_operand = matrix_grad_like_output;
            if (packed_rows && lhs_ragged_marker != nullptr) {
                row_grad_operand =
                    wrap_with_marker(row_grad_operand, *lhs_ragged_marker, trailing_elements_per_packed_row(node_dims, *lhs_ragged_marker));
            }
            row_grad_operand = fp8(lhs_gradient_fp8, row_grad_operand, UINT32_MAX, node.matmul_fp8_lhs_gradient ? recipe_element : DataType::FP8_E4M3);
            // dA = g op(B)^T in A's layout (transposed back when A is used transposed).
            const std::optional<DataType> compute = lhs_gradient_fp8 ? std::optional<DataType>(DataType::FP32) : node.compute_dtype;
            uint32_t lhs_grad = UINT32_MAX;
            if (!node.transpose_lhs && !node.transpose_rhs) {
                lhs_grad = builder.matmul(row_grad_operand, rhs, false, true, lhs_grad_dtype, compute);
            } else if (!node.transpose_lhs && node.transpose_rhs) {
                lhs_grad = builder.matmul(row_grad_operand, rhs, false, false, lhs_grad_dtype, compute);
            } else if (node.transpose_lhs && !node.transpose_rhs) {
                lhs_grad = builder.matmul(rhs, row_grad_operand, false, true, lhs_grad_dtype, compute);
            } else {
                lhs_grad = builder.matmul(rhs, row_grad_operand, true, true, lhs_grad_dtype, compute);
            }
            if (packed_rows) {
                builder.setPackedRowMatmul(lhs_grad, MatmulPackedRowBinding::RowsA, node.matmul_packed_row_capacity, node.matmul_column_groups);
            }
            unscaled.lhs = lhs_grad;
            lhs_grad = builder.buildScaledByGemmFactor(node.alpha_node, node.alpha_fp, lhs_grad);
            const std::vector<uint64_t> lhs_grad_dims =
                has_forward_dims ? rawBatchedMatmulOperandGradientDims(node_dims, lhs_dims) : lhs_dims;
            addContributionToChild(node.lhs, lhs_grad, lhs_grad_dims, lhs_grad_dtype);
        }

        if (need_rhs) {
            const uint32_t lhs =
                lhs_ragged_marker != nullptr
                    ? wrap_with_marker(asMatrixOperand(builder.forwardValue(lhs_ragged_marker->lhs)),
                                       *lhs_ragged_marker,
                                       lhs_ragged_marker->ragged_runtime_elements_per_value)
                    : asMatrixOperand(builder.forwardValue(read.lhs));
            const uint32_t lhs_operand =
                fp8(node.matmul_fp8_rhs_gradient, lhs, lhs_ragged_marker != nullptr ? UINT32_MAX : node.lhs, recipe_element);
            const uint32_t grad_operand =
                fp8(rhs_gradient_fp8, matrix_grad_like_output, UINT32_MAX, node.matmul_fp8_rhs_gradient ? recipe_element : DataType::FP8_E4M3);
            const std::optional<DataType> compute = rhs_gradient_fp8 ? std::optional<DataType>(DataType::FP32) : node.compute_dtype;
            // dB = op(A)^T g in B's layout.
            uint32_t rhs_grad = UINT32_MAX;
            if (!node.transpose_lhs && !node.transpose_rhs) {
                rhs_grad = builder.matmul(lhs_operand, grad_operand, true, false, rhs_grad_dtype, compute);
            } else if (!node.transpose_lhs && node.transpose_rhs) {
                rhs_grad = builder.matmul(grad_operand, lhs_operand, true, false, rhs_grad_dtype, compute);
            } else if (node.transpose_lhs && !node.transpose_rhs) {
                rhs_grad = builder.matmul(lhs_operand, grad_operand, false, false, rhs_grad_dtype, compute);
            } else {
                rhs_grad = builder.matmul(grad_operand, lhs_operand, true, true, rhs_grad_dtype, compute);
            }
            if (packed_rows) {
                builder.setPackedRowMatmul(
                    rhs_grad, MatmulPackedRowBinding::RowsAAndRowsB, node.matmul_packed_row_capacity, node.matmul_column_groups);
            }
            unscaled.rhs = rhs_grad;
            rhs_grad = builder.buildScaledByGemmFactor(node.alpha_node, node.alpha_fp, rhs_grad);
            const std::vector<uint64_t> rhs_grad_dims =
                has_forward_dims ? rawBatchedMatmulOperandGradientDims(node_dims, rhs_dims) : rhs_dims;
            addContributionToChild(node.rhs, rhs_grad, rhs_grad_dims, rhs_grad_dtype);
        }
        return unscaled;
    };

    // dL/dalpha = alpha_fp * sum(g * op(A) op(B)) and dL/dbeta = beta_fp * sum(g * op(C)), summed down to the scale's
    // (single-element) shape by addContributionToChild. The alpha sum is the contraction dA and dB are made of, taken
    // over A's elements or B's: sum(A * dA_unscaled) = sum(B * dB_unscaled) = sum(g * op(A) op(B)). So when either
    // operand gradient was built, its matmul is reused; the forward product is replayed only when alpha is the one
    // gradient asked of this node. Either way the rule reads A and B, so the shape-deferred template (which uses the
    // same forms) links to the forward exactly as the real backward does.
    auto addGemmScaleGradients = [&](uint32_t grad_like_output, const UnscaledOperandGradients& unscaled) {
        if (node.alpha_node != UINT32_MAX && node_reaches_requested_inputs.at(node.alpha_node)) {
            // The matmul stage takes alpha and beta as single elements (MatmulStage throws for any other), and the GEMM
            // rewrite only folds a scale into an unpacked MATMUL.
            if (has_forward_dims &&
                !std::ranges::all_of(forward_node_dims.at(node.alpha_node), [](uint64_t d) { return d == 1; })) {
                throw std::runtime_error("Thor expressions autodiff requires a GEMM alpha of a single element.");
            }
            if (node.matmul_packed_row_binding != MatmulPackedRowBinding::None) {
                throw std::runtime_error("Thor expressions autodiff does not support a dynamic alpha on a packed-row GEMM.");
            }
            uint32_t contraction = UINT32_MAX;
            std::vector<uint64_t> contraction_dims = node_dims;
            auto operandGradDims = [&](uint32_t operand) {
                return has_forward_dims ? rawBatchedMatmulOperandGradientDims(node_dims, forward_node_dims.at(operand))
                                        : std::vector<uint64_t>{};
            };
            if (unscaled.lhs != UINT32_MAX) {
                contraction = builder.mul(builder.forwardValue(node.lhs), unscaled.lhs);
                contraction_dims = operandGradDims(node.lhs);
            } else if (unscaled.rhs != UINT32_MAX) {
                contraction = builder.mul(builder.forwardValue(node.rhs), unscaled.rhs);
                contraction_dims = operandGradDims(node.rhs);
            } else {
                const uint32_t lhs = builder.forwardValue(node.lhs);
                const uint32_t rhs = builder.forwardValue(node.rhs);
                const uint32_t forward_product =
                    builder.matmul(lhs, rhs, node.transpose_lhs, node.transpose_rhs, std::nullopt, node.compute_dtype);
                contraction = builder.mul(grad_like_output, forward_product);
            }
            const uint32_t alpha_grad = builder.buildScaledByGemmFactor(UINT32_MAX, node.alpha_fp, contraction);
            addContributionToChild(node.alpha_node, alpha_grad, contraction_dims);
        }
        if (node.beta_node != UINT32_MAX && node_reaches_requested_inputs.at(node.beta_node)) {
            if (node.transpose_aux) {
                throw std::runtime_error(
                    "Thor expressions autodiff does not yet support backward for GEMM beta subexpression with "
                    "transpose_aux/transposeC.");
            }
            const uint32_t aux = builder.forwardValue(node.aux);
            const uint32_t beta_grad = builder.buildScaledByGemmFactor(UINT32_MAX, node.beta_fp, builder.mul(grad_like_output, aux));
            addContributionToChild(node.beta_node, beta_grad, node_dims);
        }
    };

    switch (node.op) {
        case ExprOp::MATMUL: {
            const uint32_t grad_like_output = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            (void)addMatmulOperandGradients(grad_like_output);
            break;
        }

        case ExprOp::CONV2D:
        case ExprOp::CONV3D: {
            const uint32_t grad_like_output = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            const std::vector<uint64_t> lhs_dims = has_forward_dims ? forward_node_dims.at(node.lhs) : std::vector<uint64_t>{};
            const std::vector<uint64_t> rhs_dims = has_forward_dims ? forward_node_dims.at(node.rhs) : std::vector<uint64_t>{};
            const auto lhs_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
            const auto rhs_grad_dtype = gradValueDTypeUnderViews(forward_expr, node.rhs);

            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t filter = builder.forwardValue(node.rhs);
                uint32_t lhs_grad = UINT32_MAX;
                if (node.op == ExprOp::CONV3D) {
                    lhs_grad = builder.conv3dBackwardData(filter,
                                                          grad_like_output,
                                                          node.conv_spatial_3d,
                                                          node.conv_groups,
                                                          lhs_dims,
                                                          lhs_grad_dtype,
                                                          node.compute_dtype);
                } else {
                    lhs_grad = builder.conv2dBackwardData(filter,
                                                          grad_like_output,
                                                          node.conv_spatial_2d,
                                                          node.conv_groups,
                                                          lhs_dims,
                                                          lhs_grad_dtype,
                                                          node.compute_dtype,
                                                          node.conv_fp8_input_gradient);
                }
                addContributionToChild(node.lhs, lhs_grad, lhs_dims);
            }

            if (node_reaches_requested_inputs.at(node.rhs)) {
                const uint32_t input = builder.forwardValue(node.lhs);
                uint32_t rhs_grad = UINT32_MAX;
                if (node.op == ExprOp::CONV3D) {
                    rhs_grad = builder.conv3dBackwardFilter(input,
                                                            grad_like_output,
                                                            node.conv_spatial_3d,
                                                            node.conv_groups,
                                                            rhs_dims,
                                                            rhs_grad_dtype,
                                                            filterGradComputeDType(node, rhs_grad_dtype));
                } else {
                    rhs_grad = builder.conv2dBackwardFilter(input,
                                                            grad_like_output,
                                                            node.conv_spatial_2d,
                                                            node.conv_groups,
                                                            rhs_dims,
                                                            rhs_grad_dtype,
                                                            filterGradComputeDType(node, rhs_grad_dtype),
                                                            node.conv_fp8_filter_gradient);
                }
                addContributionToChild(node.rhs, rhs_grad, rhs_dims);
            }
            break;
        }

        case ExprOp::GEMM: {
            const uint32_t grad_like_output = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            addGemmScaleGradients(grad_like_output, addMatmulOperandGradients(grad_like_output));

            const std::vector<uint64_t> aux_dims = has_forward_dims ? forward_node_dims.at(node.aux) : std::vector<uint64_t>{};
            auto aux_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.aux));
            if (!aux_grad_dtype.has_value()) {
                // A GEMM rank-1/full-rank addend is constrained to the GEMM output dtype by the
                // cuBLASLt epilogue path.  Plain input nodes do not have their runtime dtype resolved
                // while the backward graph is being built, so use the forward GEMM's public output
                // dtype as the requested materialized dtype for dAux.  Without this, an FP16 bias
                // gradient reduction resolves to the reduction default FP32 output and output materialization must add
                // an unnecessary compiler-local cast for callers that request the FP16 public grad.
                aux_grad_dtype = preferredGradValueDType(node);
            }
            if (node_reaches_requested_inputs.at(node.aux)) {
                if (node.transpose_aux) {
                    throw std::runtime_error(
                        "Thor expressions autodiff does not yet support backward for GEMM with transpose_aux/transposeC.");
                }
                uint32_t aux_grad = grad_like_output;
                aux_grad = builder.buildScaledByGemmFactor(node.beta_node, node.beta_fp, aux_grad);

                if (has_forward_dims && !aux_dims.empty()) {
                    // GEMM supports both full-rank addends and rank-1 bias vectors.  The gradient flowing into
                    // the addend is initially shaped like the GEMM output.  For a bias-vector addend this must be
                    // reduced across the broadcasted batch axis before it is written to the optimizer's [out]
                    // gradient buffer; broadcasting a [out] zero tensor up to [batch, out] would leave the terminal
                    // gradient with the wrong logical shape and fail preallocated-output validation.
                    aux_grad = sumToShape(builder, aux_grad, node_dims, aux_dims, aux_grad_dtype);
                } else {
                    aux_grad = broadcastGradToDims(aux_grad, aux_dims, aux_grad_dtype);
                }

                addContributionToChild(node.aux, aux_grad, aux_dims);
            }
            break;
        }

        case ExprOp::DIRECT_CONV1D: {
            if (node.direct_conv1d_fold) {
                // The unfold: dPlanes[u, k * C_out + c] = dZ[u + pre - k * dilation, c] inside u's row, and dBias
                // = sum of dZ, dZ = dY * d result / d z taken at the fold's output y or at its pre-activation.
                // Nothing of the planes is read or retained; what the derivative is taken at stands where a
                // convolution's routes have x, behind the fold's row partition.
                const bool need_dplanes = node_reaches_requested_inputs.at(node.lhs);
                const bool need_dbias = forward_expr.nodes.at(node.aux).op != ExprOp::SCALAR_FP &&
                                        node_reaches_requested_inputs.at(node.aux);
                if (!need_dplanes && !need_dbias) {
                    break;
                }
                if (!has_forward_dims) {
                    if (allow_shape_deferred_placeholders) {
                        ctx.deferredShapePlaceholder(grad,
                                                     {node.lhs, node.aux},
                                                     {static_cast<uint32_t>(node_idx), forward_expr.nodes.at(node.lhs).rhs, node.aux});
                        break;
                    }
                    throw std::runtime_error("Autodiff direct Conv1D fold backward requires forward shape information.");
                }
                const ExprNode& planes_marker = forward_expr.nodes.at(node.lhs);
                if (planes_marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT || planes_marker.lhs >= forward_expr.nodes.size() ||
                    planes_marker.rhs >= forward_expr.nodes.size() || !node.output_dtype.has_value()) {
                    throw std::runtime_error("Autodiff direct Conv1D fold requires its planes' extent marker and a resolved output dtype.");
                }
                uint32_t dY = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
                dY = builder.cast(dY, node.output_dtype.value());
                // Where the result does not give the epilogue's derivative (GELU, swish, ...), it is taken at
                // the pre-activation, which the forward's fold then stores: one more store, in training only.
                const ExprNode& bias_value = forward_expr.nodes.at(node.aux);
                const std::optional<DataType> bias_dtype =
                    bias_value.output_dtype.has_value() ? bias_value.output_dtype : bias_value.input_tensor_dtype;
                if (bias_value.op != ExprOp::SCALAR_FP && !bias_dtype.has_value()) {
                    throw std::runtime_error("Autodiff direct Conv1D fold requires a resolved bias dtype.");
                }
                const DirectConv1dBias kernel_bias = bias_value.op == ExprOp::SCALAR_FP
                                                         ? DirectConv1dBias(bias_value.scalar_fp)
                                                         : DirectConv1dBias(bias_dtype.value());
                const bool at_preactivation =
                    directConv1dFoldBackwardNeedsPreactivation(node.direct_conv1d_epilogue, kernel_bias);
                const uint32_t derivative_at = at_preactivation ? builder.forwardPreactivation(static_cast<uint32_t>(node_idx))
                                                                : builder.forwardValue(static_cast<uint32_t>(node_idx));
                const uint32_t y = builder.raggedValuewiseExtent(derivative_at,
                                                                 builder.forwardValue(planes_marker.rhs),
                                                                 node.ragged_runtime_batch_size,
                                                                 node.ragged_runtime_max_active_values,
                                                                 node.ragged_conv1d_output_channels,
                                                                 node.output_dtype,
                                                                 planes_marker.ragged_runtime_extent_source);
                const uint32_t no_filter = builder.scalar(0.0);
                const uint32_t bias = builder.forwardValue(node.aux);
                auto propagate = [&](uint32_t child, ExprOp route, const ExprNode& child_value) {
                    if (!child_value.output_dtype.has_value()) {
                        throw std::runtime_error("Autodiff direct Conv1D fold requires resolved plane and bias dtypes.");
                    }
                    ctx.addRouteContribution(
                        child,
                        builder.directConv1dBackward(route, y, no_filter, dY, bias, node, directConvolutionRouteDType(route, child_value).value(), at_preactivation),
                        child_value,
                        forward_node_dims.at(child));
                };
                if (need_dplanes) propagate(node.lhs, ExprOp::DIRECT_CONV1D_BACKWARD_X, forward_expr.nodes.at(planes_marker.lhs));
                if (need_dbias) propagate(node.aux, ExprOp::DIRECT_CONV1D_BACKWARD_BIAS, forward_expr.nodes.at(node.aux));
                break;
            }
            const bool need_dx = node_reaches_requested_inputs.at(node.lhs);
            const bool need_dw = node_reaches_requested_inputs.at(node.rhs);
            const bool need_dbias = forward_expr.nodes.at(node.aux).op != ExprOp::SCALAR_FP &&
                                    node_reaches_requested_inputs.at(node.aux);
            if (!need_dx && !need_dw && !need_dbias) {
                break;
            }
            if (!has_forward_dims) {
                if (allow_shape_deferred_placeholders) {
                    ctx.deferredShapePlaceholder(grad, {node.lhs, node.rhs, node.aux}, {node.lhs, node.rhs, node.aux});
                    break;
                }
                throw std::runtime_error("Autodiff direct Conv1D backward requires forward shape information.");
            }
            // dY in the forward output's dtype, as the backward kernels read it. The routes recompute the
            // pre-activation from x, the filter and the bias; nothing of the forward's is retained.
            uint32_t dY = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            if (node.output_dtype.has_value()) dY = builder.cast(dY, node.output_dtype.value());
            const uint32_t x = builder.forwardValue(node.lhs);
            const uint32_t filter = builder.forwardValue(node.rhs);
            const uint32_t bias = builder.forwardValue(node.aux);
            const bool ragged = node.ragged_runtime_max_active_values != 0;
            const ExprNode& x_value = ragged ? forward_expr.nodes.at(forward_expr.nodes.at(node.lhs).lhs) : forward_expr.nodes.at(node.lhs);
            auto propagate = [&](uint32_t child, ExprOp route, const ExprNode& child_value) {
                if (!child_value.output_dtype.has_value()) {
                    throw std::runtime_error("Autodiff direct Conv1D requires resolved x, filter and bias dtypes.");
                }
                ctx.addRouteContribution(child,
                                         builder.directConv1dBackward(route, x, filter, dY, bias, node, directConvolutionRouteDType(route, child_value).value()),
                                         child_value,
                                         forward_node_dims.at(child));
            };
            if (need_dx) propagate(node.lhs, ExprOp::DIRECT_CONV1D_BACKWARD_X, x_value);
            if (need_dw) propagate(node.rhs, ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, forward_expr.nodes.at(node.rhs));
            if (need_dbias) propagate(node.aux, ExprOp::DIRECT_CONV1D_BACKWARD_BIAS, forward_expr.nodes.at(node.aux));
            break;
        }

        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            throw std::runtime_error("Second-order autodiff through the direct Conv1D backward is not supported.");

        case ExprOp::DIRECT_CONVND: {
            const bool need_dx = node_reaches_requested_inputs.at(node.lhs);
            const bool need_dw = node_reaches_requested_inputs.at(node.rhs);
            const bool need_dbias = forward_expr.nodes.at(node.aux).op != ExprOp::SCALAR_FP &&
                                    node_reaches_requested_inputs.at(node.aux);
            if (!need_dx && !need_dw && !need_dbias) {
                break;
            }
            if (!has_forward_dims) {
                if (allow_shape_deferred_placeholders) {
                    ctx.deferredShapePlaceholder(grad, {node.lhs, node.rhs, node.aux}, {node.lhs, node.rhs, node.aux});
                    break;
                }
                throw std::runtime_error("Autodiff direct convNd backward requires forward shape information.");
            }
            // dY in the forward output's dtype, as the gradient kernel reads it. The routes recompute the pre-activation
            // from x, the filter and the bias, and nothing of the forward's is retained; but where that would be kernels
            // of its own they take the epilogue's derivative at a value the forward stored, which every route then has
            // (so they merge): its output where that gives the derivative (directConvNdBackwardReadsResult), else the
            // sums its kernel then keeps beside the output (directConvNdBackwardReadsKeptSums: GELU, Swish, ...; one more
            // store, in training only). One stage runs the routes asked for.
            uint32_t dY = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            if (node.output_dtype.has_value()) dY = builder.cast(dY, node.output_dtype.value());
            const uint32_t x = builder.forwardValue(node.lhs);
            const uint32_t filter = builder.forwardValue(node.rhs);
            const uint32_t bias = builder.forwardValue(node.aux);
            uint32_t result = UINT32_MAX;
            bool at_kept_sums = false;
            {
                const ExprNode& x_value = forward_expr.nodes.at(node.lhs);
                const ExprNode& filter_value = forward_expr.nodes.at(node.rhs);
                const ExprNode& bias_value = forward_expr.nodes.at(node.aux);
                const bool bias_is_constant = bias_value.op == ExprOp::SCALAR_FP;
                if (x_value.output_dtype.has_value() && filter_value.output_dtype.has_value() &&
                    (bias_is_constant || bias_value.output_dtype.has_value())) {
                    const DirectConv1dBias conv_bias =
                        bias_is_constant ? DirectConv1dBias(bias_value.scalar_fp) : DirectConv1dBias(bias_value.output_dtype.value());
                    if (directConvNdBackwardReadsResult(node, forward_node_dims.at(node.lhs), forward_node_dims.at(node.rhs),
                                                        x_value.output_dtype.value(), filter_value.output_dtype.value(), conv_bias, need_dx,
                                                        need_dw, need_dbias)) {
                        result = builder.forwardValue(static_cast<uint32_t>(node_idx));
                    } else if (directConvNdBackwardReadsKeptSums(node, forward_node_dims.at(node.lhs), forward_node_dims.at(node.rhs),
                                                                 x_value.output_dtype.value(), filter_value.output_dtype.value(), conv_bias,
                                                                 need_dx, need_dw, need_dbias)) {
                        result = builder.forwardPreactivation(static_cast<uint32_t>(node_idx));
                        at_kept_sums = true;
                    }
                }
            }
            auto propagate = [&](uint32_t child, ExprOp route) {
                const ExprNode& child_value = forward_expr.nodes.at(child);
                if (!child_value.output_dtype.has_value()) {
                    throw std::runtime_error("Autodiff direct convNd requires resolved x, filter and bias dtypes.");
                }
                ctx.addRouteContribution(child,
                                         builder.directConvNdBackward(route, x, filter, dY, bias, node, directConvolutionRouteDType(route, child_value).value(),
                                                                      result, at_kept_sums),
                                         child_value,
                                         forward_node_dims.at(child));
            };
            if (need_dx) propagate(node.lhs, ExprOp::DIRECT_CONVND_BACKWARD_X);
            if (need_dw) propagate(node.rhs, ExprOp::DIRECT_CONVND_BACKWARD_FILTER);
            if (need_dbias) propagate(node.aux, ExprOp::DIRECT_CONVND_BACKWARD_BIAS);
            break;
        }

        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            throw std::runtime_error("Second-order autodiff through the direct convNd backward is not supported.");

        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_DATA: {
            // y = T(x; W), the transpose of the convolution u -> conv(u; W): lhs is the filter W, rhs is x. T is linear
            // in each, and <dy, T(x; W)> = <conv(dy; W), x>. So x's gradient is conv(dy; W), and W's is that
            // convolution's filter gradient with dy as its input and x as its output's gradient. Both are the nodes a
            // convolution's own gradients use, on the same filter: nothing new runs.
            const uint32_t dy = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            const std::vector<uint64_t> filter_dims = has_forward_dims ? forward_node_dims.at(node.lhs) : std::vector<uint64_t>{};
            const std::vector<uint64_t> x_dims = has_forward_dims ? forward_node_dims.at(node.rhs) : std::vector<uint64_t>{};
            const auto filter_grad_dtype = gradValueDTypeUnderViews(forward_expr, node.lhs);
            const auto x_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.rhs));
            const bool is_3d = node.op == ExprOp::CONV3D_BACKWARD_DATA;

            if (node_reaches_requested_inputs.at(node.rhs)) {
                const uint32_t filter = builder.forwardValue(node.lhs);
                const uint32_t x_grad = is_3d ? builder.conv3d(dy, filter, node.conv_spatial_3d, node.conv_groups, x_grad_dtype, node.compute_dtype)
                                              : builder.conv2d(dy, filter, node.conv_spatial_2d, node.conv_groups, x_grad_dtype, node.compute_dtype);
                addContributionToChild(node.rhs, x_grad, x_dims);
            }

            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t x = builder.forwardValue(node.rhs);
                const uint32_t filter_grad =
                    is_3d ? builder.conv3dBackwardFilter(dy, x, node.conv_spatial_3d, node.conv_groups, filter_dims, filter_grad_dtype,
                                                         filterGradComputeDType(node, filter_grad_dtype))
                          : builder.conv2dBackwardFilter(dy, x, node.conv_spatial_2d, node.conv_groups, filter_dims, filter_grad_dtype,
                                                         filterGradComputeDType(node, filter_grad_dtype));
                addContributionToChild(node.lhs, filter_grad, filter_dims);
            }
            break;
        }

        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D_BACKWARD_FILTER:
            throw std::runtime_error(
                "Thor expressions autodiff does not support second derivatives through a convolution's filter gradient yet.");

        default:
            throw std::logic_error("matmulConvolutionVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void attentionVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims = ctx.forward_node_dims;
    const bool has_forward_dims = ctx.has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };
    auto shapeAttentionOutputGrad = [&](auto&&... args) {
        return ctx.shapeAttentionOutputGrad(std::forward<decltype(args)>(args)...);
    };

    switch (node.op) {
        case ExprOp::ATTENTION: {
            const uint32_t grad_like_output = shapeAttentionOutputGrad(grad, static_cast<uint32_t>(node_idx), node_dims);
            if (node.attention->use_paged_kv_cache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled() &&
                (node_reaches_requested_inputs.at(node.lhs) || node_reaches_requested_inputs.at(node.rhs) ||
                 node_reaches_requested_inputs.at(node.aux))) {
                throw std::runtime_error(
                    "Attention-backward with paged KV cache is not enabled; the paged KV path is inference-only until training semantics are defined.");
            }
            const std::vector<uint64_t> q_dims = has_forward_dims ? forward_node_dims.at(node.lhs) : std::vector<uint64_t>{};
            const std::vector<uint64_t> k_dims = has_forward_dims ? forward_node_dims.at(node.rhs) : std::vector<uint64_t>{};
            const std::vector<uint64_t> v_dims = has_forward_dims ? forward_node_dims.at(node.aux) : std::vector<uint64_t>{};
            const std::vector<uint64_t> bias_dims =
                (has_forward_dims && node.attention->use_bias && node.alpha_node != UINT32_MAX)
                    ? forward_node_dims.at(node.alpha_node)
                    : std::vector<uint64_t>{};
            // A bias whose key-sequence (last) extent is one is constant along each softmax row: it changes nothing
            // the backward reads and its gradient is exactly zero. The shape-specialized forward drops it
            // (elideKeyConstantAttentionBiases), so the backward takes no bias either and gives it no contribution
            // (autodiff then gives the bias input its zero gradient). Its O and softmax stats are the ones it reads.
            const bool bias_is_key_constant = bias_dims.size() == 4 && bias_dims[3] == 1;
            const bool backward_uses_bias = node.attention->use_bias && !bias_is_key_constant;
            const uint32_t q = builder.retainedForwardValue(node.lhs);
            const uint32_t k = builder.retainedForwardValue(node.rhs);
            const uint32_t v = builder.retainedForwardValue(node.aux);
            uint32_t bias = backward_uses_bias ? builder.retainedForwardValue(node.alpha_node) : UINT32_MAX;
            if (bias != UINT32_MAX && q_dims.size() == 4 && k_dims.size() == 4 && bias_dims.size() == 4) {
                const std::vector<uint64_t> dense_score_bias_dims = inferAttentionDenseBiasDims(node, q_dims, k_dims);
                // A key-constant bias is gone (above), so the one sequence broadcast left is over the queries.
                const bool broadcasts_query_sequence = bias_dims[2] == 1 && dense_score_bias_dims[2] != 1;
                if (broadcasts_query_sequence && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
                    // cuDNN's backward takes a [*, *, 1, Skv] bias and answers wrongly: dQ, dK, dV and dBias, in every
                    // batch/head broadcast, bias dtype and stride form (thor_cudnn_bias_broadcast_repro; such a bias is
                    // outside its documented (1|B, 1|H, Sq, Skv)). Its forward is right, so the public forward surface
                    // stays broad, and production backward goes through an explicit dense score-bias broadcast; the
                    // normal broadcast-gradient rule reduces the dense dBias back to the bias's shape.
                    //
                    // The old fill(0)+bias form also carried an output dtype. Keep dtype conversion orthogonal
                    // to shape expansion: CAST only when needed, then BROADCAST_TO.
                    const auto bias_backward_dtype =
                        node.compute_dtype.has_value() ? node.compute_dtype : preferredGradValueDType(node);
                    if (bias_backward_dtype.has_value()) {
                        bias = builder.cast(bias, bias_backward_dtype.value());
                    }
                    bias = builder.broadcastTo(bias, dense_score_bias_dims);
                }
            }
            ExprNode attention_for_backward = node;
            if (!backward_uses_bias) {
                attention_for_backward.attention->use_bias = false;
                attention_for_backward.alpha_node = UINT32_MAX;
            }
            if (node.attention->use_padding_mask) {
                attention_for_backward.attention_seq_len_q_node = builder.retainedForwardValue(node.attention_seq_len_q_node);
                attention_for_backward.attention_seq_len_kv_node = builder.retainedForwardValue(node.attention_seq_len_kv_node);
            }
            if (node.attention->use_ragged_offsets) {
                // A dense side has no row partition here; its stage builds one.
                if (node.attention_ragged_offset_q_node != UINT32_MAX) {
                    attention_for_backward.attention_ragged_offset_q_node = builder.retainedForwardValue(node.attention_ragged_offset_q_node);
                }
                if (node.attention_ragged_offset_kv_node != UINT32_MAX) {
                    attention_for_backward.attention_ragged_offset_kv_node = builder.retainedForwardValue(node.attention_ragged_offset_kv_node);
                }
            }
            if (node.attention->use_paged_kv_cache) {
                attention_for_backward.attention_page_table_k_node = builder.retainedForwardValue(node.attention_page_table_k_node);
                attention_for_backward.attention_page_table_v_node = builder.retainedForwardValue(node.attention_page_table_v_node);
            }
            if (node.attention->dropout_probability > 0.0f) {
                attention_for_backward.attention_dropout_seed_node = builder.retainedForwardValue(node.attention_dropout_seed_node);
                attention_for_backward.attention_dropout_offset_node = builder.retainedForwardValue(node.attention_dropout_offset_node);
            }

            if (node_reaches_requested_inputs.at(node.lhs)) {
                const uint32_t dQ = builder.attentionBackward(ExprOp::ATTENTION_BACKWARD_Q,
                                                              q,
                                                              k,
                                                              v,
                                                              grad_like_output,
                                                              bias,
                                                              attention_for_backward,
                                                              preferredGradValueDType(forward_expr.nodes.at(node.lhs)),
                                                              node.compute_dtype);
                addContributionToChild(node.lhs, dQ, q_dims);
            }
            if (node_reaches_requested_inputs.at(node.rhs)) {
                const uint32_t dK = builder.attentionBackward(ExprOp::ATTENTION_BACKWARD_K,
                                                              q,
                                                              k,
                                                              v,
                                                              grad_like_output,
                                                              bias,
                                                              attention_for_backward,
                                                              preferredGradValueDType(forward_expr.nodes.at(node.rhs)),
                                                              node.compute_dtype);
                addContributionToChild(node.rhs, dK, k_dims);
            }
            if (node_reaches_requested_inputs.at(node.aux)) {
                const uint32_t dV = builder.attentionBackward(ExprOp::ATTENTION_BACKWARD_V,
                                                              q,
                                                              k,
                                                              v,
                                                              grad_like_output,
                                                              bias,
                                                              attention_for_backward,
                                                              preferredGradValueDType(forward_expr.nodes.at(node.aux)),
                                                              node.compute_dtype);
                addContributionToChild(node.aux, dV, v_dims);
            }
            if (backward_uses_bias && node.alpha_node != UINT32_MAX && node_reaches_requested_inputs.at(node.alpha_node)) {
                const std::vector<uint64_t> dbias_dense_dims = has_forward_dims
                    ? inferAttentionDenseBiasDims(node, q_dims, k_dims)
                    : std::vector<uint64_t>{};
                const auto dbias_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
                const uint32_t dBias = builder.attentionBackward(ExprOp::ATTENTION_BACKWARD_BIAS,
                                                                 q,
                                                                 k,
                                                                 v,
                                                                 grad_like_output,
                                                                 bias,
                                                                 attention_for_backward,
                                                                 dbias_dtype,
                                                                 node.compute_dtype);
                addContributionToChild(node.alpha_node, dBias, dbias_dense_dims, dbias_dtype);
            }
            break;
        }

        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
            throw std::runtime_error("Thor expressions autodiff does not support second derivatives for attention backward yet.");

        default:
            throw std::logic_error("attentionVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void segmentedVjp(VjpContext& ctx,
                  int64_t node_idx,
                  const ExprNode& node,
                  uint32_t grad,
                  const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims = ctx.forward_node_dims;
    const bool has_forward_dims = ctx.has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;
    const bool allow_shape_deferred_placeholders = ctx.allow_shape_deferred_placeholders;
    auto addContributionToChild = [&](auto&&... args) {
        return ctx.addContributionToChild(std::forward<decltype(args)>(args)...);
    };
    auto shapeGradLikeNodeOutput = [&](auto&&... args) {
        return ctx.shapeGradLikeNodeOutput(std::forward<decltype(args)>(args)...);
    };

    switch (node.op) {
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            if (node_reaches_requested_inputs.at(node.lhs)) {
                if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
                    node.ragged_runtime_elements_per_value == 0) {
                    throw std::runtime_error("Ragged valuewise autodiff encountered incomplete runtime-extent metadata.");
                }
                const uint32_t offsets = builder.forwardValue(node.rhs);
                const uint32_t ragged_grad = builder.raggedValuewiseExtent(
                    grad,
                    offsets,
                    node.ragged_runtime_batch_size,
                    node.ragged_runtime_max_active_values,
                    node.ragged_runtime_elements_per_value,
                    preferredGradValueDType(forward_expr.nodes.at(node.lhs)),
                    node.ragged_runtime_extent_source);
                addContributionToChild(node.lhs, ragged_grad, node_dims, preferredGradValueDType(forward_expr.nodes.at(node.lhs)));
            }
            break;

        // values [N, D...] reduced per segment to [B, D...] by offsets [B + 1]. The per-segment gradient goes back to each
        // value of its segment: a sum's and mean's to all of them (a segmented broadcast, divided by the length for the
        // mean), a min's and max's to the winners (which link the backward to the forward's values).
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX: {
            if (!node_reaches_requested_inputs.at(node.lhs)) {
                break;
            }
            const bool min_max = node.op == ExprOp::SEGMENTED_REDUCE_MIN || node.op == ExprOp::SEGMENTED_REDUCE_MAX;

            uint64_t batch_size = node.ragged_runtime_batch_size;
            uint64_t max_active_values = node.ragged_runtime_max_active_values;
            uint64_t elements_per_value = node.ragged_runtime_elements_per_value;
            std::vector<uint64_t> values_dims;
            std::vector<uint64_t> segment_dims;
            if (has_forward_dims) {
                values_dims = forward_node_dims.at(node.lhs);
                segment_dims = forward_node_dims.at(static_cast<uint32_t>(node_idx));
                const std::vector<uint64_t>& offsets_dims = forward_node_dims.at(node.rhs);
                if (values_dims.empty() || segment_dims.empty() || offsets_dims.size() != 1 || offsets_dims[0] == 0 ||
                    values_dims[0] == 0 || segment_dims[0] != offsets_dims[0] - 1) {
                    throw std::runtime_error(
                        "Segmented ragged reduction backward requires values [N,D...], output [B,D...], and offsets [B+1].");
                }
                batch_size = offsets_dims[0] - 1;
                max_active_values = values_dims[0];
                const uint64_t inferred_elements =
                    dimsNumelForRuntimeAlias(values_dims, "segmented reduction backward values") / values_dims[0];
                if (elements_per_value == 0) {
                    elements_per_value = inferred_elements;
                } else if (elements_per_value != inferred_elements) {
                    throw std::runtime_error("Segmented ragged reduction backward elements-per-value metadata mismatch.");
                }
            }

            if (batch_size == 0 || max_active_values == 0 || elements_per_value == 0) {
                if (allow_shape_deferred_placeholders) {
                    if (min_max) {
                        ctx.deferredShapePlaceholder(grad, {node.lhs}, {node.rhs}, {node.lhs});
                    } else {
                        ctx.deferredShapePlaceholder(grad, {node.lhs}, {node.rhs});
                    }
                    break;
                }
                throw std::runtime_error(
                    "Segmented ragged reduction backward requires ragged extent metadata or forward input dimensions.");
            }

            const uint32_t offsets = builder.forwardValue(node.rhs);
            const auto grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
            uint32_t segment_grad = grad;
            if (has_forward_dims) {
                segment_grad = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), segment_dims);
            } else {
                double constant_value = 0.0;
                if (builder.tryGetConstantLikeValue(grad, constant_value)) {
                    const std::vector<uint64_t> flat_segment_dims =
                        elements_per_value == 1 ? std::vector<uint64_t>{batch_size}
                                                : std::vector<uint64_t>{batch_size, elements_per_value};
                    segment_grad = builder.fill(constant_value, flat_segment_dims, grad_dtype);
                }
            }
            if (grad_dtype.has_value()) {
                segment_grad = builder.cast(segment_grad, grad_dtype.value());
            }

            const uint32_t per_value =
                min_max ? builder.segmentedReduceMinMaxBackward(node.op == ExprOp::SEGMENTED_REDUCE_MIN ? ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD
                                                                                                        : ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD,
                                                                // The forward's own input tensor, so backward links to the
                                                                // forward reduction's winners.
                                                                builder.retainedForwardValue(node.lhs),
                                                                segment_grad,
                                                                offsets,
                                                                batch_size,
                                                                max_active_values,
                                                                elements_per_value,
                                                                grad_dtype,
                                                                node.compute_dtype)
                        : builder.segmentedBroadcast(segment_grad,
                                                     offsets,
                                                     batch_size,
                                                     max_active_values,
                                                     elements_per_value,
                                                     node.op == ExprOp::SEGMENTED_REDUCE_MEAN,
                                                     grad_dtype);
            const uint32_t ragged_grad =
                builder.raggedValuewiseExtent(per_value, offsets, batch_size, max_active_values, elements_per_value, grad_dtype);
            const std::vector<uint64_t> child_dims = has_forward_dims
                ? values_dims
                : (elements_per_value == 1 ? std::vector<uint64_t>{max_active_values}
                                           : std::vector<uint64_t>{max_active_values, elements_per_value});
            addContributionToChild(node.lhs, ragged_grad, child_dims, grad_dtype);
            break;
        }

        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            throw std::runtime_error(
                "Thor expressions autodiff does not support second derivatives through segmented min/max backward yet.");

        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            throw std::runtime_error(
                "Thor expressions autodiff does not support second derivatives through scan min/max backward yet.");

        case ExprOp::SEGMENTED_BROADCAST: {
            if (!node_reaches_requested_inputs.at(node.lhs)) {
                break;
            }
            if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
                node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error("Segmented broadcast backward requires complete ragged extent metadata.");
            }

            const uint32_t offsets = builder.forwardValue(node.rhs);
            const auto grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
            const uint32_t grad_like_output =
                has_forward_dims ? shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx),
                                                           forward_node_dims.at(static_cast<uint32_t>(node_idx)))
                                 : grad;
            const ExprOp reduction_op = node.segmented_broadcast_normalize_by_length
                ? ExprOp::SEGMENTED_REDUCE_MEAN
                : ExprOp::SEGMENTED_REDUCE_SUM;
            uint32_t per_segment_grad = builder.segmentedReduce(grad_like_output,
                                                                offsets,
                                                                reduction_op,
                                                                node.ragged_runtime_batch_size,
                                                                node.ragged_runtime_max_active_values,
                                                                node.ragged_runtime_elements_per_value,
                                                                grad_dtype);
            if (grad_dtype.has_value()) {
                per_segment_grad = builder.cast(per_segment_grad, grad_dtype.value());
            }
            const std::vector<uint64_t> lhs_dims = has_forward_dims
                ? forward_node_dims.at(node.lhs)
                : (node.ragged_runtime_elements_per_value == 1
                       ? std::vector<uint64_t>{node.ragged_runtime_batch_size}
                       : std::vector<uint64_t>{node.ragged_runtime_batch_size, node.ragged_runtime_elements_per_value});
            addContributionToChild(node.lhs, per_segment_grad, lhs_dims, grad_dtype);
            break;
        }

        case ExprOp::SCAN:
        case ExprOp::SEGMENTED_SCAN: {
            if (!node_reaches_requested_inputs.at(node.lhs)) {
                break;
            }
            const std::vector<uint64_t> lhs_dims = has_forward_dims ? forward_node_dims.at(node.lhs) : node_dims;
            const uint32_t grad_like_output = shapeGradLikeNodeOutput(grad, static_cast<uint32_t>(node_idx), node_dims);
            const auto lhs_grad_dtype = preferredGradValueDType(forward_expr.nodes.at(node.lhs));
            uint32_t segmented_offsets = UINT32_MAX;
            if (node.op == ExprOp::SEGMENTED_SCAN) {
                segmented_offsets = builder.forwardValue(node.rhs);
            }

            uint32_t dx;
            if (node.scan_op == ScanOp::Sum) {
                if (node.op == ExprOp::SEGMENTED_SCAN) {
                    dx = builder.segmentedScan(grad_like_output,
                                               segmented_offsets,
                                               ScanOp::Sum,
                                               node.scan_mode,
                                               !node.scan_reverse,
                                               lhs_grad_dtype,
                                               node.ragged_runtime_batch_size,
                                               node.ragged_runtime_max_active_values,
                                               node.ragged_runtime_elements_per_value);
                } else {
                    dx = builder.scan(grad_like_output,
                                      ScanOp::Sum,
                                      node.scan_mode,
                                      node.scan_axis,
                                      !node.scan_reverse,
                                      lhs_grad_dtype);
                }
            } else if (node.scan_op == ScanOp::Min || node.scan_op == ScanOp::Max) {
                const ExprOp backward_op = node.op == ExprOp::SEGMENTED_SCAN
                    ? (node.scan_op == ScanOp::Min ? ExprOp::SEGMENTED_SCAN_MIN_BACKWARD : ExprOp::SEGMENTED_SCAN_MAX_BACKWARD)
                    : (node.scan_op == ScanOp::Min ? ExprOp::SCAN_MIN_BACKWARD : ExprOp::SCAN_MAX_BACKWARD);
                // dy as it arrives and dx in x's gradient dtype, as the sum scan's backward: the kernel converts
                // both (ScanMinMaxBackward.h), so no cast is needed.
                dx = builder.scanMinMaxBackward(backward_op,
                                                builder.forwardValue(node.lhs),
                                                grad_like_output,
                                                segmented_offsets,
                                                node.scan_mode,
                                                node.scan_axis,
                                                node.scan_reverse,
                                                lhs_grad_dtype,
                                                node.op == ExprOp::SEGMENTED_SCAN ? node.ragged_runtime_batch_size : 0,
                                                node.op == ExprOp::SEGMENTED_SCAN ? node.ragged_runtime_max_active_values : 0,
                                                node.op == ExprOp::SEGMENTED_SCAN ? node.ragged_runtime_elements_per_value : 1);
            } else {
                throw std::runtime_error("Thor expressions autodiff currently supports backward only for sum/min/max scan.");
            }

            if (node.op == ExprOp::SEGMENTED_SCAN && node.ragged_runtime_batch_size != 0) {
                if (node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
                    throw std::runtime_error("Segmented scan autodiff encountered incomplete ragged runtime-extent metadata.");
                }
                dx = builder.raggedValuewiseExtent(dx,
                                                   segmented_offsets,
                                                   node.ragged_runtime_batch_size,
                                                   node.ragged_runtime_max_active_values,
                                                   node.ragged_runtime_elements_per_value,
                                                   lhs_grad_dtype);
            }

            addContributionToChild(node.lhs, dx, lhs_dims);
            break;
        }

        default:
            throw std::logic_error("segmentedVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

void einsumVjp(VjpContext& ctx,
               int64_t node_idx,
               const ExprNode& node,
               uint32_t grad,
               const std::vector<uint64_t>& node_dims) {
    (void)node_dims;
    switch (node.op) {
        case ExprOp::EINSUM: {
            if (!ctx.node_reaches_requested_inputs.at(static_cast<size_t>(node_idx))) {
                break;
            }
            // The backward reads every forward operand (the others to contract, its own for its dims), never the
            // forward's result.
            std::vector<uint32_t> operands;
            operands.reserve(node.operand_list_nodes.size());
            for (const uint32_t operand : node.operand_list_nodes) {
                operands.push_back(ctx.builder.forwardValue(operand));
            }
            for (uint32_t i = 0; i < node.operand_list_nodes.size(); ++i) {
                const uint32_t child = node.operand_list_nodes[i];
                if (!ctx.node_reaches_requested_inputs.at(child)) {
                    continue;
                }
                const ExprNode& child_node = ctx.forward_expr.nodes.at(child);
                const uint32_t operand_grad =
                    ctx.builder.einsumBackward(node, i, grad, operands, preferredGradValueDType(child_node));
                const std::vector<uint64_t> child_dims =
                    ctx.has_forward_dims ? ctx.forward_node_dims.at(child) : std::vector<uint64_t>{};
                ctx.addContributionToChild(child, operand_grad, child_dims);
            }
            break;
        }
        case ExprOp::EINSUM_BACKWARD:
            throw std::runtime_error("The gradient of an einsum's gradient (a second-order einsum gradient) is not supported.");
        default:
            throw std::logic_error("einsumVjp received an op outside the einsum family.");
    }
}

void cudaKernelVjp(VjpContext& ctx,
                   int64_t node_idx,
                   const ExprNode& node,
                   uint32_t grad,
                   const std::vector<uint64_t>& node_dims) {
    BackwardGraphBuilder& builder = ctx.builder;
    const PhysicalExpression& forward_expr = ctx.forward_expr;
    const std::vector<std::vector<uint64_t>>& forward_node_dims = ctx.forward_node_dims;
    const bool has_forward_dims = ctx.has_forward_dims;
    const std::vector<bool>& node_reaches_requested_inputs = ctx.node_reaches_requested_inputs;

    switch (node.op) {
        case ExprOp::CUDA_KERNEL_OUTPUT: {
            if (!node_reaches_requested_inputs.at(static_cast<size_t>(node_idx))) {
                break;
            }
            if (node.cuda_kernel_spec_index >= forward_expr.cuda_kernel_expressions.size() ||
                !forward_expr.cuda_kernel_expressions[node.cuda_kernel_spec_index]) {
                throw std::runtime_error("CudaKernelExpression autodiff node references an invalid kernel spec.");
            }
            const CudaKernelExpression& forward_kernel = *forward_expr.cuda_kernel_expressions[node.cuda_kernel_spec_index];
            if (node.cuda_kernel_output_index >= forward_kernel.outputs().size() ||
                node.operand_list_nodes.size() != forward_kernel.inputs().size()) {
                throw std::runtime_error("CudaKernelExpression autodiff node has invalid ABI metadata.");
            }
            const std::string& forward_output_name = forward_kernel.outputs()[node.cuda_kernel_output_index].name;
            const CudaKernelExpression::BackwardSpec* backward = forward_kernel.backwardSpecForOutput(forward_output_name);
            if (backward == nullptr || !backward->kernel) {
                throw std::runtime_error("CudaKernelExpression '" + forward_kernel.name() + "' output '" + forward_output_name +
                                         "' participates in backpropagation but has no explicit backward kernel. Declare one with "
                                         "CudaKernelExpression::Builder::backward(...).");
            }

            std::unordered_map<std::string, size_t> forward_input_index_by_name;
            for (size_t input_idx = 0; input_idx < forward_kernel.inputs().size(); ++input_idx) {
                forward_input_index_by_name.emplace(forward_kernel.inputs()[input_idx].name, input_idx);
            }

            // A custom backward kernel can explicitly consume a ragged upstream gradient by also
            // receiving the canonical offsets tensor that defines that gradient's active prefix.
            // Keep the compiler's generic stage-boundary guard strict: unwrap the valuewise extent
            // only for a kernel whose declared forward inputs include that exact offsets INPUT, then
            // restore the same extent on backward outputs declared outputLike(dY). This is the
            // consumer-responsibility contract used by the fused ragged dropout post-op: the kernel
            // bounds every read/write by offsets[-1], while downstream gradient expressions retain
            // the partition metadata needed to avoid capacity-tail reads.
            std::optional<RaggedGradientExtent> custom_backward_ragged_extent;
            uint32_t custom_backward_upstream_grad = grad;
            const ExprNode& upstream_grad_node = builder.node(grad);
            if (upstream_grad_node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
                if (upstream_grad_node.lhs == UINT32_MAX || upstream_grad_node.rhs == UINT32_MAX ||
                    upstream_grad_node.ragged_runtime_batch_size == 0 ||
                    upstream_grad_node.ragged_runtime_max_active_values == 0 ||
                    upstream_grad_node.ragged_runtime_elements_per_value == 0) {
                    throw std::runtime_error(
                        "CudaKernelExpression backward received malformed ragged upstream-gradient metadata.");
                }
                const ExprNode& offsets_node = builder.node(upstream_grad_node.rhs);
                if (offsets_node.op != ExprOp::INPUT) {
                    throw std::runtime_error(
                        "CudaKernelExpression ragged backward requires canonical direct-input offsets.");
                }

                bool kernel_receives_matching_offsets = false;
                for (const auto& backward_input : backward->kernel->inputs()) {
                    if (backward_input.name == backward->upstream_gradient_input_name) {
                        continue;
                    }
                    auto forward_input_it = forward_input_index_by_name.find(backward_input.name);
                    if (forward_input_it == forward_input_index_by_name.end()) {
                        continue;
                    }
                    const uint32_t forward_input_node = node.operand_list_nodes[forward_input_it->second];
                    if (forward_input_node >= forward_expr.nodes.size()) {
                        throw std::runtime_error(
                            "CudaKernelExpression ragged backward offsets candidate is out of range.");
                    }
                    const ExprNode& forward_input = forward_expr.nodes[forward_input_node];
                    if (forward_input.op == ExprOp::INPUT && forward_input.input_slot == offsets_node.input_slot) {
                        kernel_receives_matching_offsets = true;
                        break;
                    }
                }

                if (kernel_receives_matching_offsets) {
                    custom_backward_ragged_extent = RaggedGradientExtent{
                        .offsetsNode = upstream_grad_node.rhs,
                        .offsetsInputSlot = offsets_node.input_slot,
                        .source = upstream_grad_node.ragged_runtime_extent_source,
                        .batchSize = upstream_grad_node.ragged_runtime_batch_size,
                        .maxActiveValues = upstream_grad_node.ragged_runtime_max_active_values,
                        .elementsPerValue = upstream_grad_node.ragged_runtime_elements_per_value,
                    };
                    custom_backward_upstream_grad = upstream_grad_node.lhs;
                }
            }

            std::unordered_map<std::string, uint32_t> backward_input_nodes;
            backward_input_nodes.reserve(backward->kernel->inputs().size());
            std::unordered_map<std::string, std::vector<uint64_t>> backward_input_shapes;
            for (const auto& backward_input : backward->kernel->inputs()) {
                if (backward_input.name == backward->upstream_gradient_input_name) {
                    backward_input_nodes.emplace(backward_input.name, custom_backward_upstream_grad);
                    if (has_forward_dims) {
                        backward_input_shapes.emplace(backward_input.name, node_dims);
                    }
                    continue;
                }
                auto forward_input_it = forward_input_index_by_name.find(backward_input.name);
                if (forward_input_it == forward_input_index_by_name.end()) {
                    throw std::runtime_error("CudaKernelExpression backward kernel contains an input that does not bind to a forward "
                                             "kernel input: " + backward_input.name);
                }
                const uint32_t forward_input_node = node.operand_list_nodes[forward_input_it->second];
                backward_input_nodes.emplace(backward_input.name, builder.forwardValue(forward_input_node));
                if (has_forward_dims) {
                    backward_input_shapes.emplace(backward_input.name, forward_node_dims.at(forward_input_node));
                }
            }

            const std::unordered_map<std::string, uint32_t> backward_outputs =
                builder.cudaKernel(*backward->kernel, backward_input_nodes);
            std::unordered_map<std::string, std::vector<uint64_t>> backward_output_shapes;
            if (has_forward_dims) {
                const auto inferred = backward->kernel->inferOutputShapesFromInputShapes(backward_input_shapes);
                for (size_t output_idx = 0; output_idx < backward->kernel->outputs().size(); ++output_idx) {
                    backward_output_shapes.emplace(backward->kernel->outputs()[output_idx].name, inferred[output_idx]);
                }
            }

            for (const auto& [backward_output_name, forward_input_name] : backward->input_gradients) {
                auto forward_input_it = forward_input_index_by_name.find(forward_input_name);
                if (forward_input_it == forward_input_index_by_name.end()) {
                    throw std::runtime_error("CudaKernelExpression backward gradient mapping references unknown forward input: " +
                                             forward_input_name);
                }
                const uint32_t forward_input_node = node.operand_list_nodes[forward_input_it->second];
                if (!node_reaches_requested_inputs.at(forward_input_node)) {
                    continue;
                }
                auto backward_output_it = backward_outputs.find(backward_output_name);
                if (backward_output_it == backward_outputs.end()) {
                    throw std::runtime_error("CudaKernelExpression backward gradient mapping references unknown backward output: " +
                                             backward_output_name);
                }
                if (has_forward_dims) {
                    const auto shape_it = backward_output_shapes.find(backward_output_name);
                    if (shape_it == backward_output_shapes.end() || shape_it->second != forward_node_dims.at(forward_input_node)) {
                        throw std::runtime_error("CudaKernelExpression backward output '" + backward_output_name +
                                                 "' must have exactly the shape of forward input '" + forward_input_name + "'.");
                    }
                }
                uint32_t backward_contribution = backward_output_it->second;
                if (custom_backward_ragged_extent.has_value()) {
                    const auto backward_output_spec_it = std::find_if(
                        backward->kernel->outputs().begin(),
                        backward->kernel->outputs().end(),
                        [&](const CudaKernelExpression::OutputParamSpec& output) {
                            return output.name == backward_output_name;
                        });
                    if (backward_output_spec_it == backward->kernel->outputs().end()) {
                        throw std::runtime_error(
                            "CudaKernelExpression backward output metadata disappeared while propagating ragged extent.");
                    }
                    if (backward_output_spec_it->like_input_name == backward->upstream_gradient_input_name) {
                        const RaggedGradientExtent& extent = custom_backward_ragged_extent.value();
                        backward_contribution = builder.raggedValuewiseExtent(
                            backward_contribution,
                            extent.offsetsNode,
                            extent.batchSize,
                            extent.maxActiveValues,
                            extent.elementsPerValue,
                            preferredGradValueDType(forward_expr.nodes.at(forward_input_node)),
                            extent.source);
                    }
                }
                builder.addContribution(forward_input_node, backward_contribution);
            }
            break;
        }

        default:
            throw std::logic_error("cudaKernelVjp received an op outside its family: " + opName(node.op) + ".");
    }
}

}  // namespace ThorImplementation::autodiff_detail

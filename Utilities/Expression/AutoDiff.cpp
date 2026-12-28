#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/TensorRequirements.h"
#include "Utilities/Expression/AutoDiffForwardDims.h"
#include "Utilities/Expression/AutoDiffVjp.h"
#include "Utilities/Expression/BackwardGraphBuilder.h"
#include "Utilities/Expression/DirectConv1dStage.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/StampedEquation.h"

namespace ThorImplementation {

using namespace autodiff_detail;

namespace {

std::optional<DataType> attentionBackwardBiasOnlyDType(const BackwardGraphBuilder& builder, uint32_t node_idx) {
    const ExprNode& node = builder.node(node_idx);
    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS) {
        if (!node.output_dtype.has_value()) {
            return std::nullopt;
        }
        return node.output_dtype.value();
    }

    if (node.op == ExprOp::REDUCE_SUM) {
        return attentionBackwardBiasOnlyDType(builder, node.lhs);
    }

    if (node.op != ExprOp::ADD) {
        return std::nullopt;
    }

    const auto lhs_dtype = attentionBackwardBiasOnlyDType(builder, node.lhs);
    if (!lhs_dtype.has_value()) {
        return std::nullopt;
    }
    const auto rhs_dtype = attentionBackwardBiasOnlyDType(builder, node.rhs);
    if (!rhs_dtype.has_value() || rhs_dtype.value() != lhs_dtype.value()) {
        return std::nullopt;
    }
    return lhs_dtype.value();
}

struct GradientAccumulationPolicy {
    bool accumulate_all_requested = false;
    GradientAccumulationTargets accumulate_wrt_names;

    bool accumulates(const std::string& wrt_name) const {
        return accumulate_all_requested || accumulate_wrt_names.contains(wrt_name);
    }
};

GradientAccumulationPolicy allOrNoneGradientAccumulationPolicy(bool accumulate_grad_outputs) {
    GradientAccumulationPolicy policy;
    policy.accumulate_all_requested = accumulate_grad_outputs;
    return policy;
}

GradientAccumulationPolicy selectiveGradientAccumulationPolicy(
    const GradientAccumulationTargets& accumulate_wrt_names) {
    GradientAccumulationPolicy policy;
    policy.accumulate_wrt_names = accumulate_wrt_names;
    return policy;
}

void validateGradientAccumulationPolicy(const std::vector<std::string>& normalized_wrt,
                                        const GradientAccumulationPolicy& policy) {
    if (policy.accumulate_all_requested) {
        return;
    }

    std::unordered_set<std::string> requested(normalized_wrt.begin(), normalized_wrt.end());
    for (const std::string& accumulate_name : policy.accumulate_wrt_names) {
        if (!requested.contains(accumulate_name)) {
            throw std::runtime_error(
                "Selective gradient accumulation target is not among the requested wrt inputs: " + accumulate_name);
        }
    }
}

std::optional<std::unordered_map<std::string, std::string>> normalizeUpstreamInputNamesByOutput(
    const PhysicalOutputs& forward_outputs, const std::optional<std::string>& upstream_input_name) {
    if (!upstream_input_name.has_value()) {
        return std::nullopt;
    }

    if (forward_outputs.outputs.size() != 1) {
        throw std::runtime_error("compileBackward single upstream input name overload only supports exactly one forward output.");
    }

    if (upstream_input_name->empty()) {
        throw std::runtime_error("compileBackward explicit upstream input name cannot be empty.");
    }

    const PhysicalExpression& forward_expr = *forward_outputs.expr;
    for (const NamedInput& input : forward_expr.inputs) {
        if (input.name == upstream_input_name.value()) {
            throw std::runtime_error("compileBackward explicit upstream input name collides with an existing forward input: " +
                                     upstream_input_name.value());
        }
    }

    return std::unordered_map<std::string, std::string>{{forward_outputs.outputs[0].name, upstream_input_name.value()}};
}

std::optional<std::unordered_map<std::string, std::string>> normalizeUpstreamInputNamesByOutput(
    const PhysicalOutputs& forward_outputs, const std::unordered_map<std::string, std::string>& upstream_input_names_by_output) {
    if (!forward_outputs.expr) {
        throw std::runtime_error("compileBackward upstream-input validation requires non-null forward expr.");
    }

    const PhysicalExpression& forward_expr = *forward_outputs.expr;
    std::unordered_set<std::string> valid_output_names;
    valid_output_names.reserve(forward_outputs.outputs.size());
    for (const NamedOutput& output : forward_outputs.outputs) {
        valid_output_names.insert(output.name);
    }

    for (const auto& [output_name, upstream_name] : upstream_input_names_by_output) {
        if (!valid_output_names.contains(output_name)) {
            throw std::runtime_error("compileBackward explicit upstream map contains unknown forward output: " + output_name);
        }
        if (upstream_name.empty()) {
            throw std::runtime_error("compileBackward explicit upstream input name cannot be empty for output: " + output_name);
        }
        for (const NamedInput& input : forward_expr.inputs) {
            if (input.name == upstream_name) {
                throw std::runtime_error("compileBackward explicit upstream input name collides with an existing forward input: " +
                                         upstream_name);
            }
        }
    }

    return upstream_input_names_by_output;
}

}  // namespace


static PhysicalOutputs buildFlatBackwardOutputsImpl(const PhysicalOutputs& forward_outputs,
                                         const std::vector<std::string>& wrt_names,
                                         const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
                                         const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
                                         const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
                                         const GradientAccumulationPolicy& accumulation_policy,
                                         bool allow_shape_deferred_placeholders = false,
                                         const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr,
                                         std::vector<ForwardValueRequirement>* forward_value_requirements = nullptr,
                                         const std::string& saved_forward_input_name_qualifier = {},
                                         std::vector<EmbeddingTableGradientRoute>* embedding_table_gradient_routes = nullptr) {
    if (!forward_outputs.expr) {
        throw std::runtime_error("buildBackwardOutputs requires non-null forward_outputs.expr.");
    }

    const PhysicalExpression& forward_expr = *forward_outputs.expr;
    for (const NamedOutput& forward_output : forward_outputs.outputs) {
        if (forward_output.node_idx >= forward_expr.nodes.size()) {
            throw std::runtime_error("Forward output node index is out of range in buildBackwardOutputs.");
        }
    }

    const std::vector<std::string> normalized_wrt = normalizeBackwardWrtNames(forward_outputs, wrt_names);

    const std::vector<std::vector<uint64_t>> forward_node_dims = inferForwardNodeDims(forward_expr, forward_input_dims);
    const bool has_forward_dims = !forward_node_dims.empty();
    const std::vector<bool> node_reaches_requested_inputs = computeGradientReach(forward_expr, normalized_wrt);

    const bool has_explicit_upstream_seeds = upstream_input_names_by_output.has_value();

    if (forward_outputs.outputs.size() > 1 && !has_explicit_upstream_seeds) {
        throw std::runtime_error(
            "buildBackwardOutputs for multi-output forward equations requires an explicit upstream seed map. The map may be partial "
            "when some outputs have no incoming gradient.");
    }

    if (has_explicit_upstream_seeds && upstream_input_names_by_output->empty()) {
        throw std::runtime_error("buildBackwardOutputs explicit upstream seed map must contain at least one forward output.");
    }

    BackwardGraphBuilder builder(
        forward_expr, saved_forward_value_input_names, forward_value_requirements, saved_forward_input_name_qualifier);
    builder.setPublicForwardOutputs(forward_outputs.outputs);
    builder.initializeAdjoints();

    for (const NamedOutput& forward_output : forward_outputs.outputs) {
        uint32_t output_seed = UINT32_MAX;
        if (has_explicit_upstream_seeds) {
            auto upstream_it = upstream_input_names_by_output->find(forward_output.name);
            if (upstream_it != upstream_input_names_by_output->end()) {
                std::optional<DataType> upstream_dtype;
                if (upstream_input_dtypes_by_output.has_value()) {
                    auto dtype_it = upstream_input_dtypes_by_output->find(forward_output.name);
                    if (dtype_it == upstream_input_dtypes_by_output->end()) {
                        throw std::runtime_error(
                            "buildBackwardOutputs received an upstream gradient input without its runtime dtype for output: " +
                            forward_output.name);
                    }
                    upstream_dtype = dtype_it->second;
                }
                output_seed = builder.input(upstream_it->second, upstream_dtype);
            }

            if (output_seed == UINT32_MAX) {
                // A partial explicit upstream map means this forward output did not receive
                // an incoming gradient, so it contributes nothing to the requested wrt gradients.
                continue;
            }
        } else {
            output_seed = builder.scalar(1.0);
        }
        builder.addContribution(forward_output.node_idx, output_seed);
    }

    // The table gradients EMBEDDING_LOOKUP's rule routes to the embedding backward, when the caller takes the route.
    std::vector<EmbeddingLookupTableGradient> embedding_lookup_table_gradients;

    VjpContext ctx{builder,
                   forward_expr,
                   forward_node_dims,
                   has_forward_dims,
                   node_reaches_requested_inputs,
                   allow_shape_deferred_placeholders,
                   embedding_table_gradient_routes != nullptr ? &embedding_lookup_table_gradients : nullptr};

    // Reverse processing is node-index based: each physical forward node is
    // visited at most once, after all later consumers have had a chance to add
    // into node_grads[node_idx]. Some VJP rules legitimately emit several
    // sibling backward values during this one visit (MATMUL dX/dW, RMSNorm
    // dX/dScale, Attention dQ/dK/dV/dBias); that is one producer VJP, not one
    // VJP per downstream consumer.
    for (int64_t node_idx = static_cast<int64_t>(forward_expr.nodes.size()) - 1; node_idx >= 0; --node_idx) {
        const auto& grad_opt = builder.gradOf(static_cast<uint32_t>(node_idx));
        // A node that reaches no requested input has no gradient to pass on. Its rule must not run: rules read and
        // retain forward values (and refuse some forms) before asking which operands reach, so a seeded output that
        // only feeds other inputs' gradients would retain forward tensors nothing reads.
        if (!grad_opt.has_value() || !node_reaches_requested_inputs.at(static_cast<size_t>(node_idx))) {
            continue;
        }

        const uint32_t raw_grad = grad_opt.value();
        const ExprNode& node = forward_expr.nodes[static_cast<size_t>(node_idx)];
        const std::vector<uint64_t> node_dims =
            has_forward_dims ? forward_node_dims.at(static_cast<size_t>(node_idx)) : std::vector<uint64_t>{};
        const bool node_uses_upstream_grad = !isInputOp(node.op) && node.op != ExprOp::SCALAR_FP;
        const uint32_t grad = node_uses_upstream_grad
                                  ? ctx.shapeGradLikeNodeOutput(raw_grad, static_cast<uint32_t>(node_idx), node_dims)
                                  : raw_grad;

        // An activation whose result the caller has at hand (gradientAtResultInputNames): its operations' own rules, which
        // read its operand, do not run.
        if (builder.isSavedByName(static_cast<uint32_t>(node_idx))) {
            if (const std::optional<GradientAtResult> at_result = gradientAtResult(forward_expr, static_cast<uint32_t>(node_idx), node.output_dtype)) {
                gradientAtResultVjp(ctx, node_idx, *at_result, grad, node_dims);
                continue;
            }
        }

        // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
        switch (node.op) {
            case ExprOp::INPUT:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
            case ExprOp::FILL:
                // Like a scalar literal, a filled tensor has no parents to differentiate.
                break;

            case ExprOp::RAGGED_VALUEWISE_EXTENT:
            case ExprOp::SEGMENTED_REDUCE_SUM:
            case ExprOp::SEGMENTED_REDUCE_MEAN:
            case ExprOp::SEGMENTED_REDUCE_MIN:
            case ExprOp::SEGMENTED_REDUCE_MAX:
            case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            case ExprOp::SEGMENTED_BROADCAST:
            case ExprOp::SCAN:
            case ExprOp::SEGMENTED_SCAN:
            case ExprOp::SCAN_MIN_BACKWARD:
            case ExprOp::SCAN_MAX_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
                segmentedVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::ADD:
            case ExprOp::SUB:
            case ExprOp::MUL:
            case ExprOp::DIV:
            case ExprOp::NEG:
            case ExprOp::ABS:
            case ExprOp::DROPOUT:
            case ExprOp::SCALE_GRADIENT:
            case ExprOp::WHERE:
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
            case ExprOp::CAST:
            case ExprOp::FP8_QUANTIZE_BLOCKS:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::POW:
            case ExprOp::MIN:
            case ExprOp::MAX:
                elementwiseVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::SIN:
            case ExprOp::COS:
            case ExprOp::TAN:
            case ExprOp::ASIN:
            case ExprOp::ACOS:
            case ExprOp::ATAN:
            case ExprOp::SINH:
            case ExprOp::COSH:
            case ExprOp::ASINH:
            case ExprOp::ACOSH:
            case ExprOp::ATANH:
            case ExprOp::ERF:
            case ExprOp::ERFC:
            case ExprOp::ERFCX:
            case ExprOp::ERFINV:
            case ExprOp::ERFCINV:
            case ExprOp::TGAMMA:
            case ExprOp::LGAMMA:
            case ExprOp::DIGAMMA:
            case ExprOp::EXP:
            case ExprOp::EXPM1:
            case ExprOp::EXP2:
            case ExprOp::EXP10:
            case ExprOp::LN:
            case ExprOp::LOG1P:
            case ExprOp::LOG2:
            case ExprOp::LOG10:
            case ExprOp::SQRT:
            case ExprOp::TANH:
            case ExprOp::NORMCDF:
            case ExprOp::SIGMOID:
                unaryMathVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::TRANSPOSE:
            case ExprOp::RESHAPE:
            case ExprOp::STRIDED_VIEW:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
            case ExprOp::BROADCAST_TO:
            case ExprOp::STRIDED_VIEW_BACKWARD:
            case ExprOp::EMBEDDING_LOOKUP:
            case ExprOp::TAKE_ALONG_AXIS:
            case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
            case ExprOp::POOL:
            case ExprOp::POOL_BACKWARD:
            case ExprOp::UPSAMPLE:
            case ExprOp::UPSAMPLE_BACKWARD:
                shapeVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::CUDA_KERNEL_OUTPUT:
                cudaKernelVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::EINSUM:
            case ExprOp::EINSUM_BACKWARD:
                einsumVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::ROPE:
            case ExprOp::SOFTMAX:
            case ExprOp::RAGGED_SOFTMAX_BACKWARD:
            case ExprOp::RMSNORM:
            case ExprOp::LAYERNORM:
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE:
                normalizationVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::REDUCE_SUM:
            case ExprOp::REDUCE_AVG:
            case ExprOp::REDUCE_SUM_SQUARES:
            case ExprOp::REDUCE_NORM2:
            case ExprOp::REDUCE_PROD:
            case ExprOp::REDUCE_NORM1:
            case ExprOp::REDUCE_MIN:
            case ExprOp::REDUCE_MAX:
            case ExprOp::REDUCE_ARGMIN:
            case ExprOp::REDUCE_ARGMAX:
            case ExprOp::REDUCE_MIN_BACKWARD:
            case ExprOp::REDUCE_MAX_BACKWARD:
                reductionVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::FP8_BLOCKS_ALONG_ROWS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
            case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
            case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
                throw std::runtime_error("An FP8 block copy or its scales (Expression::fp8BlockCopy / fp8BlockScales, or the planner's "
                                         "Fp8BlockLowering.h) is not differentiable: a reading layer's gradient reaches the matrix itself.");

            case ExprOp::MATMUL:
            case ExprOp::CONV2D:
            case ExprOp::CONV3D:
            case ExprOp::GEMM:
            case ExprOp::DIRECT_CONV1D:
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            case ExprOp::DIRECT_CONVND:
            case ExprOp::DIRECT_CONVND_BACKWARD_X:
            case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            case ExprOp::CONV2D_BACKWARD_DATA:
            case ExprOp::CONV2D_BACKWARD_FILTER:
            case ExprOp::CONV3D_BACKWARD_DATA:
            case ExprOp::CONV3D_BACKWARD_FILTER:
                matmulConvolutionVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::ATTENTION:
            case ExprOp::ATTENTION_BACKWARD_Q:
            case ExprOp::ATTENTION_BACKWARD_K:
            case ExprOp::ATTENTION_BACKWARD_V:
            case ExprOp::ATTENTION_BACKWARD_BIAS:
                attentionVjp(ctx, node_idx, node, grad, node_dims);
                break;

        }
    }

    // INPUT is the intentional identity exception to executing producers.
    // Several distinct physical INPUT nodes may bind the same external slot;
    // their node-index adjoints are therefore aggregated below into one public
    // <input>_grad. Runtime/executing producer identity remains node-based.
    std::unordered_map<uint32_t, uint32_t> first_input_node_by_slot;
    for (uint32_t i = 0; i < forward_expr.nodes.size(); ++i) {
        const ExprNode& node = forward_expr.nodes[i];
        if (node.op == ExprOp::INPUT && !first_input_node_by_slot.contains(node.input_slot)) {
            first_input_node_by_slot.emplace(node.input_slot, i);
        }
    }

    struct PendingBackwardOutput {
        std::string name;
        uint32_t node_idx;
        std::optional<DataType> target_output_dtype;
        bool require_distinct_storage = false;
    };

    std::vector<PendingBackwardOutput> pending_outputs;
    pending_outputs.reserve(normalized_wrt.size());

    // The routed table gradients by the table's input slot, and the routed wrts in wrt order (the wrt's name and its
    // index in embedding_lookup_table_gradients).
    std::unordered_map<uint32_t, std::vector<size_t>> lookup_table_gradients_by_slot;
    for (size_t i = 0; i < embedding_lookup_table_gradients.size(); ++i) {
        const uint32_t table_slot = forward_expr.nodes.at(embedding_lookup_table_gradients[i].table_node).input_slot;
        lookup_table_gradients_by_slot[table_slot].push_back(i);
    }
    std::vector<std::pair<std::string, size_t>> routed_tables;

    // Some expressions legitimately produce the same mathematical gradient value for
    // multiple requested inputs. A residual add is the simplest case: d(lhs + rhs)
    // / d lhs and d rhs are the same upstream tensor. Keep the mathematical graph
    // shared and communicate only the public output-ownership requirement:
    // require_distinct_storage is a stamped output-materialization concern.
    std::unordered_set<uint32_t> emittedRawGradientNodes;

    for (const std::string& wrt_name : normalized_wrt) {
        uint32_t slot = UINT32_MAX;
        for (const NamedInput& input : forward_expr.inputs) {
            if (input.name == wrt_name) {
                slot = input.slot;
                break;
            }
        }
        if (slot == UINT32_MAX) {
            throw std::runtime_error("Requested gradient input slot not found for input: " + wrt_name);
        }

        auto first_it = first_input_node_by_slot.find(slot);
        if (first_it == first_input_node_by_slot.end()) {
            throw std::runtime_error("No INPUT node found for requested gradient input: " + wrt_name);
        }

        const ExprNode& forward_input_node = forward_expr.nodes.at(first_it->second);
        std::optional<DataType> grad_dtype = preferredGradValueDType(forward_input_node);
        const std::string grad_output_name = wrt_name + "_grad";

        std::optional<uint32_t> total_grad;
        bool require_distinct_storage = false;
        for (uint32_t i = 0; i < forward_expr.nodes.size(); ++i) {
            const ExprNode& node = forward_expr.nodes[i];
            if (node.op != ExprOp::INPUT || node.input_slot != slot) {
                continue;
            }

            const auto& grad_opt = builder.gradOf(i);
            if (!grad_opt.has_value()) {
                continue;
            }

            total_grad = total_grad.has_value() ? std::optional<uint32_t>(builder.add(total_grad.value(), grad_opt.value()))
                                                : std::optional<uint32_t>(grad_opt.value());
        }

        const bool accumulate_grad_output = accumulation_policy.accumulates(wrt_name);
        if (const auto routed_it = lookup_table_gradients_by_slot.find(slot); routed_it != lookup_table_gradients_by_slot.end()) {
            // A table whose gradient goes to the embedding backward: it has no dense `<wrt>_grad` output.
            if (routed_it->second.size() != 1) {
                throw std::runtime_error("Thor expressions autodiff does not support the gradient of a table that more than one "
                                         "EMBEDDING_LOOKUP reads yet: " + wrt_name);
            }
            if (total_grad.has_value()) {
                throw std::runtime_error("Thor expressions autodiff does not support the gradient of an EMBEDDING_LOOKUP's table "
                                         "that the expression also uses outside the lookup yet: " + wrt_name);
            }
            if (accumulate_grad_output) {
                throw std::runtime_error("Thor expressions autodiff does not support accumulating into the gradient of an "
                                         "EMBEDDING_LOOKUP's table yet: " + wrt_name);
            }
            routed_tables.emplace_back(wrt_name, routed_it->second.front());
            continue;
        }
        if (!total_grad.has_value()) {
            if (accumulate_grad_output) {
                total_grad = builder.input(grad_output_name, grad_dtype);
            } else if (has_forward_dims) {
                // This is a genuine mathematical zero: the requested forward input
                // has no gradient contribution. Unlike the removed terminal dtype
                // coercion, the zero is the value of dOutput/dInput itself.
                total_grad = builder.fill(0.0, forward_node_dims.at(first_it->second), grad_dtype);
            } else {
                const uint32_t input_clone = builder.forwardValue(first_it->second);
                total_grad = builder.mul(input_clone, builder.scalar(0.0));
            }
        } else if (accumulate_grad_output) {
            total_grad = builder.add(builder.input(grad_output_name, grad_dtype), total_grad.value());
        } else {
            const auto dbias_only_dtype = attentionBackwardBiasOnlyDType(builder, total_grad.value());
            if (dbias_only_dtype.has_value()) {
                // cuDNN SDPA backward produces dBias in the Q/input dtype, not the additive-bias tensor dtype.
                // When the public bias_grad is composed only from attention dBias outputs, keep the terminal dtype
                // there so same-plan duplicated/merged attention expressions do not promote back to the FP32 bias
                // tensor dtype and force an unnecessary down-conversion for callers that want cuDNN's native dBias.
                grad_dtype = dbias_only_dtype.value();
            }

            const uint32_t raw_grad = total_grad.value();
            if (!emittedRawGradientNodes.insert(raw_grad).second) {
                // The named outputs are mathematically identical, but callers historically
                // receive independent gradient tensors. Preserve that ownership contract
                // without manufacturing WHERE(g, g) solely to obtain a second node id.
                require_distinct_storage = true;
            }
        }

        // Output storage dtype is a physical materialization requirement, not part of
        // the mathematical backward graph. The compiler lowers this contract locally,
        // so the named output points directly at the mathematical gradient value.
        const uint32_t terminal_grad = total_grad.value();

        pending_outputs.push_back(PendingBackwardOutput{
            .name = grad_output_name,
            .node_idx = terminal_grad,
            .target_output_dtype = grad_dtype,
            .require_distinct_storage = require_distinct_storage,
        });
    }

    PhysicalOutputs backward_outputs;
    backward_outputs.expr = std::make_shared<PhysicalExpression>(builder.takeExpression());

    // Each routed table's lookup gradient: the backward input it already is (an upstream gradient), or one more
    // backward output, stored in the lookup output's gradient dtype (as an Embedding layer's error input is), so the
    // caller can allocate it.
    for (const auto& [wrt_name, gradient_idx] : routed_tables) {
        const EmbeddingLookupTableGradient& table_gradient = embedding_lookup_table_gradients[gradient_idx];
        auto inputNameOfSlot = [](const PhysicalExpression& expr, uint32_t slot) -> std::string {
            for (const NamedInput& input : expr.inputs) {
                if (input.slot == slot) return input.name;
            }
            throw std::runtime_error("AutoDiff EMBEDDING_LOOKUP table gradient names an input slot its expression does not have.");
        };

        EmbeddingTableGradientRoute route;
        route.table_input_name = wrt_name;
        route.indices_input_name = inputNameOfSlot(forward_expr, forward_expr.nodes.at(table_gradient.indices_node).input_slot);
        route.padding_index = table_gradient.padding_index;

        const ExprNode& lookup_grad_node = backward_outputs.expr->nodes.at(table_gradient.lookup_grad);
        if (lookup_grad_node.op == ExprOp::INPUT) {
            route.lookup_grad_name = inputNameOfSlot(*backward_outputs.expr, lookup_grad_node.input_slot);
            route.lookup_grad_is_backward_input = true;
        } else {
            route.lookup_grad_name = wrt_name + "_lookup_grad";
            for (const PendingBackwardOutput& pending : pending_outputs) {
                if (pending.name == route.lookup_grad_name) {
                    throw std::runtime_error("AutoDiff EMBEDDING_LOOKUP table gradient output name is already a gradient output: " +
                                             route.lookup_grad_name);
                }
            }
            pending_outputs.push_back(PendingBackwardOutput{
                .name = route.lookup_grad_name,
                .node_idx = table_gradient.lookup_grad,
                .target_output_dtype = table_gradient.lookup_grad_dtype,
                // Another gradient output may be this same value (y = lookup + x gives x the lookup's gradient).
                .require_distinct_storage = !emittedRawGradientNodes.insert(table_gradient.lookup_grad).second,
            });
        }
        embedding_table_gradient_routes->push_back(std::move(route));
    }

    backward_outputs.outputs.reserve(pending_outputs.size());
    for (const PendingBackwardOutput& output : pending_outputs) {
        NamedOutput named_output{
            .name = output.name,
            .node_idx = output.node_idx,
        };
        named_output.materialization.storage_dtype = output.target_output_dtype;
        named_output.materialization.require_distinct_storage = output.require_distinct_storage;
        backward_outputs.outputs.push_back(std::move(named_output));
    }

    return backward_outputs;
}


static std::optional<DataType> findConditionalInputGradDType(const PhysicalOutputs& outputs, const std::string& input_name) {
    if (!outputs.expr) {
        return std::nullopt;
    }

    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op != ExprOp::INPUT || node.input_slot >= outputs.expr->inputs.size()) {
            continue;
        }
        const NamedInput& input = outputs.expr->inputs[node.input_slot];
        if (input.name == input_name && input.kind == NamedInput::Kind::Tensor) {
            return preferredGradValueDType(node);
        }
    }

    if (!outputs.isConditional() || !outputs.conditional) {
        return std::nullopt;
    }

    for (const PhysicalOutputs* child : {&outputs.conditional->predicate,
                                         &outputs.conditional->then_branch,
                                         &outputs.conditional->else_branch}) {
        const auto dtype = findConditionalInputGradDType(*child, input_name);
        if (dtype.has_value()) {
            return dtype;
        }
    }
    return std::nullopt;
}

static std::optional<std::unordered_map<std::string, std::vector<uint64_t>>> filterForwardInputDimsForOutputs(
    const PhysicalOutputs& outputs,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims) {
    if (!forward_input_dims.has_value()) {
        return std::nullopt;
    }
    if (!outputs.expr) {
        throw std::runtime_error("Conditional autodiff shape filtering requires non-null expression metadata.");
    }

    std::unordered_map<std::string, std::vector<uint64_t>> filtered;
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        auto it = forward_input_dims->find(input.name);
        if (it != forward_input_dims->end()) {
            filtered.emplace(it->first, it->second);
        }
    }
    return filtered;
}

static uint32_t appendBackwardTensorInput(PhysicalExpression& expr,
                                          const std::string& name,
                                          std::optional<DataType> dtype = std::nullopt) {
    uint32_t slot = UINT32_MAX;
    for (const NamedInput& input : expr.inputs) {
        if (input.name == name) {
            if (input.kind != NamedInput::Kind::Tensor) {
                throw std::runtime_error("Conditional backward tensor input name collides with a non-tensor input: " + name);
            }
            slot = input.slot;
            break;
        }
    }
    if (slot == UINT32_MAX) {
        slot = static_cast<uint32_t>(expr.inputs.size());
        expr.inputs.push_back(NamedInput{name, slot, NamedInput::Kind::Tensor});
    }

    ExprNode input_node{};
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = slot;
    if (dtype.has_value()) {
        input_node.output_dtype = dtype.value();
        input_node.backward_output_dtype = dtype.value();
    }
    const uint32_t node_idx = static_cast<uint32_t>(expr.nodes.size());
    expr.nodes.push_back(std::move(input_node));
    return node_idx;
}

// The gradient of an input a branch does not read: zero. With the input's dims known it is a FILL, which neither reads
// the input nor turns an infinite or NaN input into a NaN gradient. Without them (compileBackward's shape-deferred
// template, which is rebuilt with dims before it runs) it is input * 0, only to keep the template's interface.
static uint32_t appendZeroGradientForMissingConditionalInput(PhysicalExpression& expr,
                                                              const std::string& wrt_name,
                                                              std::optional<DataType> grad_dtype,
                                                              const std::optional<std::vector<uint64_t>>& wrt_dims,
                                                              const GradientAccumulationPolicy& accumulation_policy) {
    const std::string grad_name = wrt_name + "_grad";
    if (accumulation_policy.accumulates(wrt_name)) {
        return appendBackwardTensorInput(expr, grad_name, grad_dtype);
    }

    if (wrt_dims.has_value()) {
        ExprNode zero_grad{};
        zero_grad.op = wrt_dims->empty() ? ExprOp::SCALAR_FP : ExprOp::FILL;
        zero_grad.scalar_fp = 0.0;
        zero_grad.fill_dims = wrt_dims.value();
        if (grad_dtype.has_value()) {
            zero_grad.output_dtype = grad_dtype.value();
            zero_grad.backward_output_dtype = grad_dtype.value();
        }
        const uint32_t zero_grad_idx = static_cast<uint32_t>(expr.nodes.size());
        expr.nodes.push_back(std::move(zero_grad));
        return zero_grad_idx;
    }

    const uint32_t input_node = appendBackwardTensorInput(expr, wrt_name, grad_dtype);
    ExprNode zero_scalar{};
    zero_scalar.op = ExprOp::SCALAR_FP;
    zero_scalar.scalar_fp = 0.0;
    const uint32_t zero_scalar_idx = static_cast<uint32_t>(expr.nodes.size());
    expr.nodes.push_back(std::move(zero_scalar));

    ExprNode zero_grad{};
    zero_grad.op = ExprOp::MUL;
    zero_grad.lhs = input_node;
    zero_grad.rhs = zero_scalar_idx;
    if (grad_dtype.has_value()) {
        zero_grad.output_dtype = grad_dtype.value();
        zero_grad.backward_output_dtype = grad_dtype.value();
    }
    const uint32_t zero_grad_idx = static_cast<uint32_t>(expr.nodes.size());
    expr.nodes.push_back(std::move(zero_grad));
    return zero_grad_idx;
}

static void appendConditionalRootInput(PhysicalExpression& root, const NamedInput& child_input) {
    for (const NamedInput& existing : root.inputs) {
        if (existing.name != child_input.name) {
            continue;
        }
        if (existing.kind != child_input.kind) {
            throw std::runtime_error("Conditional backward input kind mismatch for input: " + child_input.name);
        }
        return;
    }
    root.inputs.push_back(NamedInput{child_input.name, static_cast<uint32_t>(root.inputs.size()), child_input.kind});
}

static PhysicalOutputs assembleConditionalBackwardOutputs(const PhysicalOutputs& predicate,
                                                           PhysicalOutputs then_branch,
                                                           PhysicalOutputs else_branch,
                                                           const std::vector<std::string>& desired_wrt) {
    auto output_names = [](const PhysicalOutputs& outputs) {
        std::vector<std::string> names;
        names.reserve(outputs.outputs.size());
        for (const NamedOutput& output : outputs.outputs) {
            names.push_back(output.name);
        }
        return names;
    };

    const std::vector<std::string> then_names = output_names(then_branch);
    const std::vector<std::string> else_names = output_names(else_branch);
    if (then_names != else_names) {
        throw std::runtime_error("Conditional backward branches produced different gradient output contracts.");
    }

    std::vector<std::string> expected_names;
    expected_names.reserve(desired_wrt.size());
    for (const std::string& wrt_name : desired_wrt) {
        expected_names.push_back(wrt_name + "_grad");
    }
    if (then_names != expected_names) {
        throw std::runtime_error("Conditional backward branch gradient outputs do not match the requested wrt order.");
    }

    PhysicalOutputs result;
    result.expr = std::make_shared<PhysicalExpression>();
    const PhysicalOutputs* children[] = {&predicate, &then_branch, &else_branch};
    for (const PhysicalOutputs* child : children) {
        if (!child->expr) {
            throw std::runtime_error("Conditional backward child is missing expression metadata.");
        }
        for (const NamedInput& input : child->expr->inputs) {
            appendConditionalRootInput(*result.expr, input);
        }
    }

    result.outputs.reserve(expected_names.size());
    for (size_t i = 0; i < expected_names.size(); ++i) {
        OutputMaterializationContract& then_materialization = then_branch.outputs[i].materialization;
        OutputMaterializationContract& else_materialization = else_branch.outputs[i].materialization;
        if (then_materialization.storage_dtype != else_materialization.storage_dtype) {
            throw std::runtime_error("Conditional backward branches produced different gradient output storage dtype contracts.");
        }

        // A branch-local duplicate gradient is still a root-level ownership requirement:
        // whichever branch executes, this named output must remain distinct from its
        // sibling output. Promote the ownership bit across both branches so the
        // conditional contract is stable without weakening the general requirement
        // that conditional output contracts agree.
        const bool require_distinct_storage = then_materialization.require_distinct_storage ||
                                              else_materialization.require_distinct_storage;
        then_materialization.require_distinct_storage = require_distinct_storage;
        else_materialization.require_distinct_storage = require_distinct_storage;

        result.outputs.push_back(NamedOutput{
            .name = expected_names[i],
            .node_idx = static_cast<uint32_t>(i),
            .materialization = then_materialization,
        });
    }

    result.conditional = std::make_shared<PhysicalConditionalOutputs>();
    result.conditional->predicate = predicate;
    result.conditional->then_branch = std::move(then_branch);
    result.conditional->else_branch = std::move(else_branch);
    return result;
}

static std::string conditionalSavedForwardInputQualifier(const std::vector<uint8_t>& branch_path) {
    if (branch_path.empty()) {
        return {};
    }
    std::string qualifier;
    for (uint8_t branch : branch_path) {
        if (branch > 1) {
            throw std::runtime_error("Conditional saved-forward branch path contains an invalid child selector.");
        }
        qualifier += branch == 0 ? "then_" : "else_";
    }
    return qualifier;
}

static std::string conditionalSavedForwardPredicateInputName(const std::vector<uint8_t>& branch_path) {
    const std::string qualifier = conditionalSavedForwardInputQualifier(branch_path);
    return "__thor_saved_forward_conditional_predicate_" + (qualifier.empty() ? std::string("root") : qualifier);
}

static PhysicalOutputs savedConditionalPredicateOutputs(const std::string& input_name,
                                                       const PhysicalOutputs& original_predicate) {
    Expression saved_predicate = Expression::input(input_name, DataType::BOOLEAN, DataType::BOOLEAN);
    PhysicalOutputs outputs = Expression::outputs({{"predicate", saved_predicate}}).physicalOutputs();

    // Preserve the standalone/backward ABI: compileBackward historically keeps
    // all original forward roots even when a particular VJP does not consume
    // them. The original predicate roots therefore remain declared, but no node
    // in the backward predicate expression executes them.
    if (original_predicate.expr != nullptr) {
        for (const NamedInput& original_input : original_predicate.expr->inputs) {
            const bool already_present = std::any_of(
                outputs.expr->inputs.begin(), outputs.expr->inputs.end(), [&](const NamedInput& existing) {
                    return existing.name == original_input.name;
                });
            if (!already_present) {
                outputs.expr->inputs.push_back(
                    NamedInput{original_input.name, static_cast<uint32_t>(outputs.expr->inputs.size()), original_input.kind});
            }
        }
    }
    return outputs;
}

static PhysicalOutputs buildConditionalTreeBackwardOutputsImpl(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& desired_wrt,
    const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationPolicy& accumulation_policy,
    bool allow_shape_deferred_placeholders,
    const std::unordered_map<std::string, std::optional<DataType>>& grad_dtypes,
    const std::unordered_map<std::string, std::vector<uint64_t>>& wrt_input_dims,
    const std::vector<uint8_t>& branch_path,
    std::vector<ForwardValueRequirement>* forward_value_requirements) {
    if (!forward_outputs.expr) {
        throw std::runtime_error("Conditional autodiff requires non-null expression metadata.");
    }

    if (forward_outputs.isConditional()) {
        if (!forward_outputs.conditional) {
            throw std::runtime_error("Conditional autodiff is missing the conditional payload.");
        }
        const PhysicalConditionalOutputs& conditional = *forward_outputs.conditional;
        if (conditional.predicate.outputs.size() != 1) {
            throw std::runtime_error("Conditional autodiff requires exactly one predicate output.");
        }

        // Backward must make the same branch decision as the real forward without
        // re-executing the predicate expression. Treat the already-materialized
        // predicate tensor as saved-forward state, just like any other computed
        // primal required by a VJP.
        const std::string saved_predicate_input_name = conditionalSavedForwardPredicateInputName(branch_path);
        PhysicalOutputs backward_predicate =
            savedConditionalPredicateOutputs(saved_predicate_input_name, conditional.predicate);
        if (forward_value_requirements != nullptr) {
            forward_value_requirements->push_back(ForwardValueRequirement{
                .forward_node_index = conditional.predicate.outputs.front().node_idx,
                .backward_input_name = saved_predicate_input_name,
                .kind = ForwardValueRequirementKind::ConditionalPredicate,
                .conditional_branch_path = branch_path,
            });
        }

        std::vector<uint8_t> then_path = branch_path;
        then_path.push_back(0);
        std::vector<uint8_t> else_path = branch_path;
        else_path.push_back(1);
        PhysicalOutputs then_backward = buildConditionalTreeBackwardOutputsImpl(
            conditional.then_branch,
            desired_wrt,
            upstream_input_names_by_output,
            upstream_input_dtypes_by_output,
            filterForwardInputDimsForOutputs(conditional.then_branch, forward_input_dims),
            accumulation_policy,
            allow_shape_deferred_placeholders,
            grad_dtypes,
            wrt_input_dims,
            then_path,
            forward_value_requirements);
        PhysicalOutputs else_backward = buildConditionalTreeBackwardOutputsImpl(
            conditional.else_branch,
            desired_wrt,
            upstream_input_names_by_output,
            upstream_input_dtypes_by_output,
            filterForwardInputDimsForOutputs(conditional.else_branch, forward_input_dims),
            accumulation_policy,
            allow_shape_deferred_placeholders,
            grad_dtypes,
            wrt_input_dims,
            else_path,
            forward_value_requirements);
        return assembleConditionalBackwardOutputs(std::move(backward_predicate),
                                                  std::move(then_backward),
                                                  std::move(else_backward),
                                                  desired_wrt);
    }

    std::unordered_set<std::string> tensor_input_names;
    for (const NamedInput& input : forward_outputs.expr->inputs) {
        if (input.kind == NamedInput::Kind::Tensor) {
            tensor_input_names.insert(input.name);
        }
    }

    std::vector<std::string> active_wrt;
    active_wrt.reserve(desired_wrt.size());
    for (const std::string& wrt_name : desired_wrt) {
        if (tensor_input_names.contains(wrt_name)) {
            active_wrt.push_back(wrt_name);
        }
    }

    PhysicalOutputs backward;
    if (!active_wrt.empty()) {
        std::vector<ForwardValueRequirement> branch_requirements;
        backward = buildFlatBackwardOutputsImpl(forward_outputs,
                                               active_wrt,
                                               upstream_input_names_by_output,
                                               upstream_input_dtypes_by_output,
                                               forward_input_dims,
                                               accumulation_policy,
                                               allow_shape_deferred_placeholders,
                                               nullptr,
                                               forward_value_requirements != nullptr ? &branch_requirements : nullptr,
                                               conditionalSavedForwardInputQualifier(branch_path));
        if (forward_value_requirements != nullptr) {
            for (ForwardValueRequirement& requirement : branch_requirements) {
                requirement.conditional_branch_path = branch_path;
                forward_value_requirements->push_back(std::move(requirement));
            }
        }
    } else {
        backward.expr = std::make_shared<PhysicalExpression>();
    }

    std::unordered_map<std::string, NamedOutput> existing_outputs;
    for (const NamedOutput& output : backward.outputs) {
        existing_outputs.emplace(output.name, output);
    }

    std::vector<NamedOutput> ordered_outputs;
    ordered_outputs.reserve(desired_wrt.size());
    for (const std::string& wrt_name : desired_wrt) {
        const std::string grad_name = wrt_name + "_grad";
        auto existing = existing_outputs.find(grad_name);
        if (existing != existing_outputs.end()) {
            ordered_outputs.push_back(existing->second);
            continue;
        }
        auto dtype_it = grad_dtypes.find(wrt_name);
        const std::optional<DataType> grad_dtype = dtype_it == grad_dtypes.end() ? std::nullopt : dtype_it->second;
        auto dims_it = wrt_input_dims.find(wrt_name);
        const std::optional<std::vector<uint64_t>> wrt_dims =
            dims_it == wrt_input_dims.end() ? std::nullopt : std::optional<std::vector<uint64_t>>(dims_it->second);
        const uint32_t zero_node = appendZeroGradientForMissingConditionalInput(
            *backward.expr, wrt_name, grad_dtype, wrt_dims, accumulation_policy);
        NamedOutput zero_output{grad_name, zero_node};
        zero_output.materialization.storage_dtype = grad_dtype;
        ordered_outputs.push_back(std::move(zero_output));
    }
    backward.outputs = std::move(ordered_outputs);
    if (!backward.outputs.empty()) {
        backward.expr->output_node = backward.outputs.front().node_idx;
    }
    return backward;
}

static PhysicalOutputs buildBackwardOutputsImpl(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationPolicy& accumulation_policy,
    bool allow_shape_deferred_placeholders = false,
    const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr,
    std::vector<ForwardValueRequirement>* forward_value_requirements = nullptr,
    std::vector<EmbeddingTableGradientRoute>* embedding_table_gradient_routes = nullptr) {
    if (!forward_outputs.expr) {
        throw std::runtime_error("buildBackwardOutputs requires non-null forward_outputs.expr.");
    }

    const std::vector<std::string> normalized_wrt = normalizeBackwardWrtNames(forward_outputs, wrt_names);
    validateGradientAccumulationPolicy(normalized_wrt, accumulation_policy);

    if (!forward_outputs.isConditional()) {
        return buildFlatBackwardOutputsImpl(forward_outputs,
                                            normalized_wrt,
                                            upstream_input_names_by_output,
                                            upstream_input_dtypes_by_output,
                                            forward_input_dims,
                                            accumulation_policy,
                                            allow_shape_deferred_placeholders,
                                            saved_forward_value_input_names,
                                            forward_value_requirements,
                                            {},
                                            embedding_table_gradient_routes);
    }
    // A conditional's branches take no embedding table gradient route: a table's lookup inside one is refused by name.
    if (saved_forward_value_input_names != nullptr && !saved_forward_value_input_names->empty()) {
        throw std::runtime_error(
            "Saved forward value bindings are not yet supported for conditional backward trees.");
    }

    std::unordered_map<std::string, std::optional<DataType>> grad_dtypes;
    for (const std::string& wrt_name : normalized_wrt) {
        grad_dtypes.emplace(wrt_name, findConditionalInputGradDType(forward_outputs, wrt_name));
    }

    // The root's input dims: a branch's own dims leave out the inputs it does not read, which are the ones whose zero
    // gradient needs them.
    std::unordered_map<std::string, std::vector<uint64_t>> wrt_input_dims;
    if (forward_input_dims.has_value()) {
        for (const std::string& wrt_name : normalized_wrt) {
            auto dims_it = forward_input_dims->find(wrt_name);
            if (dims_it != forward_input_dims->end()) {
                wrt_input_dims.emplace(wrt_name, dims_it->second);
            }
        }
    }

    const std::vector<uint8_t> root_branch_path;
    return buildConditionalTreeBackwardOutputsImpl(forward_outputs,
                                                   normalized_wrt,
                                                   upstream_input_names_by_output,
                                                   upstream_input_dtypes_by_output,
                                                   forward_input_dims,
                                                   accumulation_policy,
                                                   allow_shape_deferred_placeholders,
                                                   grad_dtypes,
                                                   wrt_input_dims,
                                                   root_branch_path,
                                                   forward_value_requirements);
}

static PhysicalOutputs buildBackwardOutputsImpl(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    bool accumulate_grad_outputs,
    bool allow_shape_deferred_placeholders = false,
    const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr,
    std::vector<ForwardValueRequirement>* forward_value_requirements = nullptr) {
    return buildBackwardOutputsImpl(forward_outputs,
                                    wrt_names,
                                    upstream_input_names_by_output,
                                    upstream_input_dtypes_by_output,
                                    forward_input_dims,
                                    allOrNoneGradientAccumulationPolicy(accumulate_grad_outputs),
                                    allow_shape_deferred_placeholders,
                                    saved_forward_value_input_names,
                                    forward_value_requirements);
}

namespace {

void sortForwardValueRequirements(std::vector<ForwardValueRequirement>& requirements) {
    std::sort(requirements.begin(),
              requirements.end(),
              [](const ForwardValueRequirement& lhs, const ForwardValueRequirement& rhs) {
                  if (lhs.conditional_branch_path != rhs.conditional_branch_path) {
                      return lhs.conditional_branch_path < rhs.conditional_branch_path;
                  }
                  if (lhs.forward_node_index != rhs.forward_node_index) {
                      return lhs.forward_node_index < rhs.forward_node_index;
                  }
                  if (lhs.kind != rhs.kind) {
                      return static_cast<uint8_t>(lhs.kind) < static_cast<uint8_t>(rhs.kind);
                  }
                  return lhs.backward_input_name < rhs.backward_input_name;
              });
}

}  // namespace

namespace {

// A constant as a tensor of dtype stores it; nothing where it is not finite there, or dtype is none of these.
std::optional<double> storedConstant(double value, std::optional<DataType> dtype) {
    if (value == 0.0) return 0.0;
    float stored = 0.0f;
    if (dtype == DataType::FP32) {
        stored = static_cast<float>(value);
    } else if (dtype == DataType::BF16) {
        stored = __bfloat162float(thor::rounding::toBf16(value));
    } else if (dtype == DataType::FP16) {
        stored = __half2float(thor::rounding::toFp16(value));
    } else {
        return std::nullopt;
    }
    if (!std::isfinite(stored)) return std::nullopt;
    return static_cast<double>(stored);
}

std::optional<double> constantAt(const PhysicalExpression& expr, uint32_t node_index) {
    if (node_index >= expr.nodes.size() || expr.nodes[node_index].op != ExprOp::SCALAR_FP) return std::nullopt;
    return expr.nodes[node_index].scalar_fp;
}

// A value as another one times a constant: itself times 1 where it is no such product.
std::pair<uint32_t, double> withoutConstantFactor(const PhysicalExpression& expr, uint32_t node_index) {
    const ExprNode& node = expr.nodes.at(node_index);
    if (node.op == ExprOp::MUL) {
        if (const std::optional<double> factor = constantAt(expr, node.rhs)) return {node.lhs, *factor};
        if (const std::optional<double> factor = constantAt(expr, node.lhs)) return {node.rhs, *factor};
    }
    return {node_index, 1.0};
}

// The x of a max(x, 0) or a min(x, 0).
std::optional<uint32_t> operandBoundedByZero(const PhysicalExpression& expr, uint32_t node_index, ExprOp op) {
    const ExprNode& node = expr.nodes.at(node_index);
    if (node.op != op) return std::nullopt;
    if (constantAt(expr, node.rhs) == 0.0) return node.lhs;
    if (constantAt(expr, node.lhs) == 0.0) return node.rhs;
    return std::nullopt;
}

// An input read by several nodes is one value.
bool isSameValue(const PhysicalExpression& expr, uint32_t a, uint32_t b) {
    const ExprNode &x = expr.nodes.at(a), &y = expr.nodes.at(b);
    return a == b || (x.op == ExprOp::INPUT && y.op == ExprOp::INPUT && x.input_slot == y.input_slot && x.output_dtype == y.output_dtype);
}

std::optional<GradientAtResult> boundedAtResult(const PhysicalExpression& expr, uint32_t node_index, std::optional<DataType> stored_dtype) {
    GradientAtResult::Bounded bounded;
    // At most one bound of each kind: a second belongs to the operand.
    uint32_t operand = node_index;
    for (;;) {
        const ExprNode& node = expr.nodes.at(operand);
        if ((node.op != ExprOp::MAX && node.op != ExprOp::MIN) || !node.tie_passes_no_gradient) break;
        std::optional<double>& bound = node.op == ExprOp::MAX ? bounded.lower : bounded.upper;
        const std::optional<double> constant = constantAt(expr, node.rhs);
        if (bound.has_value() || !constant.has_value()) break;
        bound = storedConstant(*constant, stored_dtype);
        if (!bound.has_value()) return std::nullopt;
        operand = node.lhs;
    }
    if (operand == node_index || (bounded.lower.has_value() && bounded.upper.has_value() && !(*bounded.lower < *bounded.upper))) return std::nullopt;
    return GradientAtResult{operand, bounded};
}

std::optional<GradientAtResult> exponentialAtResult(const PhysicalExpression& expr, uint32_t node_index, std::optional<DataType> stored_dtype) {
    const ExprNode& node = expr.nodes.at(node_index);
    if (node.op != ExprOp::ADD) return std::nullopt;
    for (const auto& [positive_term, negative_term] : {std::pair(node.lhs, node.rhs), std::pair(node.rhs, node.lhs)}) {
        const auto [positive, slope] = withoutConstantFactor(expr, positive_term);
        const auto [exponential, alpha] = withoutConstantFactor(expr, negative_term);
        const std::optional<uint32_t> x = operandBoundedByZero(expr, positive, ExprOp::MAX);
        if (!x.has_value() || expr.nodes.at(exponential).op != ExprOp::EXPM1) continue;
        const std::optional<uint32_t> below = operandBoundedByZero(expr, expr.nodes.at(exponential).lhs, ExprOp::MIN);
        // y > 0 exactly where x > 0.
        if (!below.has_value() || !isSameValue(expr, *x, *below) || !(slope > 0.0) || !(alpha >= 0.0)) continue;
        const std::optional<double> stored_alpha = storedConstant(alpha, stored_dtype);
        if (!stored_alpha.has_value()) return std::nullopt;
        return GradientAtResult{*x, GradientAtResult::Exponential{slope, *stored_alpha}};
    }
    return std::nullopt;
}

}  // namespace

std::optional<GradientAtResult> gradientAtResult(const PhysicalExpression& expr, uint32_t node_index, std::optional<DataType> stored_dtype) {
    if (std::optional<GradientAtResult> bounded = boundedAtResult(expr, node_index, stored_dtype)) return bounded;
    return exponentialAtResult(expr, node_index, stored_dtype);
}

SavedForwardValueInputNames gradientAtResultInputNames(const PhysicalOutputs& forward_outputs) {
    SavedForwardValueInputNames names;
    if (forward_outputs.isConditional() || !forward_outputs.expr) return names;
    for (const NamedOutput& output : forward_outputs.outputs) {
        if (forward_outputs.forward_unwritten_outputs.contains(output.name)) continue;
        if (gradientAtResult(*forward_outputs.expr, output.node_idx, forward_outputs.expr->nodes.at(output.node_idx).output_dtype).has_value()) {
            // As the backward names the values it asks for itself.
            names.emplace(output.node_idx, "__thor_saved_forward_value_" + std::to_string(output.node_idx));
        }
    }
    return names;
}

BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::string>& upstream_input_name,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    bool accumulate_grad_outputs,
    const SavedForwardValueInputNames& saved_forward_value_input_names) {
    BackwardBuildResult result;
    result.outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_name),
        std::nullopt,
        forward_input_dims,
        accumulate_grad_outputs,
        false,
        saved_forward_value_input_names.empty() ? nullptr : &saved_forward_value_input_names,
        &result.forward_value_requirements);
    sortForwardValueRequirements(result.forward_value_requirements);
    return result;
}

BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::string>& upstream_input_name,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names,
    const SavedForwardValueInputNames& saved_forward_value_input_names) {
    BackwardBuildResult result;
    result.outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_name),
        std::nullopt,
        forward_input_dims,
        selectiveGradientAccumulationPolicy(accumulate_wrt_names),
        false,
        saved_forward_value_input_names.empty() ? nullptr : &saved_forward_value_input_names,
        &result.forward_value_requirements);
    sortForwardValueRequirements(result.forward_value_requirements);
    return result;
}

BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    bool accumulate_grad_outputs,
    const SavedForwardValueInputNames& saved_forward_value_input_names) {
    BackwardBuildResult result;
    result.outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        upstream_input_dtypes_by_output,
        forward_input_dims,
        accumulate_grad_outputs,
        false,
        saved_forward_value_input_names.empty() ? nullptr : &saved_forward_value_input_names,
        &result.forward_value_requirements);
    sortForwardValueRequirements(result.forward_value_requirements);
    return result;
}

BackwardBuildResult buildBackwardOutputsWithForwardValueRequirements(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names,
    const SavedForwardValueInputNames& saved_forward_value_input_names) {
    BackwardBuildResult result;
    result.outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        upstream_input_dtypes_by_output,
        forward_input_dims,
        selectiveGradientAccumulationPolicy(accumulate_wrt_names),
        false,
        saved_forward_value_input_names.empty() ? nullptr : &saved_forward_value_input_names,
        &result.forward_value_requirements);
    sortForwardValueRequirements(result.forward_value_requirements);
    return result;
}

BackwardBuildResult buildBackwardOutputsWithEmbeddingTableGradientRoutes(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names) {
    BackwardBuildResult result;
    result.outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        upstream_input_dtypes_by_output,
        forward_input_dims,
        selectiveGradientAccumulationPolicy(accumulate_wrt_names),
        false,
        nullptr,
        &result.forward_value_requirements,
        &result.embedding_table_gradient_routes);
    sortForwardValueRequirements(result.forward_value_requirements);
    return result;
}

// Deferred-shape templates are internal, non-executable scaffolding for FusedEquation. They report no forward-value
// requirements: the concrete shape-specialized backward is rebuilt later through the requirement-aware path.
PhysicalOutputs buildDeferredShapeBackwardOutputsTemplate(const PhysicalOutputs& forward_outputs,
                                                         const std::vector<std::string>& wrt_names,
                                                         const std::optional<std::string>& upstream_input_name,
                                                         bool accumulate_grad_outputs) {
    return buildBackwardOutputsImpl(forward_outputs,
                                    wrt_names,
                                    normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_name),
                                    std::nullopt,
                                    std::nullopt,
                                    accumulate_grad_outputs,
                                    true);
}

PhysicalOutputs buildDeferredShapeBackwardOutputsTemplate(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    bool accumulate_grad_outputs) {
    return buildBackwardOutputsImpl(forward_outputs,
                                    wrt_names,
                                    normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
                                    std::nullopt,
                                    std::nullopt,
                                    accumulate_grad_outputs,
                                    true);
}

// The tensor inputs whose values reach a Structure operand (ExprOperandRole): row partitions, attention's sequence
// lengths, ragged offsets and page tables, RoPE's effective length, and whatever they are computed from. They describe
// the data's layout; nothing is differentiated through them.
static std::unordered_set<uint32_t> structuralMetadataInputSlots(const PhysicalExpression& expr) {
    const uint32_t node_count = static_cast<uint32_t>(expr.nodes.size());
    std::vector<uint32_t> stack;
    for (const ExprNode& node : expr.nodes) {
        anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (operand < node_count && exprOperandRole(node.op, kind) == ExprOperandRole::Structure) {
                stack.push_back(operand);
            }
            return false;
        });
    }
    std::unordered_set<uint32_t> slots;
    std::vector<bool> visited(node_count, false);
    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();
        if (visited[node_idx]) {
            continue;
        }
        visited[node_idx] = true;
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::INPUT) {
            slots.insert(node.input_slot);
            continue;
        }
        anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind) {
            if (operand < node_count) {
                stack.push_back(operand);
            }
            return false;
        });
    }
    return slots;
}

// The tensor inputs that are read but through which no gradient can reach an output: read only as an index, a
// condition, a seed (ExprOperandRole other than Value) or by values that are. A default gradient request leaves them out
// (their gradient would be a meaningless zero); an explicit one still gets that zero. An input nothing reads keeps its
// zero gradient. Not decided for a conditional forward, whose branches are separate graphs.
static std::unordered_set<uint32_t> inputSlotsWithoutGradientPath(const PhysicalOutputs& forward_outputs) {
    if (!forward_outputs.expr || forward_outputs.isConditional()) {
        return {};
    }
    const PhysicalExpression& expr = *forward_outputs.expr;
    const uint32_t node_count = static_cast<uint32_t>(expr.nodes.size());
    std::vector<bool> read(node_count, false);
    std::vector<bool> on_gradient_path(node_count, false);
    std::vector<uint32_t> stack;
    for (const NamedOutput& output : forward_outputs.outputs) {
        if (output.node_idx < node_count) {
            read[output.node_idx] = true;
            stack.push_back(output.node_idx);
        }
    }
    for (const ExprNode& node : expr.nodes) {
        anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind) {
            if (operand < node_count) {
                read[operand] = true;
            }
            return false;
        });
    }
    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();
        if (on_gradient_path[node_idx]) {
            continue;
        }
        on_gradient_path[node_idx] = true;
        const ExprNode& node = expr.nodes[node_idx];
        anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (operand < node_count && isDifferentiableOperandRole(exprOperandRole(node.op, kind))) {
                stack.push_back(operand);
            }
            return false;
        });
    }
    std::unordered_set<uint32_t> read_slots;
    std::unordered_set<uint32_t> gradient_slots;
    for (uint32_t i = 0; i < node_count; ++i) {
        const ExprNode& node = expr.nodes[i];
        if (node.op != ExprOp::INPUT) {
            continue;
        }
        if (read[i]) {
            read_slots.insert(node.input_slot);
        }
        if (on_gradient_path[i]) {
            gradient_slots.insert(node.input_slot);
        }
    }
    std::unordered_set<uint32_t> slots;
    for (const uint32_t slot : read_slots) {
        if (!gradient_slots.contains(slot)) {
            slots.insert(slot);
        }
    }
    return slots;
}

std::vector<std::string> normalizeBackwardWrtNames(const PhysicalOutputs& forward_outputs, const std::vector<std::string>& wrt_names) {
    if (!forward_outputs.expr) {
        throw std::runtime_error("compileBackward requires non-null forward expression metadata.");
    }
    const PhysicalExpression& forward_expr = *forward_outputs.expr;
    const std::unordered_set<uint32_t> metadata_slots = structuralMetadataInputSlots(forward_expr);
    if (wrt_names.empty()) {
        const std::unordered_set<uint32_t> no_gradient_slots = inputSlotsWithoutGradientPath(forward_outputs);
        std::vector<std::string> all_names;
        all_names.reserve(forward_expr.inputs.size());
        for (const NamedInput& input : forward_expr.inputs) {
            if (input.kind == NamedInput::Kind::Tensor && !metadata_slots.contains(input.slot) &&
                !no_gradient_slots.contains(input.slot)) {
                all_names.push_back(input.name);
            }
        }
        return all_names;
    }

    std::vector<std::string> normalized;
    normalized.reserve(wrt_names.size());
    std::unordered_set<std::string> seen;
    for (const std::string& name : wrt_names) {
        if (!seen.insert(name).second) {
            throw std::runtime_error("Duplicate wrt input name passed to compileBackward: " + name);
        }

        const NamedInput* found = nullptr;
        for (const NamedInput& input : forward_expr.inputs) {
            if (input.name == name) {
                found = &input;
                break;
            }
        }
        if (found == nullptr) {
            throw std::runtime_error("Requested gradient for unknown input: " + name);
        }
        if (found->kind != NamedInput::Kind::Tensor) {
            throw std::runtime_error("compileBackward only supports gradients with respect to tensor inputs. Got runtime scalar input: " +
                                     name);
        }
        if (metadata_slots.contains(found->slot)) {
            throw std::runtime_error(
                "Structural metadata (row-partition offsets, sequence lengths, page tables, effective lengths) is not "
                "differentiable: " +
                name);
        }
        normalized.push_back(name);
    }
    return normalized;
}

std::vector<bool> computeGradientReach(const PhysicalExpression& expr, const std::vector<std::string>& wrt_names) {
    std::unordered_set<uint32_t> wrt_slots;
    wrt_slots.reserve(wrt_names.size());
    for (const std::string& name : wrt_names) {
        bool found = false;
        for (const NamedInput& input : expr.inputs) {
            if (input.name == name) {
                wrt_slots.insert(input.slot);
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("Requested gradient for unknown input while computing reverse relevance: " + name);
        }
    }

    std::vector<bool> reaches(expr.nodes.size(), false);
    for (size_t i = 0; i < expr.nodes.size(); ++i) {
        const ExprNode& node = expr.nodes[i];
        if (node.op == ExprOp::INPUT) {
            reaches[i] = wrt_slots.contains(node.input_slot);
            continue;
        }
        reaches[i] = anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
            if (!isDifferentiableOperandRole(exprOperandRole(node.op, kind)) || operand == UINT32_MAX) {
                return false;
            }
            if (operand >= i) {
                throw std::runtime_error("Reverse relevance found an operand that is not an earlier node.");
            }
            return static_cast<bool>(reaches[operand]);
        });
    }
    return reaches;
}

std::map<std::pair<std::string, std::string>, std::string> identityGradientPathRefusals(const PhysicalOutputs& forward) {
    std::map<std::pair<std::string, std::string>, std::string> verdicts;
    if (forward.isConditional() || !forward.expr) {
        return verdicts;
    }
    const PhysicalExpression& expr = *forward.expr;
    const size_t node_count = expr.nodes.size();

    // Every node the outputs reach, and how many times each is read (an output naming a node reads it once).
    std::vector<uint32_t> reads(node_count, 0);
    std::vector<bool> reached(node_count, false);
    std::vector<uint32_t> stack;
    for (const NamedOutput& output : forward.outputs) {
        if (output.node_idx >= node_count) {
            return verdicts;
        }
        reads[output.node_idx] += 1;
        stack.push_back(output.node_idx);
    }
    while (!stack.empty()) {
        const uint32_t at = stack.back();
        stack.pop_back();
        if (reached[at]) {
            continue;
        }
        reached[at] = true;
        const ExprNode& node = expr.nodes[at];
        auto visit = [&](uint32_t operand) {
            if (operand == UINT32_MAX) {
                return;
            }
            if (operand >= node_count) {
                throw std::runtime_error("identityGradientInputOutputPairs: a node reads a node past the expression.");
            }
            reads[operand] += 1;
            stack.push_back(operand);
        };
        for (size_t f = 0; f < kExprNodeReferenceFields.size(); ++f) {
            visit(node.*kExprNodeReferenceFields[f]);
        }
        for (uint32_t operand : node.operand_list_nodes) {
            visit(operand);
        }
    }

    // The reached INPUT nodes of each tensor input slot, and how many times the slot is read in all.
    std::unordered_map<uint32_t, std::vector<uint32_t>> nodes_by_slot;
    std::unordered_map<uint32_t, uint32_t> reads_by_slot;
    for (uint32_t n = 0; n < node_count; ++n) {
        if (!reached[n] || expr.nodes[n].op != ExprOp::INPUT) {
            continue;
        }
        nodes_by_slot[expr.nodes[n].input_slot].push_back(n);
        reads_by_slot[expr.nodes[n].input_slot] += reads[n];
    }

    auto dtypeName = [](const std::optional<DataType>& dtype) {
        return dtype.has_value() ? TensorRequirements::dtypeName(dtype.value()) : std::string("unset");
    };
    auto passesDType = [](const std::optional<DataType>& dtype, const std::optional<DataType>& input_dtype) {
        return !dtype.has_value() || dtype.value() == DataType::FP32 ||
               (input_dtype.has_value() && dtype.value() == input_dtype.value());
    };
    for (const NamedInput& input : expr.inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        auto slot_reads = reads_by_slot.find(input.slot);
        if (slot_reads == reads_by_slot.end()) {
            continue;
        }
        const uint32_t input_node = nodes_by_slot.at(input.slot).front();
        const ExprNode& input_expr_node = expr.nodes[input_node];
        const std::optional<DataType> input_dtype =
            input_expr_node.input_tensor_dtype.has_value() ? input_expr_node.input_tensor_dtype : input_expr_node.output_dtype;

        // Which nodes reach the input.
        std::vector<int8_t> reaches_input(node_count, -1);
        std::function<bool(uint32_t)> reachesInput = [&](uint32_t n) -> bool {
            if (n == input_node) {
                return true;
            }
            if (reaches_input[n] >= 0) {
                return reaches_input[n] == 1;
            }
            reaches_input[n] = 0;
            const ExprNode& node = expr.nodes[n];
            bool found = false;
            for (size_t f = 0; f < kExprNodeReferenceFields.size() && !found; ++f) {
                const uint32_t operand = node.*kExprNodeReferenceFields[f];
                found = operand != UINT32_MAX && reachesInput(operand);
            }
            for (size_t k = 0; k < node.operand_list_nodes.size() && !found; ++k) {
                found = reachesInput(node.operand_list_nodes[k]);
            }
            reaches_input[n] = found ? 1 : 0;
            return found;
        };

        for (const NamedOutput& output : forward.outputs) {
            if (!reachesInput(output.node_idx)) {
                continue;
            }
            if (slot_reads->second != 1) {
                verdicts[{input.name, output.name}] = "the input is read " + std::to_string(slot_reads->second) + " times";
                continue;
            }
            // From the output down to the input. Each step passes the gradient on unchanged: ADD (either side), SUB
            // (left side), a GEMM's added operand C taken once (beta 1, not transposed), a RESHAPE, a ragged extent
            // marker's values, a CAST to FP32 or to the input's dtype. Every node on the path, the output's own
            // included, is read once (an output naming it counts): another reader would send the input a gradient
            // of its own through it.
            std::string refusal;
            uint32_t at = output.node_idx;
            while (true) {
                const ExprNode& node = expr.nodes[at];
                if (reads[at] != 1) {
                    refusal = std::string(opName(node.op)) + " on the path is read " + std::to_string(reads[at]) + " times";
                    break;
                }
                if (at == input_node) {
                    break;
                }
                if (!passesDType(node.output_dtype, input_dtype) || !passesDType(node.compute_dtype, input_dtype) ||
                    !passesDType(node.backward_output_dtype, input_dtype) ||
                    !passesDType(node.backward_compute_dtype, input_dtype)) {
                    refusal = std::string(opName(node.op)) + " on the path computes in dtype " + dtypeName(node.compute_dtype) +
                              " / outputs " + dtypeName(node.output_dtype) + " (input " + dtypeName(input_dtype) + ")";
                    break;
                }
                const bool via_lhs = node.lhs != UINT32_MAX && reachesInput(node.lhs);
                const bool via_rhs = node.rhs != UINT32_MAX && reachesInput(node.rhs);
                const bool via_aux = node.aux != UINT32_MAX && reachesInput(node.aux);
                std::optional<uint32_t> next;
                if (node.op == ExprOp::ADD || node.op == ExprOp::SUB) {
                    if (via_lhs != via_rhs && !via_aux && (node.op == ExprOp::ADD || via_lhs)) {
                        next = via_lhs ? node.lhs : node.rhs;
                    }
                } else if (node.op == ExprOp::GEMM) {
                    if (via_aux && !via_lhs && !via_rhs && node.beta_fp == 1.0 && node.beta_node == UINT32_MAX && !node.transpose_aux &&
                        (node.alpha_node == UINT32_MAX || !reachesInput(node.alpha_node))) {
                        next = node.aux;
                    }
                } else if (node.op == ExprOp::RESHAPE || node.op == ExprOp::RAGGED_VALUEWISE_EXTENT || node.op == ExprOp::CAST) {
                    if (via_lhs && !via_rhs && !via_aux) {
                        next = node.lhs;
                    }
                }
                if (!next.has_value()) {
                    refusal = "the path stops at " + std::string(opName(node.op)) +
                              (via_lhs ? " (via lhs)" : via_rhs ? " (via rhs)" : via_aux ? " (via aux)" : " (via another operand)");
                    break;
                }
                at = next.value();
            }
            verdicts[{input.name, output.name}] = refusal;
        }
    }
    return verdicts;
}

std::vector<std::pair<std::string, std::string>> equalGradientInputPairs(const PhysicalOutputs& forward) {
    std::vector<std::pair<std::string, std::string>> pairs;
    if (forward.isConditional() || !forward.expr) {
        return pairs;
    }
    const PhysicalExpression& expr = *forward.expr;
    const size_t node_count = expr.nodes.size();
    constexpr uint32_t kReadByAnOutput = UINT32_MAX - 1;

    // Every node the outputs reach, how many times each is read (an output naming a node reads it once), and, for a
    // node read once, its reader.
    std::vector<uint32_t> reads(node_count, 0);
    std::vector<uint32_t> reader(node_count, UINT32_MAX);
    std::vector<bool> reached(node_count, false);
    std::vector<uint32_t> stack;
    for (const NamedOutput& output : forward.outputs) {
        if (output.node_idx >= node_count) {
            return pairs;
        }
        reads[output.node_idx] += 1;
        reader[output.node_idx] = kReadByAnOutput;
        stack.push_back(output.node_idx);
    }
    while (!stack.empty()) {
        const uint32_t at = stack.back();
        stack.pop_back();
        if (reached[at]) {
            continue;
        }
        reached[at] = true;
        const ExprNode& node = expr.nodes[at];
        auto visit = [&](uint32_t operand) {
            if (operand == UINT32_MAX) {
                return;
            }
            if (operand >= node_count) {
                throw std::runtime_error("equalGradientInputPairs: a node reads a node past the expression.");
            }
            reads[operand] += 1;
            reader[operand] = at;
            stack.push_back(operand);
        };
        for (size_t f = 0; f < kExprNodeReferenceFields.size(); ++f) {
            visit(node.*kExprNodeReferenceFields[f]);
        }
        for (uint32_t operand : node.operand_list_nodes) {
            visit(operand);
        }
    }

    auto passesDType = [](const std::optional<DataType>& dtype, const std::optional<DataType>& input_dtype) {
        return !dtype.has_value() || dtype.value() == DataType::FP32 ||
               (input_dtype.has_value() && dtype.value() == input_dtype.value());
    };
    // From each tensor input read once (one INPUT node, read once), up while the gradient comes down unchanged: the
    // highest such node, whose gradient the input receives as it is.
    std::vector<std::pair<std::string, uint32_t>> top_by_input;
    for (const NamedInput& input : expr.inputs) {
        if (input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        uint32_t input_node = UINT32_MAX;
        uint32_t slot_reads = 0;
        for (uint32_t n = 0; n < node_count; ++n) {
            if (reached[n] && expr.nodes[n].op == ExprOp::INPUT && expr.nodes[n].input_slot == input.slot) {
                input_node = n;
                slot_reads += reads[n];
            }
        }
        if (input_node == UINT32_MAX || slot_reads != 1) {
            continue;
        }
        const ExprNode& input_expr_node = expr.nodes[input_node];
        const std::optional<DataType> input_dtype =
            input_expr_node.input_tensor_dtype.has_value() ? input_expr_node.input_tensor_dtype : input_expr_node.output_dtype;
        uint32_t at = input_node;
        while (reads[at] == 1 && reader[at] != kReadByAnOutput) {
            const uint32_t up = reader[at];
            const ExprNode& node = expr.nodes[up];
            if (!passesDType(node.output_dtype, input_dtype) || !passesDType(node.compute_dtype, input_dtype) ||
                !passesDType(node.backward_output_dtype, input_dtype) ||
                !passesDType(node.backward_compute_dtype, input_dtype)) {
                break;
            }
            // reads[at] == 1: exactly one operand field of `up` names `at`.
            bool unchanged = false;
            if (node.op == ExprOp::ADD) {
                unchanged = node.lhs == at || node.rhs == at;
            } else if (node.op == ExprOp::SUB) {
                unchanged = node.lhs == at;
            } else if (node.op == ExprOp::GEMM) {
                unchanged = node.aux == at && node.beta_fp == 1.0 && node.beta_node == UINT32_MAX && !node.transpose_aux;
            } else if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT || node.op == ExprOp::CAST) {
                unchanged = node.lhs == at;
            }
            if (!unchanged) {
                break;
            }
            at = up;
        }
        if (at != input_node) {
            top_by_input.emplace_back(input.name, at);
        }
    }
    for (size_t i = 0; i < top_by_input.size(); ++i) {
        for (size_t j = i + 1; j < top_by_input.size(); ++j) {
            if (top_by_input[i].second == top_by_input[j].second) {
                pairs.emplace_back(top_by_input[i].first, top_by_input[j].first);
            }
        }
    }
    return pairs;
}

std::vector<std::pair<std::string, std::string>> identityGradientInputOutputPairs(const PhysicalOutputs& forward) {
    std::vector<std::pair<std::string, std::string>> pairs;
    for (const auto& [pair, refusal] : identityGradientPathRefusals(forward)) {
        if (refusal.empty()) {
            pairs.push_back(pair);
        }
    }
    return pairs;
}

}  // namespace ThorImplementation

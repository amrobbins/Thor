#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/AutoDiffForwardDims.h"
#include "Utilities/Expression/AutoDiffVjp.h"
#include "Utilities/Expression/BackwardGraphBuilder.h"
#include "Utilities/Expression/DirectConv1dStage.h"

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
#include "Utilities/Expression/StampedEquation.h"

namespace ThorImplementation {

using namespace autodiff_detail;

namespace {

std::vector<bool> computeNodeReachesRequestedInputs(const PhysicalExpression& expr, const std::vector<std::string>& wrt_names) {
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
        switch (node.op) {
            case ExprOp::INPUT:
                reaches[i] = wrt_slots.contains(node.input_slot);
                break;
            case ExprOp::SCALAR_FP:
            case ExprOp::FILL:
                // Compile-time constants never depend on requested input values.
                reaches[i] = false;
                break;
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
                reaches[i] = false;
                break;
            case ExprOp::ADD:
            case ExprOp::SUB:
            case ExprOp::MUL:
            case ExprOp::DIV:
            case ExprOp::POW:
            case ExprOp::EQUAL:
            case ExprOp::NOT_EQUAL:
            case ExprOp::LESS:
            case ExprOp::LESS_EQUAL:
            case ExprOp::GREATER:
            case ExprOp::GREATER_EQUAL:
            case ExprOp::LOGICAL_AND:
            case ExprOp::LOGICAL_OR:
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::STOCHASTIC_ROUND_BF16:
            case ExprOp::STOCHASTIC_ROUND_FP16:
            case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            case ExprOp::MAX_GRAD_RIGHT:
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs);
                break;
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
                // Offsets are structural launch metadata and are never differentiable.
                reaches[i] = reaches.at(node.lhs);
                break;
            case ExprOp::SEGMENTED_BROADCAST:
                // Offsets are structural metadata; only per-segment values differentiate.
                reaches[i] = reaches.at(node.lhs);
                break;
            case ExprOp::RAGGED_SOFTMAX_BACKWARD:
                // Offsets are structural. Higher-order differentiation through the
                // dedicated cuDNN backward primitive is intentionally unsupported.
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs);
                break;
            case ExprOp::REDUCE_MIN_BACKWARD:
            case ExprOp::REDUCE_MAX_BACKWARD:
            case ExprOp::SCAN_MIN_BACKWARD:
            case ExprOp::SCAN_MAX_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
                // The min/max backward ops read the forward input (lhs) and the incoming gradient (rhs); the
                // segmented ones' offsets (aux) are structural metadata. Second derivatives are rejected
                // later, but reverse relevance must still ignore the partition.
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs);
                break;
            case ExprOp::TAKE_ALONG_AXIS:
            case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
                // The indices (rhs) are nondifferentiable.
                reaches[i] = reaches.at(node.lhs);
                break;
            case ExprOp::EMBEDDING_LOOKUP:
                // The indices are nondifferentiable; only the weights can carry a gradient.
                reaches[i] = reaches.at(node.rhs);
                break;
            case ExprOp::NEG:
            case ExprOp::ABS:
            case ExprOp::CEIL:
            case ExprOp::FLOOR:
            case ExprOp::ROUND:
            case ExprOp::TRUNC:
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
            case ExprOp::LOGICAL_NOT:
            case ExprOp::CAST:
            case ExprOp::ROPE:
            case ExprOp::SOFTMAX:
            case ExprOp::TRANSPOSE:
            case ExprOp::RESHAPE:
            case ExprOp::STRIDED_VIEW:
            case ExprOp::STRIDED_VIEW_BACKWARD:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
            case ExprOp::BROADCAST_TO:
            case ExprOp::REDUCE_SUM:
            case ExprOp::REDUCE_PROD:
            case ExprOp::REDUCE_MIN:
            case ExprOp::REDUCE_MAX:
            case ExprOp::REDUCE_ARGMIN:
            case ExprOp::REDUCE_ARGMAX:
            case ExprOp::REDUCE_AVG:
            case ExprOp::REDUCE_NORM1:
            case ExprOp::REDUCE_NORM2:
            case ExprOp::REDUCE_SUM_SQUARES:
            case ExprOp::SCAN:
            case ExprOp::SEGMENTED_SCAN:
                reaches[i] = reaches.at(node.lhs);
                break;
            case ExprOp::SEGMENTED_REDUCE_SUM:
            case ExprOp::SEGMENTED_REDUCE_MIN:
            case ExprOp::SEGMENTED_REDUCE_MAX:
            case ExprOp::SEGMENTED_REDUCE_MEAN:
                reaches[i] = reaches.at(node.lhs);
                break;
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs) || reaches.at(node.aux);
                break;
            case ExprOp::MATMUL:
            case ExprOp::RMSNORM:
            case ExprOp::CONV2D:
            case ExprOp::CONV2D_BACKWARD_DATA:
            case ExprOp::CONV2D_BACKWARD_FILTER:
            case ExprOp::CONV3D:
            case ExprOp::CONV3D_BACKWARD_DATA:
            case ExprOp::CONV3D_BACKWARD_FILTER:
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs);
                break;
            case ExprOp::LAYERNORM:
            case ExprOp::GEMM:
            case ExprOp::DIRECT_CONV1D:
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs) || reaches.at(node.aux);
                break;
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs) || reaches.at(node.aux) || reaches.at(node.alpha_node);
                break;
            case ExprOp::WHERE:
                // The condition is nondifferentiable control data. Only the selected value branches
                // contribute differentiable reachability.
                reaches[i] = reaches.at(node.rhs) || reaches.at(node.aux);
                break;
            case ExprOp::DROPOUT:
                // The seed and the sequence are nondifferentiable control scalars.
                reaches[i] = reaches.at(node.lhs);
                break;
            case ExprOp::ATTENTION:
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs) || reaches.at(node.aux) ||
                             (node.attention_use_bias && node.alpha_node != UINT32_MAX && reaches.at(node.alpha_node)) ||
                             (node.attention_use_padding_mask && node.attention_seq_len_q_node != UINT32_MAX && reaches.at(node.attention_seq_len_q_node)) ||
                             (node.attention_use_padding_mask && node.attention_seq_len_kv_node != UINT32_MAX && reaches.at(node.attention_seq_len_kv_node)) ||
                             (node.attention_use_ragged_offsets && node.attention_ragged_offset_q_node != UINT32_MAX && reaches.at(node.attention_ragged_offset_q_node)) ||
                             (node.attention_use_ragged_offsets && node.attention_ragged_offset_kv_node != UINT32_MAX && reaches.at(node.attention_ragged_offset_kv_node)) ||
                             (node.attention_use_paged_kv_cache && node.attention_page_table_k_node != UINT32_MAX && reaches.at(node.attention_page_table_k_node)) ||
                             (node.attention_use_paged_kv_cache && node.attention_page_table_v_node != UINT32_MAX && reaches.at(node.attention_page_table_v_node)) ||
                             (node.attention_dropout_probability > 0.0f && node.attention_dropout_seed_node != UINT32_MAX && reaches.at(node.attention_dropout_seed_node)) ||
                             (node.attention_dropout_probability > 0.0f && node.attention_dropout_offset_node != UINT32_MAX && reaches.at(node.attention_dropout_offset_node));
                break;
            case ExprOp::ATTENTION_BACKWARD_Q:
            case ExprOp::ATTENTION_BACKWARD_K:
            case ExprOp::ATTENTION_BACKWARD_V:
            case ExprOp::ATTENTION_BACKWARD_BIAS:
                reaches[i] = reaches.at(node.lhs) || reaches.at(node.rhs) || reaches.at(node.aux) || reaches.at(node.alpha_node) ||
                             (node.attention_use_bias && node.beta_node != UINT32_MAX && reaches.at(node.beta_node)) ||
                             (node.attention_use_padding_mask && node.attention_seq_len_q_node != UINT32_MAX && reaches.at(node.attention_seq_len_q_node)) ||
                             (node.attention_use_padding_mask && node.attention_seq_len_kv_node != UINT32_MAX && reaches.at(node.attention_seq_len_kv_node)) ||
                             (node.attention_use_ragged_offsets && node.attention_ragged_offset_q_node != UINT32_MAX && reaches.at(node.attention_ragged_offset_q_node)) ||
                             (node.attention_use_ragged_offsets && node.attention_ragged_offset_kv_node != UINT32_MAX && reaches.at(node.attention_ragged_offset_kv_node)) ||
                             (node.attention_use_paged_kv_cache && node.attention_page_table_k_node != UINT32_MAX && reaches.at(node.attention_page_table_k_node)) ||
                             (node.attention_use_paged_kv_cache && node.attention_page_table_v_node != UINT32_MAX && reaches.at(node.attention_page_table_v_node)) ||
                             (node.attention_dropout_probability > 0.0f && node.attention_dropout_seed_node != UINT32_MAX && reaches.at(node.attention_dropout_seed_node)) ||
                             (node.attention_dropout_probability > 0.0f && node.attention_dropout_offset_node != UINT32_MAX && reaches.at(node.attention_dropout_offset_node));
                break;
            case ExprOp::CUDA_KERNEL_OUTPUT: {
                bool any = false;
                for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                    if (input_node >= reaches.size()) {
                        throw std::runtime_error("CudaKernelExpression reverse relevance encountered an invalid input node.");
                    }
                    any = any || reaches.at(input_node);
                }
                reaches[i] = any;
                break;
            }
            default:
                throw std::runtime_error("Unsupported op while computing reverse relevance: " + std::to_string((int)node.op));
        }
    }

    return reaches;
}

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

std::vector<std::string> normalizeWrtNames(const PhysicalExpression& forward_expr, const std::vector<std::string>& wrt_names) {
    if (wrt_names.empty()) {
        std::vector<std::string> all_names;
        all_names.reserve(forward_expr.inputs.size());
        for (const NamedInput& input : forward_expr.inputs) {
            if (input.kind == NamedInput::Kind::Tensor) {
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

        bool found = false;
        for (const NamedInput& input : forward_expr.inputs) {
            if (input.name == name) {
                if (input.kind != NamedInput::Kind::Tensor) {
                    throw std::runtime_error(
                        "compileBackward only supports gradients with respect to tensor inputs. Got runtime scalar input: " + name);
                }
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("Requested gradient for unknown input: " + name);
        }

        normalized.push_back(name);
    }

    return normalized;
}

struct GradientAccumulationPolicy {
    bool accumulate_all_requested = false;
    GradientAccumulationTargets accumulate_wrt_names;

    bool accumulates(const std::string& wrt_name) const {
        return accumulate_all_requested || accumulate_wrt_names.contains(wrt_name);
    }
};

GradientAccumulationPolicy legacyGradientAccumulationPolicy(bool accumulate_grad_outputs) {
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

std::optional<std::unordered_map<std::string, uint32_t>> normalizeUpstreamNodeIndicesByOutput(
    const PhysicalOutputs& forward_outputs, const std::unordered_map<std::string, uint32_t>& upstream_node_indices_by_output) {
    if (upstream_node_indices_by_output.empty()) {
        return std::nullopt;
    }
    if (!forward_outputs.expr) {
        throw std::runtime_error("compileBackward upstream-node validation requires non-null forward expr.");
    }

    const PhysicalExpression& forward_expr = *forward_outputs.expr;
    std::unordered_set<std::string> valid_output_names;
    valid_output_names.reserve(forward_outputs.outputs.size());
    for (const NamedOutput& output : forward_outputs.outputs) {
        valid_output_names.insert(output.name);
    }

    for (const auto& [output_name, upstream_node_idx] : upstream_node_indices_by_output) {
        if (!valid_output_names.contains(output_name)) {
            throw std::runtime_error("compileBackward explicit upstream node map contains unknown forward output: " + output_name);
        }
        if (upstream_node_idx >= forward_expr.nodes.size()) {
            throw std::runtime_error("compileBackward explicit upstream node index is out of range for output: " + output_name);
        }
    }

    return upstream_node_indices_by_output;
}

}  // namespace


static PhysicalOutputs buildFlatBackwardOutputsImpl(const PhysicalOutputs& forward_outputs,
                                         const std::vector<std::string>& wrt_names,
                                         const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
                                         const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
                                         const std::optional<std::unordered_map<std::string, uint32_t>>& upstream_node_indices_by_output,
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

    const std::vector<std::string> normalized_wrt = normalizeWrtNames(forward_expr, wrt_names);
    std::unordered_set<std::string> ragged_metadata_input_names;
    std::unordered_set<uint32_t> visited_metadata_nodes;
    std::function<void(uint32_t)> collect_metadata_inputs = [&](uint32_t node_idx) {
        if (node_idx >= forward_expr.nodes.size()) {
            throw std::runtime_error("Ragged expression operation has an invalid row-partition metadata node during autodiff.");
        }
        if (!visited_metadata_nodes.insert(node_idx).second) {
            return;
        }

        const ExprNode& metadata_node = forward_expr.nodes[node_idx];
        if (metadata_node.op == ExprOp::INPUT) {
            if (metadata_node.input_slot >= forward_expr.inputs.size()) {
                throw std::runtime_error("Ragged row-partition metadata input slot is out of range during autodiff.");
            }
            ragged_metadata_input_names.insert(forward_expr.inputs[metadata_node.input_slot].name);
            return;
        }

        for (uint32_t parent : {metadata_node.lhs, metadata_node.rhs, metadata_node.aux}) {
            if (parent != UINT32_MAX) {
                collect_metadata_inputs(parent);
            }
        }
    };

    for (const ExprNode& node : forward_expr.nodes) {
        const bool uses_row_partition_metadata =
            node.op == ExprOp::RAGGED_VALUEWISE_EXTENT || node.op == ExprOp::SEGMENTED_SCAN ||
            node.op == ExprOp::SEGMENTED_REDUCE_SUM || node.op == ExprOp::SEGMENTED_REDUCE_MIN ||
            node.op == ExprOp::SEGMENTED_REDUCE_MAX || node.op == ExprOp::SEGMENTED_REDUCE_MEAN ||
            node.op == ExprOp::SEGMENTED_BROADCAST;
        if (uses_row_partition_metadata) {
            collect_metadata_inputs(node.rhs);
        }
        if (node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD) {
            collect_metadata_inputs(node.aux);
        }
    }
    for (const std::string& name : normalized_wrt) {
        if (ragged_metadata_input_names.contains(name)) {
            throw std::runtime_error("Ragged row-partition offsets are metadata and are not differentiable: " + name);
        }
    }

    const std::vector<std::vector<uint64_t>> forward_node_dims = inferForwardNodeDims(forward_expr, forward_input_dims);
    const bool has_forward_dims = !forward_node_dims.empty();
    const std::vector<bool> node_reaches_requested_inputs = computeNodeReachesRequestedInputs(forward_expr, normalized_wrt);

    const bool has_explicit_upstream_seeds = upstream_input_names_by_output.has_value() || upstream_node_indices_by_output.has_value();

    if (forward_outputs.outputs.size() > 1 && !has_explicit_upstream_seeds) {
        throw std::runtime_error(
            "buildBackwardOutputs for multi-output forward equations requires an explicit upstream seed map. The map may be partial "
            "when some outputs have no incoming gradient.");
    }

    if (has_explicit_upstream_seeds &&
        (!upstream_input_names_by_output.has_value() || upstream_input_names_by_output->empty()) &&
        (!upstream_node_indices_by_output.has_value() || upstream_node_indices_by_output->empty())) {
        throw std::runtime_error("buildBackwardOutputs explicit upstream seed map must contain at least one forward output.");
    }

    if (upstream_input_names_by_output.has_value() && upstream_node_indices_by_output.has_value()) {
        for (const auto& [output_name, upstream_name] : upstream_input_names_by_output.value()) {
            (void)upstream_name;
            if (upstream_node_indices_by_output->contains(output_name)) {
                throw std::runtime_error("buildBackwardOutputs received both an upstream input and an upstream node for output: " +
                                         output_name);
            }
        }
    }

    BackwardGraphBuilder builder(
        forward_expr, saved_forward_value_input_names, forward_value_requirements, saved_forward_input_name_qualifier);
    builder.setPublicForwardOutputs(forward_outputs.outputs);
    builder.initializeAdjoints();

    for (const NamedOutput& forward_output : forward_outputs.outputs) {
        uint32_t output_seed = UINT32_MAX;
        if (has_explicit_upstream_seeds) {
            if (upstream_node_indices_by_output.has_value()) {
                auto upstream_node_it = upstream_node_indices_by_output->find(forward_output.name);
                if (upstream_node_it != upstream_node_indices_by_output->end()) {
                    output_seed = builder.forwardValue(upstream_node_it->second);
                }
            }

            if (output_seed == UINT32_MAX && upstream_input_names_by_output.has_value()) {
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
        if (!grad_opt.has_value()) {
            continue;
        }

        const uint32_t raw_grad = grad_opt.value();
        const ExprNode& node = forward_expr.nodes[static_cast<size_t>(node_idx)];
        const std::vector<uint64_t> node_dims =
            has_forward_dims ? forward_node_dims.at(static_cast<size_t>(node_idx)) : std::vector<uint64_t>{};
        const bool node_uses_upstream_grad = node.op != ExprOp::INPUT && node.op != ExprOp::RUNTIME_SCALAR &&
                                             node.op != ExprOp::TENSOR_RUNTIME_SCALAR && node.op != ExprOp::SCALAR_FP;
        const uint32_t grad = node_uses_upstream_grad
                                  ? ctx.shapeGradLikeNodeOutput(raw_grad, static_cast<uint32_t>(node_idx), node_dims)
                                  : raw_grad;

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
                shapeVjp(ctx, node_idx, node, grad, node_dims);
                break;

            case ExprOp::CUDA_KERNEL_OUTPUT:
                cudaKernelVjp(ctx, node_idx, node, grad, node_dims);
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

            case ExprOp::MATMUL:
            case ExprOp::CONV2D:
            case ExprOp::CONV3D:
            case ExprOp::GEMM:
            case ExprOp::DIRECT_CONV1D:
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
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

            default:
                throw std::runtime_error("buildBackwardOutputs encountered unknown ExprOp.");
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
    // shared and communicate only the public output-ownership requirement. M5 makes
    // require_distinct_storage a stamped output-materialization concern.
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
        // the mathematical backward graph.  M3 lowers this contract compiler-locally,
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

static uint32_t appendZeroGradientForMissingConditionalInput(PhysicalExpression& expr,
                                                              const std::string& wrt_name,
                                                              std::optional<DataType> grad_dtype,
                                                              const GradientAccumulationPolicy& accumulation_policy) {
    const std::string grad_name = wrt_name + "_grad";
    if (accumulation_policy.accumulates(wrt_name)) {
        return appendBackwardTensorInput(expr, grad_name, grad_dtype);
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
        // conditional contract is stable without weakening M1's general requirement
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
                                               std::nullopt,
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
        const uint32_t zero_node = appendZeroGradientForMissingConditionalInput(
            *backward.expr, wrt_name, grad_dtype, accumulation_policy);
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
    const std::optional<std::unordered_map<std::string, uint32_t>>& upstream_node_indices_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationPolicy& accumulation_policy,
    bool allow_shape_deferred_placeholders = false,
    const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr,
    std::vector<ForwardValueRequirement>* forward_value_requirements = nullptr,
    std::vector<EmbeddingTableGradientRoute>* embedding_table_gradient_routes = nullptr) {
    if (!forward_outputs.expr) {
        throw std::runtime_error("buildBackwardOutputs requires non-null forward_outputs.expr.");
    }

    const std::vector<std::string> normalized_wrt = normalizeWrtNames(*forward_outputs.expr, wrt_names);
    validateGradientAccumulationPolicy(normalized_wrt, accumulation_policy);

    if (!forward_outputs.isConditional()) {
        return buildFlatBackwardOutputsImpl(forward_outputs,
                                            normalized_wrt,
                                            upstream_input_names_by_output,
                                            upstream_input_dtypes_by_output,
                                            upstream_node_indices_by_output,
                                            forward_input_dims,
                                            accumulation_policy,
                                            allow_shape_deferred_placeholders,
                                            saved_forward_value_input_names,
                                            forward_value_requirements,
                                            {},
                                            embedding_table_gradient_routes);
    }
    // A conditional's branches take no embedding table gradient route: a table's lookup inside one is refused by name.
    if (upstream_node_indices_by_output.has_value() && !upstream_node_indices_by_output->empty()) {
        throw std::runtime_error(
            "Graph-level conditional autodiff does not support upstream seeds by physical node index; use named upstream inputs.");
    }
    if (saved_forward_value_input_names != nullptr && !saved_forward_value_input_names->empty()) {
        throw std::runtime_error(
            "Saved forward value bindings are not yet supported for conditional backward trees.");
    }

    std::unordered_map<std::string, std::optional<DataType>> grad_dtypes;
    for (const std::string& wrt_name : normalized_wrt) {
        grad_dtypes.emplace(wrt_name, findConditionalInputGradDType(forward_outputs, wrt_name));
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
                                                   root_branch_path,
                                                   forward_value_requirements);
}

static PhysicalOutputs buildBackwardOutputsImpl(
    const PhysicalOutputs& forward_outputs,
    const std::vector<std::string>& wrt_names,
    const std::optional<std::unordered_map<std::string, std::string>>& upstream_input_names_by_output,
    const std::optional<std::unordered_map<std::string, DataType>>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, uint32_t>>& upstream_node_indices_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    bool accumulate_grad_outputs,
    bool allow_shape_deferred_placeholders = false,
    const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr,
    std::vector<ForwardValueRequirement>* forward_value_requirements = nullptr) {
    return buildBackwardOutputsImpl(forward_outputs,
                                    wrt_names,
                                    upstream_input_names_by_output,
                                    upstream_input_dtypes_by_output,
                                    upstream_node_indices_by_output,
                                    forward_input_dims,
                                    legacyGradientAccumulationPolicy(accumulate_grad_outputs),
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

bool isExplicitlySatisfiedLegacyRequirement(
    const ForwardValueRequirement& requirement,
    const SavedForwardValueInputNames* saved_forward_value_input_names) {
    if (saved_forward_value_input_names == nullptr || requirement.kind != ForwardValueRequirementKind::NodeOutput ||
        !requirement.conditional_branch_path.empty()) {
        return false;
    }
    const auto binding = saved_forward_value_input_names->find(requirement.forward_node_index);
    return binding != saved_forward_value_input_names->end() && binding->second == requirement.backward_input_name;
}

[[noreturn]] void throwUnsatisfiedLegacyForwardValueRequirement(const ForwardValueRequirement& requirement) {
    const char* requirement_kind =
        requirement.kind == ForwardValueRequirementKind::MatmulEpilogueAux
            ? "matmul epilogue auxiliary"
            : requirement.kind == ForwardValueRequirementKind::ConditionalPredicate ? "conditional predicate" : "node output";
    throw std::runtime_error(
        "buildBackwardOutputs discovered a retained real-forward " + std::string(requirement_kind) +
        " requirement for forward node " + std::to_string(requirement.forward_node_index) +
        " (backward input '" + requirement.backward_input_name +
        "'), but the PhysicalOutputs-only API cannot expose newly discovered forward-value requirements. "
        "Use buildBackwardOutputsWithForwardValueRequirements() and bind every returned requirement from the real "
        "forward execution.");
}

PhysicalOutputs finishLegacyBackwardBuild(
    PhysicalOutputs outputs,
    std::vector<ForwardValueRequirement> requirements,
    const SavedForwardValueInputNames* saved_forward_value_input_names = nullptr) {
    sortForwardValueRequirements(requirements);
    for (const ForwardValueRequirement& requirement : requirements) {
        if (!isExplicitlySatisfiedLegacyRequirement(requirement, saved_forward_value_input_names)) {
            throwUnsatisfiedLegacyForwardValueRequirement(requirement);
        }
    }
    return outputs;
}

bool hasSyntheticSavedForwardInput(const PhysicalOutputs& outputs, std::string* first_name) {
    auto scan_expr = [&](const PhysicalOutputs& candidate) {
        if (!candidate.expr) {
            return false;
        }
        for (const NamedInput& input : candidate.expr->inputs) {
            const bool is_saved = input.name.rfind("__thor_saved_forward_value_", 0) == 0 ||
                                  input.name.rfind("__thor_saved_forward_matmul_epilogue_aux_", 0) == 0 ||
                                  input.name.rfind("__thor_saved_forward_conditional_predicate_", 0) == 0;
            if (is_saved) {
                if (first_name != nullptr) {
                    *first_name = input.name;
                }
                return true;
            }
        }
        return false;
    };

    if (scan_expr(outputs)) {
        return true;
    }
    if (!outputs.conditional) {
        return false;
    }
    return hasSyntheticSavedForwardInput(outputs.conditional->predicate, first_name) ||
           hasSyntheticSavedForwardInput(outputs.conditional->then_branch, first_name) ||
           hasSyntheticSavedForwardInput(outputs.conditional->else_branch, first_name);
}

PhysicalOutputs finishLegacyConditionalBackwardBuild(PhysicalOutputs outputs) {
    std::string saved_input_name;
    if (hasSyntheticSavedForwardInput(outputs, &saved_input_name)) {
        throw std::runtime_error(
            "buildBackwardOutputs discovered retained real-forward state in a conditional backward tree "
            "(backward input '" + saved_input_name +
            "'), but the PhysicalOutputs-only API cannot expose branch-local forward-value requirements. "
            "Use buildBackwardOutputsWithForwardValueRequirements() and bind every returned branch-qualified "
            "requirement from the real forward execution; backward will not recompute the missing forward value.");
    }
    return outputs;
}

}  // namespace

PhysicalOutputs buildBackwardOutputs(const PhysicalOutputs& forward_outputs,
                                     const std::vector<std::string>& wrt_names,
                                     const std::optional<std::string>& upstream_input_name,
                                     const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
                                     bool accumulate_grad_outputs) {
    if (forward_outputs.isConditional()) {
        return finishLegacyConditionalBackwardBuild(buildBackwardOutputsImpl(
            forward_outputs,
            wrt_names,
            normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_name),
            std::nullopt,
            std::nullopt,
            forward_input_dims,
            accumulate_grad_outputs));
    }

    std::vector<ForwardValueRequirement> requirements;
    PhysicalOutputs outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_name),
        std::nullopt,
        std::nullopt,
        forward_input_dims,
        accumulate_grad_outputs,
        false,
        nullptr,
        &requirements);
    return finishLegacyBackwardBuild(std::move(outputs), std::move(requirements));
}

PhysicalOutputs buildBackwardOutputs(const PhysicalOutputs& forward_outputs,
                                     const std::vector<std::string>& wrt_names,
                                     const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
                                     const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
                                     bool accumulate_grad_outputs) {
    if (forward_outputs.isConditional()) {
        return finishLegacyConditionalBackwardBuild(buildBackwardOutputsImpl(
            forward_outputs,
            wrt_names,
            normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
            std::nullopt,
            std::nullopt,
            forward_input_dims,
            accumulate_grad_outputs));
    }

    std::vector<ForwardValueRequirement> requirements;
    PhysicalOutputs outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        std::nullopt,
        std::nullopt,
        forward_input_dims,
        accumulate_grad_outputs,
        false,
        nullptr,
        &requirements);
    return finishLegacyBackwardBuild(std::move(outputs), std::move(requirements));
}

PhysicalOutputs buildBackwardOutputs(const PhysicalOutputs& forward_outputs,
                                     const std::vector<std::string>& wrt_names,
                                     const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
                                     const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
                                     const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
                                     bool accumulate_grad_outputs,
                                     const SavedForwardValueInputNames& saved_forward_value_input_names) {
    if (forward_outputs.isConditional()) {
        PhysicalOutputs outputs = buildBackwardOutputsImpl(
            forward_outputs,
            wrt_names,
            normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
            upstream_input_dtypes_by_output,
            std::nullopt,
            forward_input_dims,
            accumulate_grad_outputs,
            false,
            saved_forward_value_input_names.empty() ? nullptr : &saved_forward_value_input_names);
        return finishLegacyConditionalBackwardBuild(std::move(outputs));
    }

    std::vector<ForwardValueRequirement> requirements;
    const SavedForwardValueInputNames* explicit_bindings =
        saved_forward_value_input_names.empty() ? nullptr : &saved_forward_value_input_names;
    PhysicalOutputs outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        upstream_input_dtypes_by_output,
        std::nullopt,
        forward_input_dims,
        accumulate_grad_outputs,
        false,
        explicit_bindings,
        &requirements);
    return finishLegacyBackwardBuild(std::move(outputs), std::move(requirements), explicit_bindings);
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
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    bool accumulate_grad_outputs,
    const SavedForwardValueInputNames& saved_forward_value_input_names) {
    BackwardBuildResult result;
    result.outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        upstream_input_dtypes_by_output,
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
    const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
    const std::unordered_map<std::string, DataType>& upstream_input_dtypes_by_output,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
    const GradientAccumulationTargets& accumulate_wrt_names,
    const SavedForwardValueInputNames& saved_forward_value_input_names) {
    BackwardBuildResult result;
    result.outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        upstream_input_dtypes_by_output,
        std::nullopt,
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
        std::nullopt,
        forward_input_dims,
        selectiveGradientAccumulationPolicy(accumulate_wrt_names),
        false,
        nullptr,
        &result.forward_value_requirements,
        &result.embedding_table_gradient_routes);
    sortForwardValueRequirements(result.forward_value_requirements);
    return result;
}

PhysicalOutputs buildBackwardOutputs(const PhysicalOutputs& forward_outputs,
                                     const std::vector<std::string>& wrt_names,
                                     const std::unordered_map<std::string, std::string>& upstream_input_names_by_output,
                                     const std::unordered_map<std::string, uint32_t>& upstream_node_indices_by_output,
                                     const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims,
                                     bool accumulate_grad_outputs) {
    if (forward_outputs.isConditional()) {
        return finishLegacyConditionalBackwardBuild(buildBackwardOutputsImpl(
            forward_outputs,
            wrt_names,
            normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
            std::nullopt,
            normalizeUpstreamNodeIndicesByOutput(forward_outputs, upstream_node_indices_by_output),
            forward_input_dims,
            accumulate_grad_outputs));
    }

    std::vector<ForwardValueRequirement> requirements;
    PhysicalOutputs outputs = buildBackwardOutputsImpl(
        forward_outputs,
        wrt_names,
        normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_names_by_output),
        std::nullopt,
        normalizeUpstreamNodeIndicesByOutput(forward_outputs, upstream_node_indices_by_output),
        forward_input_dims,
        accumulate_grad_outputs,
        false,
        nullptr,
        &requirements);
    return finishLegacyBackwardBuild(std::move(outputs), std::move(requirements));
}

// Deferred-shape templates are internal, non-executable scaffolding for FusedEquation.
// They intentionally remain outside the legacy PhysicalOutputs-only boundary check: the
// concrete shape-specialized backward is rebuilt later through the requirement-aware path.
PhysicalOutputs buildDeferredShapeBackwardOutputsTemplate(const PhysicalOutputs& forward_outputs,
                                                         const std::vector<std::string>& wrt_names,
                                                         const std::optional<std::string>& upstream_input_name,
                                                         bool accumulate_grad_outputs) {
    return buildBackwardOutputsImpl(forward_outputs,
                                    wrt_names,
                                    normalizeUpstreamInputNamesByOutput(forward_outputs, upstream_input_name),
                                    std::nullopt,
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
                                    std::nullopt,
                                    accumulate_grad_outputs,
                                    true);
}

}  // namespace ThorImplementation

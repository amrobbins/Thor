#include "Utilities/Expression/StageBuilders.h"

#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"
#include "Utilities/TensorOperations/Reduction/SegmentedReducer.h"
#include "Utilities/TensorOperations/Scan/ScanMinMaxBackward.h"
#include "Utilities/TensorOperations/Scan/SegmentedScan.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

namespace ThorImplementation {

struct StageNodeKey {
    ExprOp op = ExprOp::INPUT;
    uint32_t lhs = UINT32_MAX;
    uint32_t rhs = UINT32_MAX;
    uint32_t aux = UINT32_MAX;
    uint32_t input_slot = UINT32_MAX;
    uint64_t scalar_bits = 0;
    uint64_t alpha_bits = 0;
    uint64_t beta_bits = 0;
    uint32_t alpha_node = UINT32_MAX;
    uint32_t beta_node = UINT32_MAX;
    bool transpose_lhs = false;
    bool transpose_rhs = false;
    bool transpose_aux = false;
    ConvolutionSpatial2d conv_spatial_2d{};
    ConvolutionSpatial3d conv_spatial_3d{};
    uint64_t conv_groups = 1;
    uint32_t rope_sequence_axis = 2;
    uint32_t rope_head_dim_axis = 3;
    uint64_t rope_rotary_dim = 0;
    uint64_t rope_base_bits = 0;
    int64_t rope_position_offset = 0;
    bool rope_interleaved = false;
    bool rope_inverse = false;
    int32_t rope_scaling_kind = 0;
    uint64_t rope_scaling_factor_bits = 0;
    uint64_t rope_original_max_position_embeddings = 0;
    uint64_t rope_attention_factor_bits = 0;
    uint64_t rope_yarn_beta_fast_bits = 0;
    uint64_t rope_yarn_beta_slow_bits = 0;
    uint64_t rope_llama3_low_freq_factor_bits = 0;
    uint64_t rope_llama3_high_freq_factor_bits = 0;
    std::vector<uint64_t> rope_long_rope_short_factor_bits;
    std::vector<uint64_t> rope_long_rope_long_factor_bits;
    uint32_t rope_effective_sequence_length_node = UINT32_MAX;
    uint32_t rope_position_ids_node = UINT32_MAX;
    bool rope_allow_in_place_materialization = false;
    bool attention_use_bias = false;
    uint64_t attention_dropout_probability_bits = 0;
    int32_t input_tensor_dtype = -1;
    int32_t output_dtype = -1;
    int32_t compute_dtype = -1;
    int32_t backward_output_dtype = -1;
    int32_t backward_compute_dtype = -1;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> reshape_dims;
    std::vector<uint64_t> squeeze_axes;
    std::vector<uint64_t> unsqueeze_axes;
    std::vector<uint64_t> fill_dims;
    std::vector<uint64_t> broadcast_dims;
    std::vector<uint64_t> view_dims;
    std::vector<uint64_t> view_strides;
    uint64_t view_element_offset = 0;
    uint32_t ragged_runtime_offsets_input_slot = UINT32_MAX;
    int32_t ragged_runtime_extent_source = static_cast<int32_t>(RaggedRuntimeExtentSource::DEVICE_OFFSETS);
    uint64_t ragged_runtime_batch_size = 0;
    uint64_t ragged_runtime_max_active_values = 0;
    uint64_t ragged_runtime_elements_per_value = 1;
    bool segmented_broadcast_normalize_by_length = false;
    uint64_t rms_norm_normalized_feature_count = 0;
    uint64_t rms_norm_epsilon_bits = 0;
    int32_t rms_norm_fused_activation = 0;
    uint64_t rms_norm_packed_row_capacity = 0;
    uint64_t layer_norm_normalized_feature_count = 0;
    uint64_t layer_norm_epsilon_bits = 0;
    uint64_t layer_norm_packed_row_capacity = 0;

    bool operator==(const StageNodeKey& other) const = default;
};

struct StageNodeKeyHash {
    size_t operator()(const StageNodeKey& k) const noexcept {
        size_t h = std::hash<int>{}(static_cast<int>(k.op));
        hashCombine(h, std::hash<uint32_t>{}(k.lhs));
        hashCombine(h, std::hash<uint32_t>{}(k.rhs));
        hashCombine(h, std::hash<uint32_t>{}(k.aux));
        hashCombine(h, std::hash<uint32_t>{}(k.input_slot));
        hashCombine(h, std::hash<uint64_t>{}(k.scalar_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.alpha_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.beta_bits));
        hashCombine(h, std::hash<uint32_t>{}(k.alpha_node));
        hashCombine(h, std::hash<uint32_t>{}(k.beta_node));
        hashCombine(h, std::hash<bool>{}(k.transpose_lhs));
        hashCombine(h, std::hash<bool>{}(k.transpose_rhs));
        hashCombine(h, std::hash<bool>{}(k.transpose_aux));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.stride_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.stride_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.dilation_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.dilation_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.pre_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.post_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.pre_padding_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.post_padding_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.stride_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.stride_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.stride_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.dilation_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.dilation_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.dilation_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.pre_padding_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.post_padding_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.pre_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.post_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.pre_padding_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.post_padding_w));
        hashCombine(h, std::hash<uint64_t>{}(k.conv_groups));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_sequence_axis));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_head_dim_axis));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_rotary_dim));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_base_bits));
        hashCombine(h, std::hash<int64_t>{}(k.rope_position_offset));
        hashCombine(h, std::hash<bool>{}(k.rope_interleaved));
        hashCombine(h, std::hash<bool>{}(k.rope_inverse));
        hashCombine(h, std::hash<int32_t>{}(k.rope_scaling_kind));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_scaling_factor_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_original_max_position_embeddings));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_attention_factor_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_yarn_beta_fast_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_yarn_beta_slow_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_llama3_low_freq_factor_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_llama3_high_freq_factor_bits));
        hashCombine(h, std::hash<size_t>{}(k.rope_long_rope_short_factor_bits.size()));
        for (uint64_t factor_bits : k.rope_long_rope_short_factor_bits)
            hashCombine(h, std::hash<uint64_t>{}(factor_bits));
        hashCombine(h, std::hash<size_t>{}(k.rope_long_rope_long_factor_bits.size()));
        for (uint64_t factor_bits : k.rope_long_rope_long_factor_bits)
            hashCombine(h, std::hash<uint64_t>{}(factor_bits));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_effective_sequence_length_node));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_position_ids_node));
        hashCombine(h, std::hash<bool>{}(k.rope_allow_in_place_materialization));
        hashCombine(h, std::hash<bool>{}(k.attention_use_bias));
        hashCombine(h, std::hash<uint64_t>{}(k.attention_dropout_probability_bits));
        hashCombine(h, std::hash<int32_t>{}(k.input_tensor_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.output_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.compute_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.backward_output_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.backward_compute_dtype));
        hashCombine(h, std::hash<size_t>{}(k.reduction_axes.size()));
        for (uint64_t axis : k.reduction_axes)
            hashCombine(h, std::hash<uint64_t>{}(axis));
        hashCombine(h, std::hash<size_t>{}(k.reshape_dims.size()));
        for (uint64_t dim : k.reshape_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.squeeze_axes.size()));
        for (uint64_t axis : k.squeeze_axes)
            hashCombine(h, std::hash<uint64_t>{}(axis));
        hashCombine(h, std::hash<size_t>{}(k.unsqueeze_axes.size()));
        for (uint64_t axis : k.unsqueeze_axes)
            hashCombine(h, std::hash<uint64_t>{}(axis));
        hashCombine(h, std::hash<size_t>{}(k.fill_dims.size()));
        for (uint64_t dim : k.fill_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.broadcast_dims.size()));
        for (uint64_t dim : k.broadcast_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.view_dims.size()));
        for (uint64_t dim : k.view_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.view_strides.size()));
        for (uint64_t stride : k.view_strides)
            hashCombine(h, std::hash<uint64_t>{}(stride));
        hashCombine(h, std::hash<uint64_t>{}(k.view_element_offset));
        hashCombine(h, std::hash<uint32_t>{}(k.ragged_runtime_offsets_input_slot));
        if (k.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            hashCombine(h, std::hash<int32_t>{}(k.ragged_runtime_extent_source));
        }
        if (k.op == ExprOp::RAGGED_VALUEWISE_EXTENT || k.op == ExprOp::SEGMENTED_BROADCAST ||
            k.op == ExprOp::SEGMENTED_REDUCE_SUM || k.op == ExprOp::SEGMENTED_REDUCE_MIN ||
            k.op == ExprOp::SEGMENTED_REDUCE_MAX || k.op == ExprOp::SEGMENTED_REDUCE_MEAN ||
            k.op == ExprOp::MATMUL || k.op == ExprOp::RMSNORM || k.op == ExprOp::LAYERNORM) {
            hashCombine(h, std::hash<uint64_t>{}(k.ragged_runtime_batch_size));
            hashCombine(h, std::hash<uint64_t>{}(k.ragged_runtime_max_active_values));
            hashCombine(h, std::hash<uint64_t>{}(k.ragged_runtime_elements_per_value));
            hashCombine(h, std::hash<bool>{}(k.segmented_broadcast_normalize_by_length));
        }
        if (k.op == ExprOp::RMSNORM) {
            hashCombine(h, std::hash<uint64_t>{}(k.rms_norm_normalized_feature_count));
            hashCombine(h, std::hash<uint64_t>{}(k.rms_norm_epsilon_bits));
            hashCombine(h, std::hash<int32_t>{}(k.rms_norm_fused_activation));
            hashCombine(h, std::hash<uint64_t>{}(k.rms_norm_packed_row_capacity));
        } else if (k.op == ExprOp::LAYERNORM) {
            hashCombine(h, std::hash<uint64_t>{}(k.layer_norm_normalized_feature_count));
            hashCombine(h, std::hash<uint64_t>{}(k.layer_norm_epsilon_bits));
            hashCombine(h, std::hash<uint64_t>{}(k.layer_norm_packed_row_capacity));
        }
        return h;
    }
};

// Stage-local CSE is an implementation optimization, not expression identity.
// Keep its eligibility explicit: adding a new fusable operation must not silently
// opt it into structural deduplication before all codegen-relevant semantics are
// represented by StageNodeKey.
static bool isStageLocalCseEligibleOp(ExprOp op) {
    switch (op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:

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
        case ExprOp::MAX_GRAD_RIGHT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:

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

        case ExprOp::WHERE:
        case ExprOp::ROPE:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::BROADCAST_TO:
            return true;

        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            // This marker carries partition-source/runtime-extent semantics and
            // intentionally remains identity-preserving inside a fused stage.
            return false;

        default:
            return false;
    }
}

static uint64_t scalarBits(double x) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(x));
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static int32_t optionalDTypeTag(const std::optional<DataType>& dtype) {
    return dtype.has_value() ? static_cast<int32_t>(dtype.value()) : -1;
}

static StageNodeKey makeStageNodeKey(const ExprNode& n) {
    StageNodeKey key;
    key.op = n.op;
    key.input_tensor_dtype = optionalDTypeTag(n.input_tensor_dtype);
    key.output_dtype = optionalDTypeTag(n.output_dtype);
    key.compute_dtype = optionalDTypeTag(n.compute_dtype);
    key.backward_output_dtype = optionalDTypeTag(n.backward_output_dtype);
    key.backward_compute_dtype = optionalDTypeTag(n.backward_compute_dtype);
    key.transpose_lhs = n.transpose_lhs;
    key.transpose_rhs = n.transpose_rhs;
    key.transpose_aux = n.transpose_aux;
    key.conv_spatial_2d = n.conv_spatial_2d;
    key.conv_spatial_3d = n.conv_spatial_3d;
    key.conv_groups = n.conv_groups;
    key.alpha_bits = scalarBits(n.alpha_fp);
    key.beta_bits = scalarBits(n.beta_fp);
    key.alpha_node = n.alpha_node;
    key.beta_node = n.beta_node;
    key.rope_sequence_axis = n.rope_sequence_axis;
    key.rope_head_dim_axis = n.rope_head_dim_axis;
    key.rope_rotary_dim = n.rope_rotary_dim;
    key.rope_base_bits = scalarBits(n.rope_base);
    key.rope_position_offset = n.rope_position_offset;
    key.rope_interleaved = n.rope_interleaved;
    key.rope_inverse = n.rope_inverse;
    key.rope_scaling_kind = static_cast<int32_t>(n.rope_scaling_kind);
    key.rope_scaling_factor_bits = scalarBits(n.rope_scaling_factor);
    key.rope_original_max_position_embeddings = n.rope_original_max_position_embeddings;
    key.rope_attention_factor_bits = scalarBits(n.rope_attention_factor);
    key.rope_yarn_beta_fast_bits = scalarBits(n.rope_yarn_beta_fast);
    key.rope_yarn_beta_slow_bits = scalarBits(n.rope_yarn_beta_slow);
    key.rope_llama3_low_freq_factor_bits = scalarBits(n.rope_llama3_low_freq_factor);
    key.rope_llama3_high_freq_factor_bits = scalarBits(n.rope_llama3_high_freq_factor);
    key.rope_long_rope_short_factor_bits.reserve(n.rope_long_rope_short_factors.size());
    for (double factor : n.rope_long_rope_short_factors)
        key.rope_long_rope_short_factor_bits.push_back(scalarBits(factor));
    key.rope_long_rope_long_factor_bits.reserve(n.rope_long_rope_long_factors.size());
    for (double factor : n.rope_long_rope_long_factors)
        key.rope_long_rope_long_factor_bits.push_back(scalarBits(factor));
    key.rope_effective_sequence_length_node = n.rope_effective_sequence_length_node;
    key.rope_position_ids_node = n.rope_position_ids_node;
    key.rope_allow_in_place_materialization = n.rope_allow_in_place_materialization;
    key.attention_use_bias = n.attention_use_bias;
    key.attention_dropout_probability_bits = scalarBits(n.attention_dropout_probability);
    key.ragged_runtime_offsets_input_slot = n.ragged_runtime_offsets_input_slot;
    key.ragged_runtime_extent_source = static_cast<int32_t>(n.ragged_runtime_extent_source);
    if (n.op == ExprOp::RAGGED_VALUEWISE_EXTENT || n.op == ExprOp::SEGMENTED_BROADCAST ||
        n.op == ExprOp::SEGMENTED_REDUCE_SUM || n.op == ExprOp::SEGMENTED_REDUCE_MIN ||
        n.op == ExprOp::SEGMENTED_REDUCE_MAX || n.op == ExprOp::SEGMENTED_REDUCE_MEAN ||
        n.op == ExprOp::MATMUL || n.op == ExprOp::RMSNORM || n.op == ExprOp::LAYERNORM) {
        key.ragged_runtime_batch_size = n.ragged_runtime_batch_size;
        key.ragged_runtime_max_active_values = n.ragged_runtime_max_active_values;
        key.ragged_runtime_elements_per_value = n.ragged_runtime_elements_per_value;
        key.segmented_broadcast_normalize_by_length = n.segmented_broadcast_normalize_by_length;
    }
    if (n.op == ExprOp::RMSNORM) {
        key.rms_norm_normalized_feature_count = n.rms_norm_normalized_feature_count;
        key.rms_norm_epsilon_bits = scalarBits(n.rms_norm_epsilon);
        key.rms_norm_fused_activation = static_cast<int32_t>(n.rms_norm_fused_activation);
        key.rms_norm_packed_row_capacity = n.rms_norm_packed_row_capacity;
    } else if (n.op == ExprOp::LAYERNORM) {
        key.layer_norm_normalized_feature_count = n.layer_norm_normalized_feature_count;
        key.layer_norm_epsilon_bits = scalarBits(n.layer_norm_epsilon);
        key.layer_norm_packed_row_capacity = n.layer_norm_packed_row_capacity;
    }

    switch (n.op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
            key.input_slot = n.input_slot;
            break;

        case ExprOp::SCALAR_FP:
            key.scalar_bits = scalarBits(n.scalar_fp);
            break;

        case ExprOp::FILL:
            key.scalar_bits = scalarBits(n.scalar_fp);
            key.fill_dims = n.fill_dims;
            break;

        default:
            if (!Expression::isLeafOp(n.op)) {
                key.lhs = n.lhs;
            }
            if (Expression::isBinaryOp(n.op)) {
                key.rhs = n.rhs;
                if (isCommutativeOp(n.op) && key.lhs > key.rhs) {
                    std::swap(key.lhs, key.rhs);
                }
            }
            if (Expression::isTernaryOp(n.op)) {
                key.rhs = n.rhs;
                key.aux = n.aux;
            }
            key.reduction_axes = n.reduction_axes;
            key.reshape_dims = n.reshape_dims;
            key.fill_dims = n.fill_dims;
            key.broadcast_dims = n.broadcast_dims;
            key.view_dims = n.view_dims;
            key.view_strides = n.view_strides;
            key.view_element_offset = n.view_element_offset;
            key.squeeze_axes = n.squeeze_axes;
            key.unsqueeze_axes = n.unsqueeze_axes;
            break;
    }

    return key;
}

static void deduplicateFusedStageExpr(PhysicalExpression& stage_expr,
                                        std::vector<CompiledStageOutput>& stage_outputs,
                                        std::vector<uint32_t>& logical_node_multiplicities) {
    if (stage_outputs.empty()) {
        throw std::runtime_error("deduplicateFusedStageExpr requires at least one stage output.");
    }

    std::vector<ExprNode> dedup_nodes;
    dedup_nodes.reserve(stage_expr.nodes.size());
    logical_node_multiplicities.clear();
    logical_node_multiplicities.reserve(stage_expr.nodes.size());

    std::unordered_map<StageNodeKey, uint32_t, StageNodeKeyHash> key_to_new_idx;
    std::vector<uint32_t> old_to_new(stage_expr.nodes.size(), UINT32_MAX);

    std::function<uint32_t(uint32_t)> remapNode = [&](uint32_t old_idx) -> uint32_t {
        if (old_idx >= stage_expr.nodes.size()) {
            throw std::runtime_error("deduplicateFusedStageExpr saw node index out of range.");
        }

        if (old_to_new[old_idx] != UINT32_MAX) {
            return old_to_new[old_idx];
        }

        ExprNode n = stage_expr.nodes[old_idx];

        if (!Expression::isLeafOp(n.op)) {
            n.lhs = remapNode(n.lhs);
        }

        if (Expression::isBinaryOp(n.op)) {
            n.rhs = remapNode(n.rhs);
        }
        if (n.op == ExprOp::ROPE && n.rope_effective_sequence_length_node != UINT32_MAX) {
            n.rope_effective_sequence_length_node = remapNode(n.rope_effective_sequence_length_node);
        }
        if (n.op == ExprOp::ROPE && n.rope_position_ids_node != UINT32_MAX) {
            n.rope_position_ids_node = remapNode(n.rope_position_ids_node);
        }
        if (Expression::isTernaryOp(n.op)) {
            n.rhs = remapNode(n.rhs);
            n.aux = remapNode(n.aux);
            if (n.alpha_node != UINT32_MAX) {
                n.alpha_node = remapNode(n.alpha_node);
            }
            if (n.beta_node != UINT32_MAX) {
                n.beta_node = remapNode(n.beta_node);
            }
        }

        if (isCommutativeOp(n.op) && Expression::isBinaryOp(n.op) && n.lhs > n.rhs) {
            std::swap(n.lhs, n.rhs);
        }

        if (isStageLocalCseEligibleOp(n.op)) {
            StageNodeKey key = makeStageNodeKey(n);
            auto it = key_to_new_idx.find(key);
            if (it != key_to_new_idx.end()) {
                if (logical_node_multiplicities.at(it->second) == std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("Fused-stage logical node multiplicity overflow.");
                }
                ++logical_node_multiplicities[it->second];
                old_to_new[old_idx] = it->second;
                return it->second;
            }

            uint32_t new_idx = static_cast<uint32_t>(dedup_nodes.size());
            dedup_nodes.push_back(std::move(n));
            logical_node_multiplicities.push_back(1);
            key_to_new_idx.emplace(std::move(key), new_idx);
            old_to_new[old_idx] = new_idx;
            return new_idx;
        }

        // Conservative default: unknown/new operations retain stage-local node
        // identity until their complete codegen semantics are audited into the key.
        uint32_t new_idx = static_cast<uint32_t>(dedup_nodes.size());
        dedup_nodes.push_back(std::move(n));
        logical_node_multiplicities.push_back(1);
        old_to_new[old_idx] = new_idx;
        return new_idx;
    };

    for (CompiledStageOutput& output : stage_outputs) {
        output.local_node_idx = remapNode(output.local_node_idx);
    }

    stage_expr.nodes = std::move(dedup_nodes);
    stage_expr.output_node = stage_outputs.front().local_node_idx;
}

static void compactFusedStageInputs(PhysicalExpression& stage_expr, std::vector<uint32_t>& stage_input_value_ids) {
    if (stage_expr.inputs.size() != stage_input_value_ids.size()) {
        throw std::runtime_error("Fused stage input metadata mismatch while compacting deduplicated stage inputs.");
    }

    std::vector<uint8_t> slot_used(stage_expr.inputs.size(), 0);
    for (const ExprNode& node : stage_expr.nodes) {
        if (node.op != ExprOp::INPUT && node.op != ExprOp::RUNTIME_SCALAR && node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            continue;
        }

        if (node.input_slot >= slot_used.size()) {
            throw std::runtime_error("Leaf input slot out of range while compacting deduplicated fused stage inputs.");
        }

        slot_used[node.input_slot] = 1;
    }

    bool needs_compaction = false;
    for (uint32_t slot = 0; slot < slot_used.size(); ++slot) {
        if (!slot_used[slot]) {
            needs_compaction = true;
            break;
        }
    }

    if (!needs_compaction) {
        return;
    }

    std::vector<uint32_t> old_to_new_slot(stage_expr.inputs.size(), UINT32_MAX);

    std::vector<NamedInput> compacted_inputs;
    compacted_inputs.reserve(stage_expr.inputs.size());

    std::vector<uint32_t> compacted_input_value_ids;
    compacted_input_value_ids.reserve(stage_input_value_ids.size());

    for (uint32_t old_slot = 0; old_slot < stage_expr.inputs.size(); ++old_slot) {
        if (!slot_used[old_slot]) {
            continue;
        }

        uint32_t new_slot = static_cast<uint32_t>(compacted_inputs.size());
        old_to_new_slot[old_slot] = new_slot;

        NamedInput input = stage_expr.inputs[old_slot];
        input.slot = new_slot;
        compacted_inputs.push_back(std::move(input));
        compacted_input_value_ids.push_back(stage_input_value_ids[old_slot]);
    }

    for (ExprNode& node : stage_expr.nodes) {
        if (node.op != ExprOp::INPUT && node.op != ExprOp::RUNTIME_SCALAR && node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            continue;
        }

        if (node.input_slot >= old_to_new_slot.size() || old_to_new_slot[node.input_slot] == UINT32_MAX) {
            throw std::runtime_error("Encountered unresolved leaf input slot while compacting deduplicated fused stage inputs.");
        }

        node.input_slot = old_to_new_slot[node.input_slot];
    }

    stage_expr.inputs = std::move(compacted_inputs);
    stage_input_value_ids = std::move(compacted_input_value_ids);
}

std::optional<uint32_t> directInputSlot(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& node = expr.nodes[node_idx];
    if (node.op != ExprOp::INPUT) {
        return std::nullopt;
    }
    return node.input_slot;
}

std::optional<DirectRaggedRuntimeExtent> directRaggedRuntimeExtent(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& marker = expr.nodes[node_idx];
    if (marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
        return std::nullopt;
    }
    if (marker.lhs == UINT32_MAX || marker.lhs >= expr.nodes.size() || marker.rhs == UINT32_MAX || marker.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RAGGED_VALUEWISE_EXTENT is missing values or offsets input.");
    }
    const ExprNode& offsets = expr.nodes[marker.rhs];
    if (offsets.op != ExprOp::INPUT || offsets.input_slot >= expr.inputs.size()) {
        throw std::runtime_error("Ragged stage-boundary runtime extent requires canonical direct-input offsets.");
    }
    if (marker.ragged_runtime_batch_size == 0 || marker.ragged_runtime_max_active_values == 0 ||
        marker.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("RAGGED_VALUEWISE_EXTENT is missing runtime partition metadata.");
    }
    return DirectRaggedRuntimeExtent{
        .values_node = marker.lhs,
        .offsets_node = marker.rhs,
        .offsets_input_slot = offsets.input_slot,
        .source = marker.ragged_runtime_extent_source,
        .batch_size = marker.ragged_runtime_batch_size,
        .max_active_values = marker.ragged_runtime_max_active_values,
        .elements_per_value = marker.ragged_runtime_elements_per_value,
    };
}

uint32_t peelExplicitTransposeChain(const PhysicalExpression& expr, uint32_t node_idx, bool& transpose_toggled) {
    transpose_toggled = false;
    uint32_t current = node_idx;
    while (current != UINT32_MAX && current < expr.nodes.size() && expr.nodes[current].op == ExprOp::TRANSPOSE) {
        const ExprNode& transpose = expr.nodes[current];
        if (transpose.lhs == UINT32_MAX || transpose.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Transpose node missing valid lhs input while peeling matmul/gemm transpose dependency.");
        }
        transpose_toggled = !transpose_toggled;
        current = transpose.lhs;
    }
    return current;
}

bool inputRequiresMaterialization(const ExprNode& node) {
    if (node.op != ExprOp::INPUT) {
        return false;
    }
    if (!node.input_tensor_dtype.has_value() || !node.output_dtype.has_value()) {
        return false;
    }
    return node.input_tensor_dtype.value() != node.output_dtype.value();
}

void collectFusableRegionStoppingAt(const PhysicalExpression& expr,
                                    uint32_t root_idx,
                                    const std::unordered_set<uint32_t>& forced_boundary_nodes,
                                    std::unordered_set<uint32_t>& region_nodes,
                                    bool allow_internal_strided_view) {
    if (forced_boundary_nodes.count(root_idx)) {
        throw std::runtime_error("collectFusableRegionStoppingAt root cannot be a forced boundary node.");
    }

    auto canTraverseInternalStridedView = [&](uint32_t view_idx) -> bool {
        if (!allow_internal_strided_view || view_idx >= expr.nodes.size() || expr.nodes[view_idx].op != ExprOp::STRIDED_VIEW) {
            return false;
        }

        // A ragged trailing slice over an already-materialized value (most notably
        // the [T, 2H] projection feeding SwiGLU) should remain a runtime storage
        // alias, not an index-mapped fused operation.  Walking the STRIDED_VIEW
        // into the fused region hides that alias from the runtime broadcast planner
        // and forces the device-runtime ragged stage onto the scalar indexed emitter.
        //
        // Keep an internal view only when externalizing it would require materializing
        // an otherwise-fusable producer. Storage-alias chains that ultimately rest on
        // a root input or an existing stage boundary are free to externalize.
        uint32_t source_idx = expr.nodes[view_idx].lhs;
        while (source_idx < expr.nodes.size() &&
               (expr.nodes[source_idx].op == ExprOp::STRIDED_VIEW || expr.nodes[source_idx].op == ExprOp::RESHAPE)) {
            source_idx = expr.nodes[source_idx].lhs;
        }
        if (source_idx >= expr.nodes.size()) {
            throw std::runtime_error("Internal strided-view source is out of range.");
        }

        const ExprNode& source = expr.nodes[source_idx];
        if (source.op == ExprOp::INPUT) {
            return inputRequiresMaterialization(source);
        }
        return !isStageBoundaryOp(source.op);
    };

    std::vector<uint32_t> stack{root_idx};

    while (!stack.empty()) {
        uint32_t node_idx = stack.back();
        stack.pop_back();

        if (forced_boundary_nodes.count(node_idx)) {
            continue;
        }

        if (!region_nodes.insert(node_idx).second) {
            continue;
        }

        const ExprNode& node = expr.nodes[node_idx];
        if (isStageBoundaryOp(node.op) && !canTraverseInternalStridedView(node_idx)) {
            throw std::runtime_error("collectFusableRegion called on stage-boundary root.");
        }

        if (Expression::isLeafOp(node.op)) {
            continue;
        }

        uint32_t lhs_idx = node.lhs;
        if (lhs_idx >= expr.nodes.size()) {
            throw std::runtime_error("Invalid lhs node index in expression.");
        }

        const ExprNode& lhs = expr.nodes[lhs_idx];
        if ((!isStageBoundaryOp(lhs.op) || canTraverseInternalStridedView(lhs_idx)) &&
            !forced_boundary_nodes.count(lhs_idx)) {
            stack.push_back(lhs_idx);
        }

        if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
            const uint32_t effective_idx = node.rope_effective_sequence_length_node;
            if (effective_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE effective sequence length node index in expression.");
            }
            if ((!isStageBoundaryOp(expr.nodes[effective_idx].op) || canTraverseInternalStridedView(effective_idx)) &&
                !forced_boundary_nodes.count(effective_idx)) {
                stack.push_back(effective_idx);
            }
        }
        if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
            const uint32_t position_ids_idx = node.rope_position_ids_node;
            if (position_ids_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE position ids node index in expression.");
            }
            if ((!isStageBoundaryOp(expr.nodes[position_ids_idx].op) || canTraverseInternalStridedView(position_ids_idx)) &&
                !forced_boundary_nodes.count(position_ids_idx)) {
                stack.push_back(position_ids_idx);
            }
        }

        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            uint32_t rhs_idx = node.rhs;
            if (rhs_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid rhs node index in expression.");
            }

            const ExprNode& rhs = expr.nodes[rhs_idx];
            if ((!isStageBoundaryOp(rhs.op) || canTraverseInternalStridedView(rhs_idx)) &&
                !forced_boundary_nodes.count(rhs_idx)) {
                stack.push_back(rhs_idx);
            }
        }

        if (Expression::isTernaryOp(node.op)) {
            uint32_t aux_idx = node.aux;
            if (aux_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid aux node index in expression.");
            }

            const ExprNode& aux = expr.nodes[aux_idx];
            if ((!isStageBoundaryOp(aux.op) || canTraverseInternalStridedView(aux_idx)) &&
                !forced_boundary_nodes.count(aux_idx)) {
                stack.push_back(aux_idx);
            }
        }
    }
}

void collectFusableRegion(const PhysicalExpression& expr, uint32_t root_idx, std::unordered_set<uint32_t>& region_nodes) {
    static const std::unordered_set<uint32_t> no_forced_boundaries;
    collectFusableRegionStoppingAt(expr, root_idx, no_forced_boundaries, region_nodes);
}

static bool subgraphContainsLogicalTranspose(const PhysicalExpression& expr, uint32_t root_idx) {
    if (root_idx >= expr.nodes.size()) {
        throw std::runtime_error("subgraphContainsLogicalTranspose root index out of range.");
    }

    std::vector<uint32_t> stack{root_idx};
    std::unordered_set<uint32_t> visited;
    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();
        if (!visited.insert(node_idx).second) {
            continue;
        }

        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::TRANSPOSE) {
            return true;
        }
        // CudaKernelExpression outputs are opaque stage boundaries. Their dependencies
        // are emitted/materialized separately through cuda_kernel_input_nodes rather
        // than lhs/rhs, so logical-transpose analysis must not descend through them.
        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            continue;
        }
        if (Expression::isLeafOp(node.op)) {
            continue;
        }
        if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed expression while searching for logical transpose.");
        }
        stack.push_back(node.lhs);
        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
                throw std::runtime_error("Malformed rhs expression while searching for logical transpose.");
            }
            stack.push_back(node.rhs);
        }
        if (Expression::isTernaryOp(node.op)) {
            if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
                throw std::runtime_error("Malformed aux expression while searching for logical transpose.");
            }
            stack.push_back(node.aux);
        }
    }
    return false;
}

void collectReachableLogicalTransposeNodes(const PhysicalExpression& expr,
                                           uint32_t root_idx,
                                           std::unordered_set<uint32_t>& visited,
                                           std::vector<uint32_t>& transpose_nodes) {
    if (root_idx >= expr.nodes.size()) {
        throw std::runtime_error("collectReachableLogicalTransposeNodes root index out of range.");
    }
    if (!visited.insert(root_idx).second) {
        return;
    }

    const ExprNode& node = expr.nodes[root_idx];
    if (node.op == ExprOp::TRANSPOSE) {
        transpose_nodes.push_back(root_idx);
    }
    // CudaKernelExpression outputs are opaque stage boundaries. Their dependencies
    // are emitted/materialized separately through cuda_kernel_input_nodes rather
    // than lhs/rhs, so logical-transpose analysis must not descend through them.
    if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
        return;
    }
    if (Expression::isLeafOp(node.op)) {
        return;
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Malformed expression while collecting logical transposes.");
    }
    collectReachableLogicalTransposeNodes(expr, node.lhs, visited, transpose_nodes);
    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed rhs expression while collecting logical transposes.");
        }
        collectReachableLogicalTransposeNodes(expr, node.rhs, visited, transpose_nodes);
    }
    if (Expression::isTernaryOp(node.op)) {
        if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Malformed aux expression while collecting logical transposes.");
        }
        collectReachableLogicalTransposeNodes(expr, node.aux, visited, transpose_nodes);
    }
}

std::vector<uint32_t> collectReachableLogicalTransposeNodes(const PhysicalExpression& expr, uint32_t root_idx) {
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> transpose_nodes;
    collectReachableLogicalTransposeNodes(expr, root_idx, visited, transpose_nodes);
    return transpose_nodes;
}

static void collectUnsupportedLogicalTransposeBoundariesImpl(const PhysicalExpression& expr,
                                                             uint32_t root_idx,
                                                             std::unordered_set<uint32_t>& visited,
                                                             std::unordered_set<uint32_t>& forced_boundaries) {
    if (root_idx >= expr.nodes.size()) {
        throw std::runtime_error("collectUnsupportedLogicalTransposeBoundaries root index out of range.");
    }
    if (!visited.insert(root_idx).second) {
        return;
    }

    const ExprNode& node = expr.nodes[root_idx];
    if (node.op == ExprOp::TRANSPOSE) {
        if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed transpose while collecting unsupported logical transpose boundaries.");
        }
        if (subgraphContainsLogicalTranspose(expr, node.lhs)) {
            forced_boundaries.insert(root_idx);
            return;
        }
    }

    // CudaKernelExpression outputs are opaque stage boundaries. Their dependencies
    // are emitted/materialized separately through cuda_kernel_input_nodes rather
    // than lhs/rhs, so logical-transpose analysis must not descend through them.
    if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
        return;
    }
    if (Expression::isLeafOp(node.op)) {
        return;
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Malformed expression while collecting unsupported logical transpose boundaries.");
    }
    collectUnsupportedLogicalTransposeBoundariesImpl(expr, node.lhs, visited, forced_boundaries);
    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed rhs expression while collecting unsupported logical transpose boundaries.");
        }
        collectUnsupportedLogicalTransposeBoundariesImpl(expr, node.rhs, visited, forced_boundaries);
    }
    if (Expression::isTernaryOp(node.op)) {
        if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Malformed aux expression while collecting unsupported logical transpose boundaries.");
        }
        collectUnsupportedLogicalTransposeBoundariesImpl(expr, node.aux, visited, forced_boundaries);
    }
}

std::unordered_set<uint32_t> collectUnsupportedLogicalTransposeBoundaries(const PhysicalExpression& expr, uint32_t root_idx) {
    std::unordered_set<uint32_t> visited;
    std::unordered_set<uint32_t> forced_boundaries;
    collectUnsupportedLogicalTransposeBoundariesImpl(expr, root_idx, visited, forced_boundaries);
    return forced_boundaries;
}

void collectBoundaryDependencies(const PhysicalExpression& expr,
                                 const std::unordered_set<uint32_t>& region_nodes,
                                 std::unordered_set<uint32_t>& boundary_nodes) {
    for (uint32_t node_idx : region_nodes) {
        const ExprNode& node = expr.nodes[node_idx];

        if (Expression::isLeafOp(node.op)) {
            continue;
        }

        uint32_t lhs_idx = node.lhs;
        if (lhs_idx >= expr.nodes.size()) {
            throw std::runtime_error("Invalid lhs node index in expression.");
        }
        if (!region_nodes.count(lhs_idx) && isStageBoundaryOp(expr.nodes[lhs_idx].op)) {
            boundary_nodes.insert(lhs_idx);
        }
        if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
            const uint32_t effective_idx = node.rope_effective_sequence_length_node;
            if (effective_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE effective sequence length node index in expression.");
            }
            if (!region_nodes.count(effective_idx) && isStageBoundaryOp(expr.nodes[effective_idx].op)) {
                boundary_nodes.insert(effective_idx);
            }
        }
        if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
            const uint32_t position_ids_idx = node.rope_position_ids_node;
            if (position_ids_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE position ids node index in expression.");
            }
            if (!region_nodes.count(position_ids_idx) && isStageBoundaryOp(expr.nodes[position_ids_idx].op)) {
                boundary_nodes.insert(position_ids_idx);
            }
        }

        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            uint32_t rhs_idx = node.rhs;
            if (rhs_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid rhs node index in expression.");
            }
            if (!region_nodes.count(rhs_idx) && isStageBoundaryOp(expr.nodes[rhs_idx].op)) {
                boundary_nodes.insert(rhs_idx);
            }
        }

        if (Expression::isTernaryOp(node.op)) {
            uint32_t aux_idx = node.aux;
            if (aux_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid aux node index in expression.");
            }
            if (!region_nodes.count(aux_idx) && isStageBoundaryOp(expr.nodes[aux_idx].op)) {
                boundary_nodes.insert(aux_idx);
            }
        }
    }
}

PhysicalExecutionStage buildFusedStage(const PhysicalExpression& expr,
                                       const std::unordered_set<uint32_t>& region_nodes,
                                       const std::vector<RequestedStageOutput>& requested_outputs,
                                       const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty()) {
        throw std::runtime_error("buildFusedStage requires at least one requested output.");
    }

    std::vector<uint32_t> sorted_nodes(region_nodes.begin(), region_nodes.end());
    std::sort(sorted_nodes.begin(), sorted_nodes.end());

    PhysicalExpression stage_expr;
    stage_expr.nodes.reserve(sorted_nodes.size());

    std::unordered_map<uint32_t, uint32_t> old_to_new_node_idx;

    std::vector<uint32_t> stage_input_value_ids;
    std::unordered_map<uint32_t, uint32_t> value_id_to_local_input_slot;

    auto getOrCreateLocalInputSlot =
        [&](uint32_t value_id, NamedInput::Kind kind, const std::optional<std::string>& preferred_name = std::nullopt) -> uint32_t {
        auto it = value_id_to_local_input_slot.find(value_id);
        if (it != value_id_to_local_input_slot.end()) {
            return it->second;
        }

        uint32_t local_slot = static_cast<uint32_t>(stage_input_value_ids.size());
        stage_input_value_ids.push_back(value_id);
        value_id_to_local_input_slot.emplace(value_id, local_slot);

        NamedInput input;
        input.name = preferred_name.has_value() ? *preferred_name : ("__arg" + std::to_string(local_slot));
        input.slot = local_slot;
        input.kind = kind;
        stage_expr.inputs.push_back(std::move(input));

        return local_slot;
    };

    for (uint32_t old_idx : sorted_nodes) {
        ExprNode new_node = expr.nodes[old_idx];

        if (new_node.op == ExprOp::INPUT || new_node.op == ExprOp::RUNTIME_SCALAR || new_node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            uint32_t value_id = new_node.input_slot;
            const NamedInput& root_input = expr.inputs.at(value_id);
            new_node.input_slot = getOrCreateLocalInputSlot(value_id, root_input.kind, root_input.name);
        } else {
            auto remapParent = [&](uint32_t old_parent, const char* field_name) -> uint32_t {
                auto it = old_to_new_node_idx.find(old_parent);
                if (it != old_to_new_node_idx.end()) {
                    return it->second;
                }

                auto out_it = node_output_value_id.find(old_parent);
                if (out_it == node_output_value_id.end()) {
                    throw std::runtime_error(std::string("Missing value id for fused stage ") + field_name + " boundary input.");
                }

                ExprNode input_node;
                input_node.op = ExprOp::INPUT;
                input_node.input_slot = getOrCreateLocalInputSlot(out_it->second, NamedInput::Kind::Tensor);

                // This local INPUT stands in for the already-materialized parent value
                // crossing a stage boundary, so it should inherit that value's dtype semantics.
                input_node.input_tensor_dtype = expr.nodes[old_parent].output_dtype;
                input_node.output_dtype = expr.nodes[old_parent].output_dtype;
                input_node.compute_dtype = expr.nodes[old_parent].compute_dtype;
                input_node.backward_output_dtype = expr.nodes[old_parent].backward_output_dtype;
                input_node.backward_compute_dtype = expr.nodes[old_parent].backward_compute_dtype;

                uint32_t new_input_idx = static_cast<uint32_t>(stage_expr.nodes.size());
                stage_expr.nodes.push_back(std::move(input_node));
                old_to_new_node_idx[old_parent] = new_input_idx;
                return new_input_idx;
            };

            if (!Expression::isLeafOp(new_node.op)) {
                new_node.lhs = remapParent(new_node.lhs, "lhs");
            }
            if (new_node.op == ExprOp::ROPE && new_node.rope_effective_sequence_length_node != UINT32_MAX) {
                new_node.rope_effective_sequence_length_node =
                    remapParent(new_node.rope_effective_sequence_length_node, "RoPE effective sequence length");
            }
            if (new_node.op == ExprOp::ROPE && new_node.rope_position_ids_node != UINT32_MAX) {
                new_node.rope_position_ids_node = remapParent(new_node.rope_position_ids_node, "RoPE position ids");
            }

            if (Expression::isBinaryOp(new_node.op) || Expression::isTernaryOp(new_node.op)) {
                new_node.rhs = remapParent(new_node.rhs, "rhs");
            }

            if (Expression::isTernaryOp(new_node.op)) {
                new_node.aux = remapParent(new_node.aux, "aux");
            }
        }

        uint32_t new_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(new_node));
        old_to_new_node_idx[old_idx] = new_idx;
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());

    for (const RequestedStageOutput& requested : requested_outputs) {
        auto it = old_to_new_node_idx.find(requested.old_root_idx);
        if (it == old_to_new_node_idx.end()) {
            throw std::runtime_error("Failed to remap fused stage output node.");
        }

        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = it->second,
            .value_id = requested.value_id,
            .materialized_layout = requested.materialized_layout,
        });
    }

    if (!stage_outputs.empty()) {
        stage_expr.output_node = stage_outputs.front().local_node_idx;
    }

    std::vector<uint32_t> logical_node_multiplicities;
    deduplicateFusedStageExpr(stage_expr, stage_outputs, logical_node_multiplicities);
    compactFusedStageInputs(stage_expr, stage_input_value_ids);

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(stage_input_value_ids),
        .outputs = std::move(stage_outputs),
        .logical_node_multiplicities = std::move(logical_node_multiplicities),
    };
}

PhysicalExecutionStage buildCudaKernelStage(const PhysicalExpression& expr,
                                            const std::vector<RequestedStageOutput>& requested_outputs,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty()) {
        throw std::runtime_error("buildCudaKernelStage requires at least one requested output.");
    }

    const ExprNode& first_output = expr.nodes.at(requested_outputs.front().old_root_idx);
    if (first_output.op != ExprOp::CUDA_KERNEL_OUTPUT) {
        throw std::runtime_error("buildCudaKernelStage called on non-CUDA-kernel output node.");
    }
    const uint32_t spec_idx = first_output.cuda_kernel_spec_index;
    if (spec_idx >= expr.cuda_kernel_expressions.size() || !expr.cuda_kernel_expressions[spec_idx]) {
        throw std::runtime_error("buildCudaKernelStage references missing CUDA kernel spec.");
    }

    PhysicalExpression stage_expr;
    stage_expr.cuda_kernel_expressions.push_back(expr.cuda_kernel_expressions[spec_idx]);

    std::vector<uint32_t> stage_input_value_ids;
    std::vector<uint32_t> local_input_node_indices;
    local_input_node_indices.reserve(first_output.cuda_kernel_input_nodes.size());

    for (uint32_t input_idx : first_output.cuda_kernel_input_nodes) {
        if (input_idx >= expr.nodes.size()) {
            throw std::runtime_error("buildCudaKernelStage input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[input_idx];
        uint32_t value_id = UINT32_MAX;
        NamedInput::Kind input_kind = NamedInput::Kind::Tensor;
        std::string local_name = "__arg" + std::to_string(stage_input_value_ids.size());
        if ((parent.op == ExprOp::INPUT || parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) &&
            !inputRequiresMaterialization(parent)) {
            value_id = parent.input_slot;
            if (value_id >= expr.inputs.size()) {
                throw std::runtime_error("buildCudaKernelStage root input slot out of range.");
            }
            input_kind = expr.inputs[value_id].kind;
            local_name = expr.inputs[value_id].name;
        } else {
            auto value_it = node_output_value_id.find(input_idx);
            if (value_it == node_output_value_id.end()) {
                throw std::runtime_error("buildCudaKernelStage missing value id for kernel input dependency.");
            }
            value_id = value_it->second;
        }

        const uint32_t local_slot = static_cast<uint32_t>(stage_input_value_ids.size());
        stage_input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{local_name, local_slot, input_kind});

        ExprNode local_input;
        local_input.op = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR ? ExprOp::TENSOR_RUNTIME_SCALAR
                         : parent.op == ExprOp::RUNTIME_SCALAR      ? ExprOp::RUNTIME_SCALAR
                                                                    : ExprOp::INPUT;
        local_input.input_slot = local_slot;
        local_input.input_tensor_dtype = parent.output_dtype;
        local_input.output_dtype = parent.output_dtype;
        local_input.compute_dtype = parent.compute_dtype;
        local_input.backward_output_dtype = parent.backward_output_dtype;
        local_input.backward_compute_dtype = parent.backward_compute_dtype;

        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(local_input));
        local_input_node_indices.push_back(local_node_idx);
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());
    for (const RequestedStageOutput& requested : requested_outputs) {
        const ExprNode& old_node = expr.nodes.at(requested.old_root_idx);
        if (old_node.op != ExprOp::CUDA_KERNEL_OUTPUT || old_node.cuda_kernel_spec_index != spec_idx) {
            throw std::runtime_error("buildCudaKernelStage requested output does not belong to the same CUDA kernel spec.");
        }
        if (old_node.cuda_kernel_input_nodes != first_output.cuda_kernel_input_nodes) {
            throw std::runtime_error("buildCudaKernelStage requested outputs have mismatched input ABI nodes.");
        }

        ExprNode new_node = old_node;
        new_node.cuda_kernel_spec_index = 0;
        new_node.cuda_kernel_input_nodes = local_input_node_indices;
        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(new_node));
        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = local_node_idx,
            .value_id = requested.value_id,
            .materialized_layout = requested.materialized_layout,
        });
    }

    return PhysicalExecutionStage{
        PhysicalExecutionStage::Kind::CudaKernel, std::move(stage_expr), std::move(stage_input_value_ids), std::move(stage_outputs), {}};
}

PhysicalExecutionStage buildReductionStage(const PhysicalExpression& expr,
                                           uint32_t node_idx,
                                           uint32_t output_value_id,
                                           const std::string& output_name,
                                           const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isReductionOp(node.op)) {
        throw std::runtime_error("buildReductionStage called on non-reduction node.");
    }

    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("Reduction node missing lhs input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});

    ExprNode reduction = node;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(1);
    std::optional<DataType> actual_input_dtype = std::nullopt;

    uint32_t parent_idx = reduction.lhs;
    if (parent_idx >= expr.nodes.size()) {
        throw std::runtime_error("Reduction input node index out of range.");
    }

    const ExprNode& parent = expr.nodes[parent_idx];
    auto out_it = node_output_value_id.find(parent_idx);
    if (out_it != node_output_value_id.end()) {
        input_value_ids.push_back(out_it->second);
        actual_input_dtype = parent.output_dtype;
    } else if (parent.op == ExprOp::INPUT) {
        input_value_ids.push_back(parent.input_slot);
        actual_input_dtype = parent.input_tensor_dtype;
    } else {
        throw std::runtime_error("Missing value id for reduction input.");
    }

    if (!parent.output_dtype.has_value()) {
        throw std::runtime_error("Reduction parent node is missing resolved output_dtype.");
    }
    if (!actual_input_dtype.has_value()) {
        throw std::runtime_error("Reduction parent node is missing resolved actual input dtype.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, actual_input_dtype.value());

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;

    // This local INPUT node represents the already-materialized value produced by the parent expression feeding the
    // reduction. Dense value and arg reductions consume that storage dtype directly; FP32 conversion happens lazily
    // inside the central CUB reduction iterator rather than through a materialized compatibility tensor.
    input_node.input_tensor_dtype = supported_input_dtype;
    input_node.output_dtype = supported_input_dtype;
    input_node.compute_dtype = defaultComputeDType(supported_input_dtype);
    input_node.backward_output_dtype = supported_input_dtype;
    input_node.backward_compute_dtype = defaultComputeDType(supported_input_dtype);

    stage_expr.nodes.push_back(std::move(input_node));

    reduction.lhs = 0;
    reduction.rhs = UINT32_MAX;
    reduction.reduction_axes = node.reduction_axes;
    reduction.squeeze_axes = node.squeeze_axes;
    reduction.compute_dtype = node.compute_dtype;

    stage_expr.nodes.push_back(std::move(reduction));
    stage_expr.output_node = 1;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 1,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = isArgMinMaxOp(node.op) ? PhysicalExecutionStage::Kind::ArgMinMax : PhysicalExecutionStage::Kind::Reduction,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static bool isArgScanExpressionOp(ScanOp op) { return op == ScanOp::ArgMin || op == ScanOp::ArgMax; }

static bool isValueScanExpressionOp(ScanOp op) { return op == ScanOp::Min || op == ScanOp::Max; }

static bool scanOpsAreValueIndexPair(ScanOp a, ScanOp b) {
    return (a == ScanOp::Min && b == ScanOp::ArgMin) || (a == ScanOp::ArgMin && b == ScanOp::Min) ||
           (a == ScanOp::Max && b == ScanOp::ArgMax) || (a == ScanOp::ArgMax && b == ScanOp::Max);
}

static bool scanNodesCanShareValueIndexStage(const ExprNode& a, const ExprNode& b) {
    if (!isScanOp(a.op) || !isScanOp(b.op) || a.op != b.op) {
        return false;
    }
    if (!scanOpsAreValueIndexPair(a.scan_op, b.scan_op)) {
        return false;
    }
    return a.lhs == b.lhs && a.rhs == b.rhs && a.scan_mode == b.scan_mode && a.scan_axis == b.scan_axis &&
           a.scan_reverse == b.scan_reverse;
}

uint32_t findPairedScanNode(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return UINT32_MAX;
    }
    const ExprNode& root = expr.nodes[node_idx];
    if (!isScanOp(root.op) || (!isValueScanExpressionOp(root.scan_op) && !isArgScanExpressionOp(root.scan_op))) {
        return UINT32_MAX;
    }
    for (uint32_t candidate_idx = 0; candidate_idx < expr.nodes.size(); ++candidate_idx) {
        if (candidate_idx == node_idx) {
            continue;
        }
        if (scanNodesCanShareValueIndexStage(root, expr.nodes[candidate_idx])) {
            return candidate_idx;
        }
    }
    return UINT32_MAX;
}

PhysicalExecutionStage buildSegmentedReductionStage(const PhysicalExpression& expr,
                                                              uint32_t node_idx,
                                                              uint32_t output_value_id,
                                                              const std::string& output_name,
                                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isSegmentedReduceOp(node.op)) {
        throw std::runtime_error("buildSegmentedReductionStage called on non-segmented-reduction node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-reduction node missing values or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-reduction ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-reduction ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for segmented-reduction ") + what + ".");
    };

    const auto [values_value_id, values_dtype] = resolve_stage_parent(node.lhs, "values");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");
    if (!SegmentedReducer::isOffsetDataTypeSupported(offsets_dtype)) {
        throw std::runtime_error("Expression segmented-reduction offsets dtype is not supported.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    ExprNode values_node;
    values_node.op = ExprOp::INPUT;
    values_node.input_slot = 0;
    values_node.input_tensor_dtype = values_dtype;
    values_node.output_dtype = values_dtype;
    values_node.compute_dtype = values_dtype;
    values_node.backward_output_dtype = values_dtype;
    values_node.backward_compute_dtype = values_dtype;
    stage_expr.nodes.push_back(std::move(values_node));

    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    ExprNode offsets_node;
    offsets_node.op = ExprOp::INPUT;
    offsets_node.input_slot = 1;
    offsets_node.input_tensor_dtype = offsets_dtype;
    offsets_node.output_dtype = offsets_dtype;
    offsets_node.compute_dtype = offsets_dtype;
    offsets_node.backward_output_dtype = offsets_dtype;
    offsets_node.backward_compute_dtype = offsets_dtype;
    stage_expr.nodes.push_back(std::move(offsets_node));

    ExprNode reduction = node;
    reduction.lhs = 0;
    reduction.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(reduction));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::SegmentedReduction,
        .expr = std::move(stage_expr),
        .input_value_ids = {values_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildSegmentedBroadcastStage(const PhysicalExpression& expr,
                                                            uint32_t node_idx,
                                                            uint32_t output_value_id,
                                                            const std::string& output_name,
                                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isSegmentedBroadcastOp(node.op)) {
        throw std::runtime_error("buildSegmentedBroadcastStage called on non-segmented-broadcast node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-broadcast node missing per-segment values or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-broadcast ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-broadcast ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for segmented-broadcast ") + what + ".");
    };

    const auto [values_value_id, values_dtype] = resolve_stage_parent(node.lhs, "values");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    ExprNode values_node;
    values_node.op = ExprOp::INPUT;
    values_node.input_slot = 0;
    values_node.input_tensor_dtype = values_dtype;
    values_node.output_dtype = values_dtype;
    values_node.compute_dtype = values_dtype;
    values_node.backward_output_dtype = values_dtype;
    values_node.backward_compute_dtype = values_dtype;
    stage_expr.nodes.push_back(std::move(values_node));

    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    ExprNode offsets_node;
    offsets_node.op = ExprOp::INPUT;
    offsets_node.input_slot = 1;
    offsets_node.input_tensor_dtype = offsets_dtype;
    offsets_node.output_dtype = offsets_dtype;
    offsets_node.compute_dtype = offsets_dtype;
    offsets_node.backward_output_dtype = offsets_dtype;
    offsets_node.backward_compute_dtype = offsets_dtype;
    stage_expr.nodes.push_back(std::move(offsets_node));

    ExprNode broadcast = node;
    broadcast.lhs = 0;
    broadcast.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(broadcast));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::SegmentedBroadcast,
        .expr = std::move(stage_expr),
        .input_value_ids = {values_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            const std::vector<RequestedStageOutput>& requested_outputs,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty() || requested_outputs.size() > 2) {
        throw std::runtime_error("buildScanStage requires one scan output, or a paired value/index scan output.");
    }

    const ExprNode& first_node = expr.nodes.at(requested_outputs.front().old_root_idx);
    if (!isScanOp(first_node.op)) {
        throw std::runtime_error("buildScanStage called on non-scan node.");
    }
    if (requested_outputs.size() == 2) {
        const ExprNode& second_node = expr.nodes.at(requested_outputs[1].old_root_idx);
        if (!scanNodesCanShareValueIndexStage(first_node, second_node)) {
            throw std::runtime_error("buildScanStage paired outputs must be matching min/arg_min or max/arg_max scans.");
        }
    }

    const ExprNode& node = first_node;
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Scan node missing lhs input.");
    }
    if (node.op == ExprOp::SEGMENTED_SCAN && (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size())) {
        throw std::runtime_error("segmented_scan node missing offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Scan ") + what + " parent node is missing resolved output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Scan ") + what + " input node is missing resolved input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for scan ") + what + ".");
    };

    const auto [input_value_id, actual_input_dtype] = resolve_stage_parent(node.lhs, "input");

    for (const RequestedStageOutput& requested : requested_outputs) {
        const ExprNode& requested_node = expr.nodes.at(requested.old_root_idx);
        if (!requested_node.output_dtype.has_value()) {
            throw std::runtime_error("Scan node is missing resolved output dtype.");
        }
        // The arg scan writes a paired scan's values, in the input's dtype (compileScan checks a lone scan's pair).
        const bool arg_scan = requested_node.scan_op == ScanOp::ArgMin || requested_node.scan_op == ScanOp::ArgMax;
        if (requested_outputs.size() == 2 && !arg_scan && actual_input_dtype != requested_node.output_dtype.value()) {
            throw std::runtime_error("A paired scan's values are written in its input's dtype.");
        }
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.op == ExprOp::SEGMENTED_SCAN ? 2 : 1);
    input_value_ids.push_back(input_value_id);

    std::optional<DataType> offsets_dtype = std::nullopt;
    if (node.op == ExprOp::SEGMENTED_SCAN) {
        const auto [offsets_value_id, actual_offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");
        if (!SegmentedScan::isOffsetDataTypeSupported(actual_offsets_dtype)) {
            throw std::runtime_error("Expression segmented_scan offsets must be UINT32 or UINT64.");
        }
        input_value_ids.push_back(offsets_value_id);
        offsets_dtype = actual_offsets_dtype;
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;
    input_node.input_tensor_dtype = actual_input_dtype;
    input_node.output_dtype = actual_input_dtype;
    input_node.compute_dtype = actual_input_dtype;
    input_node.backward_output_dtype = actual_input_dtype;
    input_node.backward_compute_dtype = actual_input_dtype;
    stage_expr.nodes.push_back(std::move(input_node));

    if (node.op == ExprOp::SEGMENTED_SCAN) {
        stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
        ExprNode offsets_node;
        offsets_node.op = ExprOp::INPUT;
        offsets_node.input_slot = 1;
        offsets_node.input_tensor_dtype = offsets_dtype.value();
        offsets_node.output_dtype = offsets_dtype.value();
        offsets_node.compute_dtype = offsets_dtype.value();
        offsets_node.backward_output_dtype = offsets_dtype.value();
        offsets_node.backward_compute_dtype = offsets_dtype.value();
        stage_expr.nodes.push_back(std::move(offsets_node));
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());
    uint32_t arg_local_node_idx = UINT32_MAX;

    for (const RequestedStageOutput& requested : requested_outputs) {
        ExprNode scan = expr.nodes.at(requested.old_root_idx);
        scan.lhs = 0;
        scan.rhs = node.op == ExprOp::SEGMENTED_SCAN ? 1 : UINT32_MAX;
        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scan));
        if (isArgScanExpressionOp(stage_expr.nodes.back().scan_op)) {
            arg_local_node_idx = local_node_idx;
        }
        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = local_node_idx,
            .value_id = requested.value_id,
        });
    }

    if (requested_outputs.size() == 2 && arg_local_node_idx == UINT32_MAX) {
        throw std::runtime_error("Paired scan stage is missing its arg scan output.");
    }
    stage_expr.output_node = requested_outputs.size() == 2 ? arg_local_node_idx : stage_outputs.front().local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Scan,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t output_value_id,
                                            const std::string& output_name,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    return buildScanStage(expr,
                          std::vector<RequestedStageOutput>{RequestedStageOutput{
                              .name = output_name,
                              .old_root_idx = node_idx,
                              .value_id = output_value_id,
                          }},
                          node_output_value_id);
}

PhysicalExecutionStage buildSoftmaxStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isSoftmaxOp(node.op)) {
        throw std::runtime_error("buildSoftmaxStage called on non-softmax node.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        if (parent_idx == UINT32_MAX || parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Softmax stage input node is missing or out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for softmax stage input.");
        }
        if (!actual_input_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("Softmax stage input parent is missing resolved dtype metadata.");
        }

        DataType local_dtype = actual_input_dtype.value();
        if (!structural_input) {
            local_dtype = toSupportedInputDType(node.op, local_dtype);
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = local_dtype;
        input_node.output_dtype = local_dtype;
        input_node.compute_dtype = structural_input ? local_dtype : defaultComputeDType(local_dtype);
        input_node.backward_output_dtype = local_dtype;
        input_node.backward_compute_dtype = input_node.compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    ExprNode softmax = node;
    if (node.op == ExprOp::SOFTMAX) {
        if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Softmax node missing lhs input.");
        }
        const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
        add_local_input(extent.has_value() ? extent->values_node : node.lhs, 0);
        softmax.lhs = 0;
        softmax.rhs = UINT32_MAX;
        softmax.aux = UINT32_MAX;
        if (extent.has_value()) {
            add_local_input(extent->offsets_node, 1, true);
            softmax.ragged_runtime_offsets_input_slot = 1;
            softmax.ragged_runtime_batch_size = extent->batch_size;
            softmax.ragged_runtime_max_active_values = extent->max_active_values;
            softmax.ragged_runtime_elements_per_value = extent->elements_per_value;
        }
    } else {
        if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
            node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Ragged Softmax backward node is missing Y, dY, or offsets.");
        }
        const std::optional<uint32_t> aux_slot = directInputSlot(expr, node.aux);
        if (!aux_slot.has_value() || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
            throw std::runtime_error("Ragged Softmax backward requires canonical row-partition metadata.");
        }
        add_local_input(node.lhs, 0);
        add_local_input(node.rhs, 1);
        add_local_input(node.aux, 2, true);
        softmax.lhs = 0;
        softmax.rhs = 1;
        softmax.aux = 2;
        softmax.ragged_runtime_offsets_input_slot = 2;
    }

    stage_expr.nodes.push_back(std::move(softmax));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Softmax,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildRmsNormStage(const PhysicalExpression& expr,
                                         uint32_t node_idx,
                                         uint32_t output_value_id,
                                         const std::string& output_name,
                                         const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isRmsNormOp(node.op)) {
        throw std::runtime_error("buildRmsNormStage called on non-RMSNorm node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm node missing input or scale.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(3);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        std::optional<DataType> output_dtype = std::nullopt;
        std::optional<DataType> compute_dtype = std::nullopt;
        std::optional<DataType> backward_output_dtype = std::nullopt;
        std::optional<DataType> backward_compute_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else {
            throw std::runtime_error("Missing value id for RMSNorm input.");
        }

        if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
            throw std::runtime_error("RMSNorm input parent is missing resolved dtype metadata.");
        }

        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = output_dtype.value();
        if (structural_input) {
            // Canonical row-partition offsets are structural integer metadata, not a
            // numeric RMSNorm operand. Preserve their exact dtype instead of asking
            // the floating-point compute-dtype policy to promote UINT32/UINT64.
            input_node.compute_dtype = actual_input_dtype.value();
            input_node.backward_output_dtype = actual_input_dtype.value();
            input_node.backward_compute_dtype = actual_input_dtype.value();
        } else {
            input_node.compute_dtype = compute_dtype.value_or(defaultComputeDType(actual_input_dtype.value(), output_dtype.value()));
            input_node.backward_output_dtype = backward_output_dtype.value_or(output_dtype.value());
            input_node.backward_compute_dtype = backward_compute_dtype.value_or(input_node.compute_dtype.value());
        }
        stage_expr.nodes.push_back(std::move(input_node));
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    add_local_input(node.rhs, 1);
    if (ragged_extent.has_value()) {
        add_local_input(ragged_extent->offsets_node, 2, true);
    }

    ExprNode rms_norm = node;
    rms_norm.lhs = 0;
    rms_norm.rhs = 1;
    rms_norm.aux = UINT32_MAX;
    if (ragged_extent.has_value()) {
        rms_norm.ragged_runtime_offsets_input_slot = 2;
        rms_norm.ragged_runtime_batch_size = ragged_extent->batch_size;
        rms_norm.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        rms_norm.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    stage_expr.nodes.push_back(std::move(rms_norm));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RmsNorm,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildLayerNormStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isLayerNormOp(node.op)) {
        throw std::runtime_error("buildLayerNormStage called on non-LayerNorm node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm node is missing input, scale, or bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(4);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for LayerNorm input.");
        }
        if (!actual_input_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("LayerNorm input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        if (structural_input) {
            input_node.compute_dtype = actual_input_dtype.value();
            input_node.backward_output_dtype = actual_input_dtype.value();
            input_node.backward_compute_dtype = actual_input_dtype.value();
        } else {
            input_node.compute_dtype = parent.compute_dtype.value_or(
                defaultComputeDType(actual_input_dtype.value(), parent.output_dtype.value()));
            input_node.backward_output_dtype = parent.backward_output_dtype.value_or(parent.output_dtype.value());
            input_node.backward_compute_dtype = parent.backward_compute_dtype.value_or(input_node.compute_dtype.value());
        }
        stage_expr.nodes.push_back(std::move(input_node));
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    add_local_input(node.rhs, 1);
    add_local_input(node.aux, 2);
    if (ragged_extent.has_value()) {
        add_local_input(ragged_extent->offsets_node, 3, true);
    }

    ExprNode layer_norm = node;
    layer_norm.lhs = 0;
    layer_norm.rhs = 1;
    layer_norm.aux = 2;
    if (ragged_extent.has_value()) {
        layer_norm.ragged_runtime_offsets_input_slot = 3;
        layer_norm.ragged_runtime_batch_size = ragged_extent->batch_size;
        layer_norm.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        layer_norm.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    stage_expr.nodes.push_back(std::move(layer_norm));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::LayerNorm,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

// A fold (direct_conv1d_fold) has no filter input: the tap planes (0), the bias when it is a tensor, then the offsets.
// One DIRECT_CONV1D node as a stage. Local inputs: x (0; the values behind a ragged extent marker), the filter (1),
// the bias when it is a tensor (2), then the ragged offsets (structural). A constant bias stays a local SCALAR_FP.
PhysicalExecutionStage buildDirectConv1dStage(const PhysicalExpression& expr,
                                              uint32_t node_idx,
                                              uint32_t output_value_id,
                                              const std::string& output_name,
                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConv1dForwardOp(node.op)) {
        throw std::runtime_error("buildDirectConv1dStage called on a non-direct-Conv1D node.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D node is missing its input, filter, or bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto add_local_input = [&](uint32_t parent_idx, bool structural_input) {
        const ExprNode& parent = expr.nodes[parent_idx];
        const uint32_t local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            throw std::runtime_error("Missing value id for a direct Conv1D input.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Direct Conv1D input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = structural_input ? actual_input_dtype : parent.output_dtype.value_or(actual_input_dtype.value());
        input_node.compute_dtype = input_node.output_dtype;
        input_node.backward_output_dtype = input_node.output_dtype;
        input_node.backward_compute_dtype = input_node.output_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return local_slot;
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    ExprNode conv = node;
    conv.lhs = add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, false);
    const bool fold = node.direct_conv1d_fold;
    if (fold && expr.nodes[node.rhs].op != ExprOp::SCALAR_FP) {
        throw std::runtime_error("A direct Conv1D fold's filter operand must be a scalar constant.");
    }
    if (!fold) {
        conv.rhs = add_local_input(node.rhs, false);
    }
    const ExprNode& bias = expr.nodes[node.aux];
    const bool constant_bias = bias.op == ExprOp::SCALAR_FP;
    if (!constant_bias) {
        conv.aux = add_local_input(node.aux, false);
    }
    if (ragged_extent.has_value()) {
        conv.ragged_runtime_offsets_input_slot = add_local_input(ragged_extent->offsets_node, true);
    }
    if (constant_bias) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        conv.aux = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    if (fold) {
        ExprNode scalar = expr.nodes[node.rhs];
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        conv.rhs = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    stage_expr.nodes.push_back(std::move(conv));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConv1d,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// A fold's routes have no filter input: y or the kept z, where the derivative is taken (0), dY (1), the bias when it is
// a tensor, then the offsets.
// One DIRECT_CONV1D_BACKWARD_* route as a stage (mergeDirectConv1dBackwardStages joins a convolution's routes). Local
// inputs: x (0; the values behind a ragged extent marker), the filter (1), dY (2), the bias when it is a tensor (3),
// then the ragged offsets (structural). A constant bias stays a local SCALAR_FP.
PhysicalExecutionStage buildDirectConv1dBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConv1dBackwardOp(node.op)) {
        throw std::runtime_error("buildDirectConv1dBackwardStage called on a node that is not a direct Conv1D gradient.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size() ||
        node.alpha_node >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D gradient is missing x, the filter, dY or the bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto add_local_input = [&](uint32_t parent_idx, bool structural_input) {
        const ExprNode& parent = expr.nodes[parent_idx];
        const uint32_t local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        if (const auto out_it = node_output_value_id.find(parent_idx); out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            throw std::runtime_error("Missing value id for a direct Conv1D gradient input.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Direct Conv1D gradient input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = structural_input ? actual_input_dtype : parent.output_dtype.value_or(actual_input_dtype.value());
        input_node.compute_dtype = input_node.output_dtype;
        input_node.backward_output_dtype = input_node.output_dtype;
        input_node.backward_compute_dtype = input_node.output_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return local_slot;
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    ExprNode route = node;
    route.lhs = add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, false);
    const bool fold = node.direct_conv1d_fold;
    if (fold && (expr.nodes[node.rhs].op != ExprOp::SCALAR_FP || !ragged_extent.has_value())) {
        throw std::runtime_error("A direct Conv1D fold's gradient takes a scalar for the filter and its output behind an extent marker.");
    }
    if (!fold) {
        route.rhs = add_local_input(node.rhs, false);
    }
    const std::optional<DirectRaggedRuntimeExtent> dy_extent = directRaggedRuntimeExtent(expr, node.aux);
    if (dy_extent.has_value() && (!ragged_extent.has_value() || dy_extent->offsets_input_slot != ragged_extent->offsets_input_slot)) {
        throw std::runtime_error("Direct Conv1D gradient dY carries a row partition other than x's.");
    }
    route.aux = add_local_input(dy_extent.has_value() ? dy_extent->values_node : node.aux, false);
    const ExprNode& bias = expr.nodes[node.alpha_node];
    const bool constant_bias = bias.op == ExprOp::SCALAR_FP;
    if (!constant_bias) {
        route.alpha_node = add_local_input(node.alpha_node, false);
    }
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = add_local_input(ragged_extent->offsets_node, true);
    }
    if (constant_bias) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        route.alpha_node = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    if (fold) {
        ExprNode scalar = expr.nodes[node.rhs];
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        route.rhs = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConv1dBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

static bool isEmbeddingRootFusionOp(ExprOp op) {
    switch (op) {
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::NEG:
            return true;
        default:
            return false;
    }
}

static bool collectEmbeddingRootFusionNodes(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t& embedding_node_idx,
                                            std::unordered_set<uint32_t>& region) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (isEmbeddingLookupOp(node.op)) {
        if (embedding_node_idx != UINT32_MAX && embedding_node_idx != node_idx) {
            return false;
        }
        embedding_node_idx = node_idx;
        region.insert(node_idx);
        return true;
    }

    if (node.op == ExprOp::INPUT || node.op == ExprOp::SCALAR_FP) {
        return true;
    }

    if (!isEmbeddingRootFusionOp(node.op)) {
        return false;
    }

    bool ok = true;
    bool saw_embedding = false;
    auto visit_parent = [&](uint32_t parent_idx) {
        if (parent_idx == UINT32_MAX) {
            ok = false;
            return;
        }
        const uint32_t before = embedding_node_idx;
        if (!collectEmbeddingRootFusionNodes(expr, parent_idx, embedding_node_idx, region)) {
            ok = false;
            return;
        }
        if (embedding_node_idx != UINT32_MAX && (before == UINT32_MAX || before == embedding_node_idx)) {
            saw_embedding = true;
        }
    };

    visit_parent(node.lhs);
    if (node.op != ExprOp::NEG) {
        visit_parent(node.rhs);
    }
    if (!ok || embedding_node_idx == UINT32_MAX || !saw_embedding) {
        return false;
    }

    region.insert(node_idx);
    return true;
}

bool canBuildEmbeddingRootFusedStage(const PhysicalExpression& expr, uint32_t root_idx, uint32_t& embedding_node_idx) {
    embedding_node_idx = UINT32_MAX;
    std::unordered_set<uint32_t> region;
    if (!collectEmbeddingRootFusionNodes(expr, root_idx, embedding_node_idx, region)) {
        return false;
    }
    return embedding_node_idx != UINT32_MAX && embedding_node_idx != root_idx;
}

PhysicalExecutionStage buildEmbeddingRootFusedStage(const PhysicalExpression& expr,
                                                          uint32_t root_idx,
                                                          uint32_t output_value_id,
                                                          const std::string& output_name,
                                                          const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    uint32_t embedding_node_idx = UINT32_MAX;
    std::unordered_set<uint32_t> region;
    if (!collectEmbeddingRootFusionNodes(expr, root_idx, embedding_node_idx, region) || embedding_node_idx == UINT32_MAX ||
        embedding_node_idx == root_idx) {
        throw std::runtime_error("buildEmbeddingRootFusedStage called for a non-fusible embedding-root expression.");
    }

    const ExprNode& embedding = expr.nodes[embedding_node_idx];
    if (embedding.lhs == UINT32_MAX || embedding.rhs == UINT32_MAX || embedding.lhs >= expr.nodes.size() || embedding.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Embedding-root fused stage has malformed EmbeddingLookup inputs.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    std::unordered_map<uint32_t, uint32_t> local_node_by_old;
    std::unordered_map<uint32_t, uint32_t> local_input_slot_by_old;

    auto add_local_input = [&](uint32_t parent_idx, uint32_t forced_slot) -> uint32_t {
        auto existing = local_node_by_old.find(parent_idx);
        if (existing != local_node_by_old.end()) {
            return existing->second;
        }
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Embedding-root fused stage input parent is out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        if (parent.op != ExprOp::INPUT) {
            throw std::runtime_error("Embedding-root fusion currently supports only direct tensor inputs as external operands.");
        }
        if (!parent.input_tensor_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("Embedding-root fusion input is missing dtype metadata.");
        }
        const uint32_t local_slot = forced_slot == UINT32_MAX ? static_cast<uint32_t>(stage_expr.inputs.size()) : forced_slot;
        if (local_slot != stage_expr.inputs.size()) {
            throw std::runtime_error("Embedding-root fusion internal input slots must be appended in order.");
        }
        uint32_t value_id = parent.input_slot;
        auto value_it = node_output_value_id.find(parent_idx);
        if (value_it != node_output_value_id.end()) {
            value_id = value_it->second;
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{std::string("__arg") + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = parent.input_tensor_dtype.value();
        input_node.output_dtype = parent.output_dtype.value();
        input_node.compute_dtype = parent.compute_dtype.value_or(parent.output_dtype.value());
        input_node.backward_output_dtype = parent.backward_output_dtype.value_or(parent.output_dtype.value());
        input_node.backward_compute_dtype = parent.backward_compute_dtype.value_or(input_node.compute_dtype.value());
        const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(input_node));
        local_node_by_old[parent_idx] = local_idx;
        local_input_slot_by_old[parent_idx] = local_slot;
        return local_idx;
    };

    add_local_input(embedding.lhs, 0);
    add_local_input(embedding.rhs, 1);

    std::function<uint32_t(uint32_t)> copy_node = [&](uint32_t old_idx) -> uint32_t {
        auto existing = local_node_by_old.find(old_idx);
        if (existing != local_node_by_old.end()) {
            return existing->second;
        }
        if (old_idx >= expr.nodes.size()) {
            throw std::runtime_error("Embedding-root fusion node index out of range.");
        }
        const ExprNode& old = expr.nodes[old_idx];
        if (old.op == ExprOp::INPUT) {
            return add_local_input(old_idx, UINT32_MAX);
        }
        if (old.op == ExprOp::SCALAR_FP) {
            ExprNode scalar = old;
            const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
            stage_expr.nodes.push_back(std::move(scalar));
            local_node_by_old[old_idx] = local_idx;
            return local_idx;
        }
        if (old_idx == embedding_node_idx) {
            ExprNode lookup = old;
            lookup.lhs = local_node_by_old.at(embedding.lhs);
            lookup.rhs = local_node_by_old.at(embedding.rhs);
            lookup.aux = UINT32_MAX;
            const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
            stage_expr.nodes.push_back(std::move(lookup));
            local_node_by_old[old_idx] = local_idx;
            return local_idx;
        }
        if (!isEmbeddingRootFusionOp(old.op)) {
            throw std::runtime_error("Embedding-root fusion encountered an unsupported epilogue op.");
        }
        ExprNode copy = old;
        copy.lhs = copy_node(old.lhs);
        if (old.op != ExprOp::NEG) {
            copy.rhs = copy_node(old.rhs);
        } else {
            copy.rhs = UINT32_MAX;
        }
        copy.aux = UINT32_MAX;
        const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(copy));
        local_node_by_old[old_idx] = local_idx;
        return local_idx;
    };

    const uint32_t local_root = copy_node(root_idx);
    stage_expr.output_node = local_root;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{.name = output_name, .local_node_idx = local_root, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::EmbeddingLookup,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

PhysicalExecutionStage buildEmbeddingLookupStage(const PhysicalExpression& expr,
                                                 uint32_t node_idx,
                                                 uint32_t output_value_id,
                                                 const std::string& output_name,
                                                 const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isEmbeddingLookupOp(node.op)) {
        throw std::runtime_error("buildEmbeddingLookupStage called on non-EmbeddingLookup node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("EmbeddingLookup node missing indices or weights input.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2);

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        std::optional<DataType> output_dtype = std::nullopt;
        std::optional<DataType> compute_dtype = std::nullopt;
        std::optional<DataType> backward_output_dtype = std::nullopt;
        std::optional<DataType> backward_compute_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else {
            throw std::runtime_error("Missing value id for EmbeddingLookup input.");
        }
        if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
            throw std::runtime_error("EmbeddingLookup parent is missing resolved dtype metadata.");
        }

        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{std::string("__arg") + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = output_dtype.value();
        input_node.compute_dtype = compute_dtype.value_or(output_dtype.value());
        input_node.backward_output_dtype = backward_output_dtype.value_or(output_dtype.value());
        input_node.backward_compute_dtype = backward_compute_dtype.value_or(input_node.compute_dtype.value());
        stage_expr.nodes.push_back(std::move(input_node));
    };

    add_local_input(node.lhs, 0);
    add_local_input(node.rhs, 1);

    ExprNode lookup = node;
    lookup.lhs = 0;
    lookup.rhs = 1;
    lookup.aux = UINT32_MAX;
    stage_expr.nodes.push_back(std::move(lookup));
    stage_expr.output_node = 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{.name = output_name, .local_node_idx = 2, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::EmbeddingLookup,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

PhysicalExecutionStage buildTakeAlongAxisBackwardStage(const PhysicalExpression& expr,
                                                       uint32_t node_idx,
                                                       uint32_t output_value_id,
                                                       const std::string& output_name,
                                                       const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isTakeAlongAxisBackwardOp(node.op)) {
        throw std::runtime_error("buildTakeAlongAxisBackwardStage called on non-take_along_axis_backward node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("take_along_axis_backward node missing its gradient or indices input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("take_along_axis_backward ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("take_along_axis_backward ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for take_along_axis_backward ") + what + ".");
    };

    const auto [grad_value_id, grad_dtype] = resolve_stage_parent(node.lhs, "gradient");
    const auto [indices_value_id, indices_dtype] = resolve_stage_parent(node.rhs, "indices");

    auto local_input = [](uint32_t slot, DataType dtype) {
        ExprNode input;
        input.op = ExprOp::INPUT;
        input.input_slot = slot;
        input.input_tensor_dtype = dtype;
        input.output_dtype = dtype;
        input.compute_dtype = dtype;
        input.backward_output_dtype = dtype;
        input.backward_compute_dtype = dtype;
        return input;
    };
    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.nodes.push_back(local_input(0, grad_dtype));
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    stage_expr.nodes.push_back(local_input(1, indices_dtype));

    ExprNode backward = node;
    backward.lhs = 0;
    backward.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(backward));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::TakeAlongAxisBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = {grad_value_id, indices_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildInputTransposedMaterializationStage(const PhysicalExpression& expr,
                                                                uint32_t parent_idx,
                                                                uint32_t output_value_id,
                                                                const std::string& output_name,
                                                                const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (parent_idx >= expr.nodes.size()) {
        throw std::runtime_error("buildInputTransposedMaterializationStage parent index out of range.");
    }

    const ExprNode& parent = expr.nodes[parent_idx];

    uint32_t input_value_id = UINT32_MAX;
    std::optional<DataType> actual_input_dtype = std::nullopt;
    std::optional<DataType> output_dtype = std::nullopt;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> backward_output_dtype = std::nullopt;
    std::optional<DataType> backward_compute_dtype = std::nullopt;

    auto out_it = node_output_value_id.find(parent_idx);
    if (out_it != node_output_value_id.end()) {
        input_value_id = out_it->second;
        actual_input_dtype = parent.output_dtype;
        output_dtype = parent.output_dtype;
        compute_dtype = parent.compute_dtype;
        backward_output_dtype = parent.backward_output_dtype;
        backward_compute_dtype = parent.backward_compute_dtype;
    } else if (parent.op == ExprOp::INPUT) {
        input_value_id = parent.input_slot;
        actual_input_dtype = parent.input_tensor_dtype;
        output_dtype = parent.output_dtype;
        compute_dtype = parent.compute_dtype;
        backward_output_dtype = parent.backward_output_dtype;
        backward_compute_dtype = parent.backward_compute_dtype;
    } else {
        throw std::runtime_error("Missing materialized value id for transposed input materialization parent.");
    }

    if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
        throw std::runtime_error("Transposed input materialization parent is missing resolved dtype metadata.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0, NamedInput::Kind::Tensor});

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;
    input_node.input_tensor_dtype = actual_input_dtype.value();
    input_node.output_dtype = output_dtype;
    input_node.compute_dtype = compute_dtype;
    input_node.backward_output_dtype = backward_output_dtype;
    input_node.backward_compute_dtype = backward_compute_dtype;
    stage_expr.nodes.push_back(std::move(input_node));
    stage_expr.output_node = 0;

    std::vector<uint32_t> input_value_ids{input_value_id};
    std::vector<CompiledStageOutput> stage_outputs{CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 0,
        .value_id = output_value_id,
        .materialized_layout = MaterializedTensorLayout::Transposed,
    }};

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildMatmulStage(const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        uint32_t output_value_id,
                                        const std::string& output_name,
                                        const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                        const std::vector<PendingMatmulBgradOutput>& bgrad_outputs) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isMatmulOp(node.op)) {
        throw std::runtime_error("buildMatmulStage called on non-matmul node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (node.op == ExprOp::GEMM && node.aux == UINT32_MAX)) {
        throw std::runtime_error("Matmul/gemm node missing required input(s).");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve((node.op == ExprOp::MATMUL ? 4u : 5u) + (node.matmul_epilogue_aux != UINT32_MAX ? 1u : 0u));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul/gemm input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        std::string input_name;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
            input_name = inputNameForSlot(local_slot) + ":value" + std::to_string(out_it->second) + ":" +
                         opName(parent.op) + ":node" + std::to_string(parent_idx);
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
            if (parent.input_slot >= expr.inputs.size()) {
                throw std::runtime_error("Matmul/gemm root input slot is out of range.");
            }
            input_name = inputNameForSlot(local_slot) + ":root:" + expr.inputs[parent.input_slot].name;
        } else {
            throw std::runtime_error("Missing value id for matmul/gemm input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Matmul/gemm parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Matmul/gemm parent node missing resolved actual input dtype.");
        }

        stage_expr.inputs.push_back(NamedInput{input_name.empty() ? inputNameForSlot(local_slot) : input_name,
                                                local_slot,
                                                NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    auto bind_parent_to_local_scalar = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx == UINT32_MAX) {
            return;
        }
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul/gemm scalar node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        if (parent.op == ExprOp::SCALAR_FP) {
            ExprNode scalar_node = parent;
            scalar_node.input_slot = UINT32_MAX;
            stage_expr.nodes.push_back(std::move(scalar_node));
            return;
        }
        if (parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            if (parent.input_slot >= expr.inputs.size()) {
                throw std::runtime_error("Matmul/gemm dynamic scale parent input slot is out of range.");
            }
            input_value_ids.push_back(parent.input_slot);

            const NamedInput::Kind input_kind =
                (parent.op == ExprOp::RUNTIME_SCALAR) ? NamedInput::Kind::RuntimeScalarFp32 : NamedInput::Kind::TensorRuntimeScalar;

            stage_expr.inputs.push_back(NamedInput{expr.inputs[parent.input_slot].name, local_slot, input_kind});

            ExprNode input_node;
            input_node.op = parent.op;
            input_node.input_slot = local_slot;
            input_node.input_tensor_dtype = DataType::FP32;
            input_node.output_dtype = parent.output_dtype.has_value() ? parent.output_dtype.value() : DataType::FP32;
            input_node.compute_dtype = parent.compute_dtype;
            input_node.backward_output_dtype = parent.backward_output_dtype;
            input_node.backward_compute_dtype = parent.backward_compute_dtype;
            stage_expr.nodes.push_back(std::move(input_node));
            return;
        }

        // Arbitrary scalar subexpressions are materialized ahead of the GEMM stage as 1-element tensor values,
        // and direct tensor inputs may also be used as GEMM scales when they resolve to a single element.
        bind_parent_to_local_tensor_input(parent_idx, local_slot);
    };

    bool absorbed_lhs_transpose = false;
    bool absorbed_rhs_transpose = false;
    uint32_t effective_lhs_parent = node.lhs;
    uint32_t effective_rhs_parent = node.rhs;
    if (node.matmul_backward_epilogue == MatmulBackwardEpilogue::Default) {
        effective_lhs_parent = peelExplicitTransposeChain(expr, node.lhs, absorbed_lhs_transpose);
        effective_rhs_parent = peelExplicitTransposeChain(expr, node.rhs, absorbed_rhs_transpose);
    }

    const std::optional<DirectRaggedRuntimeExtent> lhs_ragged_extent =
        directRaggedRuntimeExtent(expr, effective_lhs_parent);
    const std::optional<DirectRaggedRuntimeExtent> rhs_ragged_extent =
        directRaggedRuntimeExtent(expr, effective_rhs_parent);
    if (lhs_ragged_extent.has_value() && rhs_ragged_extent.has_value() &&
        (lhs_ragged_extent->offsets_input_slot != rhs_ragged_extent->offsets_input_slot ||
         lhs_ragged_extent->batch_size != rhs_ragged_extent->batch_size ||
         lhs_ragged_extent->max_active_values != rhs_ragged_extent->max_active_values)) {
        throw std::runtime_error("Packed MATMUL operands carry incompatible row partitions.");
    }

    bind_parent_to_local_tensor_input(
        lhs_ragged_extent.has_value() ? lhs_ragged_extent->values_node : effective_lhs_parent,
        static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t lhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    bind_parent_to_local_tensor_input(
        rhs_ragged_extent.has_value() ? rhs_ragged_extent->values_node : effective_rhs_parent,
        static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t rhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    uint32_t aux_local = UINT32_MAX;
    if (node.op == ExprOp::GEMM) {
        bind_parent_to_local_tensor_input(node.aux, static_cast<uint32_t>(stage_expr.inputs.size()));
        aux_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    uint32_t alpha_local = UINT32_MAX;
    if (node.alpha_node != UINT32_MAX) {
        bind_parent_to_local_scalar(node.alpha_node, static_cast<uint32_t>(stage_expr.inputs.size()));
        alpha_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }
    uint32_t beta_local = UINT32_MAX;
    if (node.beta_node != UINT32_MAX) {
        bind_parent_to_local_scalar(node.beta_node, static_cast<uint32_t>(stage_expr.inputs.size()));
        beta_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    uint32_t epilogue_aux_local = UINT32_MAX;
    if (node.matmul_epilogue_aux != UINT32_MAX) {
        bind_parent_to_local_tensor_input(node.matmul_epilogue_aux, static_cast<uint32_t>(stage_expr.inputs.size()));
        epilogue_aux_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent =
        lhs_ragged_extent.has_value() ? lhs_ragged_extent : rhs_ragged_extent;
    uint32_t ragged_offsets_local_slot = UINT32_MAX;
    if (ragged_extent.has_value()) {
        ragged_offsets_local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        bind_parent_to_local_tensor_input(ragged_extent->offsets_node, ragged_offsets_local_slot);
    }

    ExprNode route = node;
    route.lhs = lhs_local;
    route.rhs = rhs_local;
    route.aux = aux_local;
    route.alpha_node = alpha_local;
    route.beta_node = beta_local;
    route.matmul_epilogue_aux = epilogue_aux_local;
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = ragged_offsets_local_slot;
        route.ragged_runtime_batch_size = ragged_extent->batch_size;
        route.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        route.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    route.transpose_lhs = node.transpose_lhs ^ absorbed_lhs_transpose;
    route.transpose_rhs = node.transpose_rhs ^ absorbed_rhs_transpose;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    for (const PendingMatmulBgradOutput& bgrad : bgrad_outputs) {
        if (bgrad.reduce_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul bias-gradient output node index is out of range.");
        }
        ExprNode local_bgrad = expr.nodes.at(bgrad.reduce_node_idx);
        if (local_bgrad.op != ExprOp::REDUCE_SUM || local_bgrad.lhs != node_idx || local_bgrad.reduction_axes.size() != 1 ||
            local_bgrad.reduction_axes[0] != 0 || local_bgrad.squeeze_axes.size() != 1 || local_bgrad.squeeze_axes[0] != 0) {
            throw std::runtime_error("Matmul bias-gradient output must be reduce_sum(matmul_output, axis=0).");
        }
        local_bgrad.lhs = stage_expr.output_node;
        stage_expr.nodes.push_back(std::move(local_bgrad));
        stage_outputs.push_back(CompiledStageOutput{
            .name = bgrad.name,
            .local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1),
            .value_id = bgrad.value_id,
        });
    }

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Matmul,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static void forceAttentionSeqLenLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention sequence-length local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error(std::string("Attention sequence-length local node must be an INPUT for ") + label + ".");
    }

    // Runtime sequence lengths are metadata tensors consumed by cuDNN SDPA, not floating-point expression values.
    // Keep both storage and logical metadata pinned to INT32 so dtype resolution for cloned/specialized backward
    // graphs cannot accidentally inherit the surrounding attention compute dtype.
    input_node.input_tensor_dtype = DataType::INT32;
    input_node.output_dtype = DataType::INT32;
    input_node.compute_dtype = DataType::INT32;
    input_node.backward_output_dtype = DataType::INT32;
    input_node.backward_compute_dtype = DataType::INT32;
}

static void forceAttentionCanonicalRowPartitionLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention row-partition local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT || !input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error(std::string("Attention row-partition local node must be a typed INPUT for ") + label + ".");
    }
    const DataType dtype = input_node.input_tensor_dtype.value();
    if (!isCanonicalRowPartitionOffsetDataType(dtype)) {
        throw std::runtime_error(std::string("Attention ") + label + " must use canonical UINT32 or UINT64 row-partition offsets.");
    }
    input_node.output_dtype = dtype;
    input_node.compute_dtype = dtype;
    input_node.backward_output_dtype = dtype;
    input_node.backward_compute_dtype = dtype;
}

static void forceAttentionFp8ScalarLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention FP8 scalar local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error(std::string("Attention FP8 scalar local node must be an INPUT for ") + label + ".");
    }
    input_node.input_tensor_dtype = DataType::FP32;
    input_node.output_dtype = DataType::FP32;
    input_node.compute_dtype = DataType::FP32;
    input_node.backward_output_dtype = DataType::FP32;
    input_node.backward_compute_dtype = DataType::FP32;
}

static void forceAttentionDropoutLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention dropout local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT && input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
        throw std::runtime_error(std::string("Attention dropout local node must be an INPUT or TENSOR_RUNTIME_SCALAR for ") + label + ".");
    }

    // cuDNN SDPA Philox dropout seed/offset are scalar INT64 metadata tensors, not floating expression values.
    // Pin local stage metadata so cloned/specialized backward graphs cannot inherit floating attention dtypes.
    if (input_node.op == ExprOp::INPUT) {
        input_node.input_tensor_dtype = DataType::INT64;
    }
    input_node.output_dtype = DataType::INT64;
    input_node.compute_dtype = DataType::INT64;
    input_node.backward_output_dtype = DataType::INT64;
    input_node.backward_compute_dtype = DataType::INT64;
}

PhysicalExecutionStage buildAttentionStage(const PhysicalExpression& expr,
                                           uint32_t node_idx,
                                           uint32_t output_value_id,
                                           const std::string& output_name,
                                           const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isAttentionForwardOp(node.op)) {
        throw std::runtime_error("buildAttentionStage called on non-attention node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX) {
        throw std::runtime_error("Attention node missing q/k/v input(s).");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(3 + (node.attention_use_bias ? 1 : 0) + (node.attention_use_padding_mask ? 2 : 0) +
                            (node.attention_use_ragged_offsets ? 2 : 0) + (node.attention_use_paged_kv_cache ? 2 : 0) +
                            (node.attention_dropout_probability > 0.0f ? 2 : 0) + (node.attention_use_fp8_forward_scaling ? 8 : 0));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) -> uint32_t {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Attention input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        if (parent.op == ExprOp::INPUT || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.op == ExprOp::INPUT ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            auto out_it = node_output_value_id.find(parent_idx);
            if (out_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for attention input.");
            }
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Attention parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Attention parent node missing resolved actual input dtype.");
        }

        const bool is_tensor_runtime_scalar = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR;
        stage_expr.inputs.push_back(
            NamedInput{inputNameForSlot(local_slot),
                       local_slot,
                       is_tensor_runtime_scalar ? NamedInput::Kind::TensorRuntimeScalar : NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = is_tensor_runtime_scalar ? ExprOp::TENSOR_RUNTIME_SCALAR : ExprOp::INPUT;
        input_node.input_slot = local_slot;
        if (!is_tensor_runtime_scalar) {
            input_node.input_tensor_dtype = actual_input_dtype.value();
        }
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const uint32_t q_local = bind_parent_to_local_tensor_input(node.lhs, 0);
    const uint32_t k_local = bind_parent_to_local_tensor_input(node.rhs, 1);
    const uint32_t v_local = bind_parent_to_local_tensor_input(node.aux, 2);
    uint32_t next_local_slot = 3;
    uint32_t bias_local = UINT32_MAX;
    if (node.attention_use_bias) {
        if (node.alpha_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using bias but missing bias input.");
        }
        bias_local = bind_parent_to_local_tensor_input(node.alpha_node, next_local_slot++);
    }
    uint32_t q_seq_len_local = UINT32_MAX;
    uint32_t kv_seq_len_local = UINT32_MAX;
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using padding mask but missing q/kv sequence length inputs.");
        }
        q_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_q_node, next_local_slot++);
        kv_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_kv_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, q_seq_len_local, "q_seq_len");
        forceAttentionSeqLenLocalInputDType(stage_expr, kv_seq_len_local, "kv_seq_len");
    }
    uint32_t q_ragged_offset_local = UINT32_MAX;
    uint32_t kv_ragged_offset_local = UINT32_MAX;
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using ragged offsets but missing q/kv ragged offset inputs.");
        }
        q_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_q_node, next_local_slot++);
        kv_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_kv_node, next_local_slot++);
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, q_ragged_offset_local, "q_ragged_offsets");
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, kv_ragged_offset_local, "kv_ragged_offsets");
    }
    uint32_t page_table_k_local = UINT32_MAX;
    uint32_t page_table_v_local = UINT32_MAX;
    if (node.attention_use_paged_kv_cache) {
        if (node.attention_page_table_k_node == UINT32_MAX || node.attention_page_table_v_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using paged KV cache but missing page-table inputs.");
        }
        page_table_k_local = bind_parent_to_local_tensor_input(node.attention_page_table_k_node, next_local_slot++);
        page_table_v_local = bind_parent_to_local_tensor_input(node.attention_page_table_v_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, page_table_k_local, "page_table_k");
        forceAttentionSeqLenLocalInputDType(stage_expr, page_table_v_local, "page_table_v");
    }

    uint32_t dropout_seed_local = UINT32_MAX;
    uint32_t dropout_offset_local = UINT32_MAX;
    if (node.attention_dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using dropout but missing seed/offset inputs.");
        }
        dropout_seed_local = bind_parent_to_local_tensor_input(node.attention_dropout_seed_node, next_local_slot++);
        dropout_offset_local = bind_parent_to_local_tensor_input(node.attention_dropout_offset_node, next_local_slot++);
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_seed_local, "dropout_seed");
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_offset_local, "dropout_offset");
    }

    uint32_t descale_q_local = UINT32_MAX;
    uint32_t descale_k_local = UINT32_MAX;
    uint32_t descale_v_local = UINT32_MAX;
    uint32_t descale_s_local = UINT32_MAX;
    uint32_t scale_s_local = UINT32_MAX;
    uint32_t scale_o_local = UINT32_MAX;
    uint32_t amax_s_local = UINT32_MAX;
    uint32_t amax_o_local = UINT32_MAX;
    if (node.attention_use_fp8_forward_scaling) {
        descale_q_local = bind_parent_to_local_tensor_input(node.attention_descale_q_node, next_local_slot++);
        descale_k_local = bind_parent_to_local_tensor_input(node.attention_descale_k_node, next_local_slot++);
        descale_v_local = bind_parent_to_local_tensor_input(node.attention_descale_v_node, next_local_slot++);
        descale_s_local = bind_parent_to_local_tensor_input(node.attention_descale_s_node, next_local_slot++);
        scale_s_local = bind_parent_to_local_tensor_input(node.attention_scale_s_node, next_local_slot++);
        scale_o_local = bind_parent_to_local_tensor_input(node.attention_scale_o_node, next_local_slot++);
        amax_s_local = bind_parent_to_local_tensor_input(node.attention_amax_s_node, next_local_slot++);
        amax_o_local = bind_parent_to_local_tensor_input(node.attention_amax_o_node, next_local_slot++);
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_q_local, "descale_q");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_k_local, "descale_k");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_v_local, "descale_v");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_s_local, "descale_s");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, scale_s_local, "scale_s");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, scale_o_local, "scale_o");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, amax_s_local, "amax_s");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, amax_o_local, "amax_o");
    }

    ExprNode route = node;
    route.lhs = q_local;
    route.rhs = k_local;
    route.aux = v_local;
    route.alpha_node = bias_local;
    route.beta_node = UINT32_MAX;
    route.attention_seq_len_q_node = q_seq_len_local;
    route.attention_seq_len_kv_node = kv_seq_len_local;
    route.attention_ragged_offset_q_node = q_ragged_offset_local;
    route.attention_ragged_offset_kv_node = kv_ragged_offset_local;
    route.attention_page_table_k_node = page_table_k_local;
    route.attention_page_table_v_node = page_table_v_local;
    route.attention_dropout_seed_node = dropout_seed_local;
    route.attention_dropout_offset_node = dropout_offset_local;
    route.attention_descale_q_node = descale_q_local;
    route.attention_descale_k_node = descale_k_local;
    route.attention_descale_v_node = descale_v_local;
    route.attention_descale_s_node = descale_s_local;
    route.attention_scale_s_node = scale_s_local;
    route.attention_scale_o_node = scale_o_local;
    route.attention_amax_s_node = amax_s_local;
    route.attention_amax_o_node = amax_o_local;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Attention,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildRmsNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isRmsNormBackwardOp(node.op)) {
        throw std::runtime_error("buildRmsNormBackwardStage called on non-RMSNorm-backward node.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.rms_norm_packed_row_capacity == 0 ? 3u : 4u);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };
    auto bind_parent = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) -> uint32_t {
        if (parent_idx == UINT32_MAX || parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("RMSNorm backward node has invalid parent.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_dtype;
        if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_dtype = parent.input_tensor_dtype;
        } else {
            auto value_it = node_output_value_id.find(parent_idx);
            if (value_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for RMSNorm backward input.");
            }
            input_value_ids.push_back(value_it->second);
            actual_dtype = parent.output_dtype;
        }
        if (!actual_dtype.has_value()) {
            throw std::runtime_error("RMSNorm backward parent is missing resolved dtype.");
        }
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_dtype;
        input_node.output_dtype = actual_dtype;
        if (structural_input) {
            input_node.compute_dtype = actual_dtype;
            input_node.backward_output_dtype = actual_dtype;
            input_node.backward_compute_dtype = actual_dtype;
        } else {
            input_node.compute_dtype = parent.compute_dtype;
            input_node.backward_output_dtype = parent.backward_output_dtype;
            input_node.backward_compute_dtype = parent.backward_compute_dtype;
        }
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    if ((node.rms_norm_packed_row_capacity != 0) != ragged_extent.has_value()) {
        throw std::runtime_error("RMSNorm backward packed-row metadata and direct ragged extent disagree.");
    }

    const uint32_t x_local = bind_parent(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    const uint32_t scale_local = bind_parent(node.rhs, 1);
    const uint32_t dy_local = bind_parent(node.aux, 2);
    if (ragged_extent.has_value()) {
        bind_parent(ragged_extent->offsets_node, 3, true);
    }

    ExprNode route = node;
    route.lhs = x_local;
    route.rhs = scale_local;
    route.aux = dy_local;
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = 3;
        route.ragged_runtime_batch_size = ragged_extent->batch_size;
        route.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        route.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    } else {
        route.ragged_runtime_offsets_input_slot = UINT32_MAX;
        route.ragged_runtime_batch_size = 0;
        route.ragged_runtime_max_active_values = 0;
        route.ragged_runtime_elements_per_value = 0;
    }
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    const uint32_t route_local_idx = stage_expr.output_node;
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RmsNormBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name,
                                        .local_node_idx = route_local_idx,
                                        .value_id = output_value_id}},
    };
}

// LN-C2B1: isolate an expression backward route at a physical boundary. The
// three gradient results share x, gamma, dY and the original HOST_EXTENT
// carrier; their distinct runtime value ids remain independent after merging.
PhysicalExecutionStage buildLayerNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isLayerNormBackwardOp(node.op)) {
        throw std::runtime_error("buildLayerNormBackwardStage received a non-LayerNorm-backward node.");
    }
    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
    if (extent.has_value() != (node.layer_norm_packed_row_capacity != 0)) {
        throw std::runtime_error("LayerNorm backward packed capacity and direct extent disagree.");
    }
    auto bind_parent = [&](uint32_t parent_idx, uint32_t slot, bool structural = false) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("LayerNorm backward parent index out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> dtype;
        if (const auto it = node_output_value_id.find(parent_idx); it != node_output_value_id.end()) {
            value_id = it->second;
            dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            dtype = parent.input_tensor_dtype;
        }
        if (value_id == UINT32_MAX || !dtype.has_value()) {
            throw std::runtime_error("LayerNorm backward input has no materialized value or resolved dtype.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = slot;
        input_node.input_tensor_dtype = dtype;
        input_node.output_dtype = dtype;
        input_node.compute_dtype = structural ? dtype : parent.compute_dtype.value_or(dtype.value());
        input_node.backward_output_dtype = dtype;
        input_node.backward_compute_dtype = input_node.compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };
    bind_parent(extent.has_value() ? extent->values_node : node.lhs, 0);
    bind_parent(node.rhs, 1);
    bind_parent(node.aux, 2);
    if (extent.has_value()) bind_parent(extent->offsets_node, 3, true);
    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = 2;
    route.ragged_runtime_offsets_input_slot = extent.has_value() ? 3u : UINT32_MAX;
    route.ragged_runtime_batch_size = extent.has_value() ? extent->batch_size : 0u;
    route.ragged_runtime_max_active_values = extent.has_value() ? extent->max_active_values : 0u;
    route.ragged_runtime_elements_per_value = extent.has_value() ? extent->elements_per_value : 0u;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::LayerNormBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name,
                                        .local_node_idx = static_cast<uint32_t>(3u + (extent.has_value() ? 1u : 0u)),
                                        .value_id = output_value_id}},
    };
}

PhysicalExecutionStage buildAttentionBackwardStage(const PhysicalExpression& expr,
                                                   uint32_t node_idx,
                                                   uint32_t output_value_id,
                                                   const std::string& output_name,
                                                   const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isAttentionBackwardOp(node.op)) {
        throw std::runtime_error("buildAttentionBackwardStage called on non-attention-backward node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX || node.alpha_node == UINT32_MAX) {
        throw std::runtime_error("Attention-backward node missing q/k/v/dO input(s).");
    }
    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS && !node.attention_use_bias) {
        throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention node.");
    }
    if (node.attention_use_ragged_offsets && node.attention_use_bias && !experimentalCudnnRaggedBiasBackwardProbeEnabled()) {
        throw std::runtime_error(
            "cuDNN primary SDPA backward does not support ragged offsets with additive bias; ragged additive bias is forward-only "
            "until a supported dBias/backward path is implemented. Set THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD=1 "
            "to bypass this guard for cuDNN support-surface probing only.");
    }
    if (node.attention_use_paged_kv_cache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
        throw std::runtime_error(
            "Attention-backward with paged KV cache is not enabled; the paged KV path is inference-only until training semantics are "
            "defined.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(4 + (node.attention_use_bias ? 1 : 0) + (node.attention_use_padding_mask ? 2 : 0) +
                            (node.attention_use_ragged_offsets ? 2 : 0) + (node.attention_use_paged_kv_cache ? 2 : 0) +
                            (node.attention_dropout_probability > 0.0f ? 2 : 0));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) -> uint32_t {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Attention-backward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        if (parent.op == ExprOp::INPUT || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.op == ExprOp::INPUT ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            auto out_it = node_output_value_id.find(parent_idx);
            if (out_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for attention-backward input.");
            }
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Attention-backward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Attention-backward parent node missing resolved actual input dtype.");
        }

        const bool is_tensor_runtime_scalar = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR;
        stage_expr.inputs.push_back(
            NamedInput{inputNameForSlot(local_slot),
                       local_slot,
                       is_tensor_runtime_scalar ? NamedInput::Kind::TensorRuntimeScalar : NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = is_tensor_runtime_scalar ? ExprOp::TENSOR_RUNTIME_SCALAR : ExprOp::INPUT;
        input_node.input_slot = local_slot;
        if (!is_tensor_runtime_scalar) {
            input_node.input_tensor_dtype = actual_input_dtype.value();
        }
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const uint32_t q_local = bind_parent_to_local_tensor_input(node.lhs, 0);
    const uint32_t k_local = bind_parent_to_local_tensor_input(node.rhs, 1);
    const uint32_t v_local = bind_parent_to_local_tensor_input(node.aux, 2);
    const uint32_t dO_local = bind_parent_to_local_tensor_input(node.alpha_node, 3);
    uint32_t next_local_slot = 4;
    uint32_t bias_local = UINT32_MAX;
    if (node.attention_use_bias) {
        if (node.beta_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using bias but missing bias input.");
        }
        bias_local = bind_parent_to_local_tensor_input(node.beta_node, next_local_slot++);
    }
    uint32_t q_seq_len_local = UINT32_MAX;
    uint32_t kv_seq_len_local = UINT32_MAX;
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using padding mask but missing q/kv sequence length inputs.");
        }
        q_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_q_node, next_local_slot++);
        kv_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_kv_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, q_seq_len_local, "q_seq_len");
        forceAttentionSeqLenLocalInputDType(stage_expr, kv_seq_len_local, "kv_seq_len");
    }
    uint32_t q_ragged_offset_local = UINT32_MAX;
    uint32_t kv_ragged_offset_local = UINT32_MAX;
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using ragged offsets but missing q/kv ragged offset inputs.");
        }
        q_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_q_node, next_local_slot++);
        kv_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_kv_node, next_local_slot++);
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, q_ragged_offset_local, "q_ragged_offsets");
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, kv_ragged_offset_local, "kv_ragged_offsets");
    }

    uint32_t dropout_seed_local = UINT32_MAX;
    uint32_t dropout_offset_local = UINT32_MAX;
    if (node.attention_dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using dropout but missing seed/offset inputs.");
        }
        dropout_seed_local = bind_parent_to_local_tensor_input(node.attention_dropout_seed_node, next_local_slot++);
        dropout_offset_local = bind_parent_to_local_tensor_input(node.attention_dropout_offset_node, next_local_slot++);
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_seed_local, "dropout_seed");
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_offset_local, "dropout_offset");
    }

    ExprNode route = node;
    route.lhs = q_local;
    route.rhs = k_local;
    route.aux = v_local;
    route.alpha_node = dO_local;
    route.beta_node = bias_local;
    if (route.op == ExprOp::ATTENTION_BACKWARD_BIAS) {
        // cuDNN writes dBias in the same native dtype as the Q path for Thor's attention stages.
        // Keep the stage output dtype pinned to the local Q dtype even when the original additive-bias
        // tensor is FP32, so merged backward stages do not hand an FP32 output tensor to cuDNN.
        route.output_dtype = stage_expr.nodes.at(q_local).output_dtype;
    }
    route.attention_seq_len_q_node = q_seq_len_local;
    route.attention_seq_len_kv_node = kv_seq_len_local;
    route.attention_ragged_offset_q_node = q_ragged_offset_local;
    route.attention_ragged_offset_kv_node = kv_ragged_offset_local;
    route.attention_dropout_seed_node = dropout_seed_local;
    route.attention_dropout_offset_node = dropout_offset_local;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::AttentionBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildConvolutionStage(const PhysicalExpression& expr,
                                             uint32_t node_idx,
                                             uint32_t output_value_id,
                                             const std::string& output_name,
                                             const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isConvolutionOp(node.op)) {
        throw std::runtime_error("buildConvolutionStage called on non-convolution node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("Convolution node missing required inputs.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2u);

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Convolution input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for convolution input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Convolution parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Convolution parent node missing resolved actual input dtype.");
        }

        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_tensor_input(node.lhs, static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t lhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    bind_parent_to_local_tensor_input(node.rhs, static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t rhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    ExprNode route = node;
    route.lhs = lhs_local;
    route.rhs = rhs_local;
    route.aux = UINT32_MAX;
    route.alpha_node = UINT32_MAX;
    route.beta_node = UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(
        CompiledStageOutput{.name = output_name, .local_node_idx = stage_expr.output_node, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::Convolution,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

PhysicalExecutionStage buildConvolutionBackwardStage(const PhysicalExpression& expr,
                                                     uint32_t node_idx,
                                                     uint32_t output_value_id,
                                                     const std::string& output_name,
                                                     const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isConvolutionBackwardOp(node.op)) {
        throw std::runtime_error("buildConvolutionBackwardStage called on unsupported node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("ConvolutionBackward node missing lhs or rhs input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ConvolutionBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ConvolutionBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ConvolutionBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ConvolutionBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 2,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ConvolutionBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildReduceMinMaxBackwardStage(const PhysicalExpression& expr,
                                                      uint32_t node_idx,
                                                      uint32_t output_value_id,
                                                      const std::string& output_name,
                                                      const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isReduceMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("buildReduceMinMaxBackwardStage called on unsupported node.");
    }
    const bool segmented =
        node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ReduceMinMaxBackward node missing input, grad, or offsets input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    if (segmented) {
        stage_expr.inputs.push_back(NamedInput{"__arg2", 2});
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(segmented ? 3 : 2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ReduceMinMaxBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ReduceMinMaxBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ReduceMinMaxBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ReduceMinMaxBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);
    if (segmented) {
        bind_parent_to_local_input(node.aux, 2);
    }

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = segmented ? 2 : UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t output_node = segmented ? 3 : 2;
    stage_expr.output_node = output_node;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ReduceMinMaxBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

PhysicalExecutionStage buildScanMinMaxBackwardStage(const PhysicalExpression& expr,
                                                    uint32_t node_idx,
                                                    uint32_t output_value_id,
                                                    const std::string& output_name,
                                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isScanMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("buildScanMinMaxBackwardStage called on unsupported node.");
    }
    const bool segmented = node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ScanMinMaxBackward node missing input, grad, or offsets input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    if (segmented) {
        stage_expr.inputs.push_back(NamedInput{"__arg2", 2});
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(segmented ? 3 : 2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ScanMinMaxBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ScanMinMaxBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ScanMinMaxBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ScanMinMaxBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);
    if (segmented) {
        bind_parent_to_local_input(node.aux, 2);
    }

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = segmented ? 2 : UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = segmented ? 3 : 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ScanMinMaxBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

}  // namespace ThorImplementation

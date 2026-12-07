#pragma once

#include <optional>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/LogicalExpressionFwd.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnRmsNorm.h"
#include "Utilities/Expression/CudaKernelSecurity.h"

namespace ThorImplementation {
struct PhysicalExecutionStage;
class CudaKernelExpression;
class Expression;
class ExpressionInternalAccess;
class Outputs;
class RaggedExpression;

enum class ExprOp : uint16_t {
    INPUT = 3,
    RUNTIME_SCALAR,
    TENSOR_RUNTIME_SCALAR,
    SCALAR_FP,
    ADD,
    SUB,
    MUL,
    DIV,
    POW,
    EQUAL,
    NOT_EQUAL,
    LESS,
    LESS_EQUAL,
    GREATER,
    GREATER_EQUAL,
    LOGICAL_AND,
    LOGICAL_OR,
    LOGICAL_NOT,
    CAST,
    WHERE,
    NEG,
    ABS,
    CEIL,
    FLOOR,
    ROUND,
    TRUNC,
    SIN,
    COS,
    TAN,
    ASIN,
    ACOS,
    ATAN,
    SINH,
    COSH,
    ASINH,
    ACOSH,
    ATANH,
    ERF,
    ERFC,
    ERFCX,
    ERFINV,
    ERFCINV,
    TGAMMA,
    LGAMMA,
    DIGAMMA,
    EXP,
    EXPM1,
    EXP2,
    EXP10,
    LN,
    LOG1P,
    LOG2,
    LOG10,
    SQRT,
    TANH,
    NORMCDF,
    ROPE,
    SOFTMAX,
    FILL,
    RESHAPE,
    STRIDED_VIEW,
    STRIDED_VIEW_BACKWARD,
    UNSQUEEZE,
    SQUEEZE,
    TRANSPOSE,
    TAKE_ALONG_AXIS,
    MIN,
    MAX,
    MIN_GRAD_LEFT,
    MIN_GRAD_RIGHT,
    MAX_GRAD_LEFT,
    MAX_GRAD_RIGHT,
    MATMUL,
    GEMM,
    CONV2D,
    CONV2D_BACKWARD_DATA,
    CONV2D_BACKWARD_FILTER,
    CONV3D,
    CONV3D_BACKWARD_DATA,
    CONV3D_BACKWARD_FILTER,
    REDUCE_SUM,
    REDUCE_PROD,
    REDUCE_MIN,
    REDUCE_MAX,
    REDUCE_ARGMIN,
    REDUCE_ARGMAX,
    REDUCE_MIN_BACKWARD,
    REDUCE_MAX_BACKWARD,
    SCAN_MIN_BACKWARD,
    SCAN_MAX_BACKWARD,
    SEGMENTED_SCAN_MIN_BACKWARD,
    SEGMENTED_SCAN_MAX_BACKWARD,
    REDUCE_AVG,
    REDUCE_NORM1,
    REDUCE_NORM2,
    SCAN,
    RMSNORM,
    LAYERNORM,
    RMSNORM_BACKWARD_X,
    RMSNORM_BACKWARD_SCALE,
    ATTENTION,
    ATTENTION_BACKWARD_Q,
    ATTENTION_BACKWARD_K,
    ATTENTION_BACKWARD_V,
    ATTENTION_BACKWARD_BIAS,
    EMBEDDING_LOOKUP,
    CUDA_KERNEL_OUTPUT,
    SEGMENTED_SCAN,
    SEGMENTED_REDUCE_SUM,
    SEGMENTED_REDUCE_MIN,
    SEGMENTED_REDUCE_MAX,
    RAGGED_VALUEWISE_EXTENT,
    SEGMENTED_REDUCE_MEAN,
    SEGMENTED_BROADCAST,
    SEGMENTED_REDUCE_MIN_BACKWARD,
    SEGMENTED_REDUCE_MAX_BACKWARD,
    BROADCAST_TO,
    REDUCE_SUM_SQUARES,
    // Internal R11A.2 exact-prefix backward boundary. Keep new internal ops at
    // the end so existing ExprOp numeric values remain archive-compatible.
    RAGGED_SOFTMAX_BACKWARD,
    // LayerNorm VJP routes; appended to keep numeric values of serialized ops stable.
    LAYERNORM_BACKWARD_X,
    LAYERNORM_BACKWARD_SCALE,
    LAYERNORM_BACKWARD_BIAS,
    // Elementwise (value, seed): the FP32 value rounded as an accumulating store into the target dtype is, given back
    // as the FP32 value of the result (exact in the target): stochastically (up or down in magnitude with the
    // probability of the bits dropped, the random bits a hash of the value's bits and the seed's) where Thor's
    // stochastic-rounding setting says so for the target, to nearest otherwise. See StochasticRound.h. Appended
    // (serialized op values stay stable).
    STOCHASTIC_ROUND_BF16,
    STOCHASTIC_ROUND_FP16,
    STOCHASTIC_ROUND_FP8_E4M3,
    STOCHASTIC_ROUND_FP8_E5M2,
    // Thor's direct convolution for few input channels per group (DirectConv1d.h): one launch, the bias and the epilogue
    // fused. lhs: dense x [N, C_in, W], or packed ragged values [A, C_in] through a direct RAGGED_VALUEWISE_EXTENT over
    // device offsets (stride 1; the output keeps the rows). rhs: the filter [C_out, C_in / groups, R]. aux: the bias
    // [C_out], or SCALAR_FP 0 for none. Geometry in ragged_conv_spatial_1d and ragged_conv1d_*, ragged capacities in
    // ragged_runtime_* (0 for dense), the epilogue in direct_conv1d_epilogue. Appended (serialized op values stay stable).
    DIRECT_CONV1D,
    // Its gradients, one route each, run together by one stage (the one-launch backward kernels): dX, dW and dBias.
    // lhs, rhs: the forward's x and filter; aux: dY (the forward output's dtype); alpha_node: the forward's bias (or its
    // SCALAR_FP). The forward's metadata and epilogue are copied; the pre-activation is recomputed from x.
    DIRECT_CONV1D_BACKWARD_X,
    DIRECT_CONV1D_BACKWARD_FILTER,
    DIRECT_CONV1D_BACKWARD_BIAS,
    // Elementwise (value, seed, sequence), drop probability p in scalar_fp: the value times 1 / (1 - p), or 0 where
    // the element is dropped (DropOutMask.h). The mask is a function of the element's flat row-major index in this
    // node's own dimensions, the seed and the sequence (each an INT64 scalar, normally a tensor runtime scalar), so an
    // evaluation anywhere (fused into any pointwise stage, forward or backward) drops the same elements. Its gradient
    // is the same op applied to the incoming gradient. Computed in FP32. Appended (serialized op values stay stable).
    DROPOUT,
};

// Debug/profiling provenance for physical work produced by Expression
// autodiff. This is deliberately orthogonal to ExprOp and is not part of the
// serialized/canonical mathematical expression contract. Forward is the
// default for user-authored expressions; BackwardGradient marks operations
// synthesized to compute a VJP.
enum class ExpressionExecutionProvenance : uint8_t {
    Forward = 0,
    BackwardGradient = 1,
};

enum class RotaryScalingKind : uint8_t {
    None = 0,
    Linear = 1,
    DynamicNTK = 2,
    Yarn = 3,
    LongRope = 4,
    Llama3 = 5,
};

enum class MatmulEpilogue : uint8_t {
    Default = 0,
    Relu = 1,
    Gelu = 2,
};

enum class MatmulBackwardEpilogue : uint8_t {
    Default = 0,
    DRelu = 1,
    DGelu = 2,
};

// Packed-row capacity annotation for expression matmuls. This keeps ragged
// tokenwise projections in the normal Expression compute path while allowing
// the physical matmul stage to select a pre-tuned capacity bucket.
enum class MatmulPackedRowBinding : uint8_t {
    None = 0,
    RowsA = 1,
    RowsB = 2,
    RowsAAndRowsB = 3,
};

// Physical source used by a RAGGED_VALUEWISE_EXTENT marker. HOST_EXTENT keeps
// logical packed-row metadata attached to host-dispatched stages without
// authorizing a CUDA kernel to interpret carrier payload bytes. Device sources
// are explicit so a kernel compiled for full row offsets cannot be reused when
// placement supplies the managed [1] active-count representation.
enum class RaggedRuntimeExtentSource : uint8_t {
    DEVICE_OFFSETS = 0,
    DEVICE_ACTIVE_COUNT = 1,
    HOST_EXTENT = 2,
};

enum class ScanOp : uint8_t {
    Sum = 0,
    Min = 1,
    Max = 2,
    Product = 3,
    ArgMin = 4,
    ArgMax = 5,
};

enum class ScanMode : uint8_t {
    Exclusive = 0,
    Inclusive = 1,
};

struct RotaryPositionEmbeddingOptions {
    uint32_t sequence_axis = 2;
    uint32_t head_dim_axis = 3;
    uint64_t rotary_dim = 0;  // 0 means use the full head-dimension extent at stamp/codegen time.
    double base = 10000.0;
    int64_t position_offset = 0;
    bool interleaved = false;
    bool inverse = false;
    RotaryScalingKind scaling_kind = RotaryScalingKind::None;
    double scaling_factor = 1.0;
    uint64_t original_max_position_embeddings = 0;
    std::optional<double> attention_factor = std::nullopt;
    double yarn_beta_fast = 32.0;
    double yarn_beta_slow = 1.0;
    double llama3_low_freq_factor = 1.0;
    double llama3_high_freq_factor = 4.0;
    std::vector<double> long_rope_short_factors;
    std::vector<double> long_rope_long_factors;
    std::optional<DataType> output_dtype = std::nullopt;
    std::optional<DataType> compute_dtype = std::nullopt;
    // Allows planner/runtime to rotate a private projection output in-place instead of materializing a separate RoPE output.
    // Defaults to false because out-of-place RoPE has benchmarked faster; set true only when memory pressure matters.
    bool allow_in_place_materialization = false;
};

inline bool isValueReductionOp(ExprOp op) {
    return op == ExprOp::REDUCE_SUM || op == ExprOp::REDUCE_PROD || op == ExprOp::REDUCE_MIN || op == ExprOp::REDUCE_MAX ||
           op == ExprOp::REDUCE_AVG || op == ExprOp::REDUCE_NORM1 || op == ExprOp::REDUCE_NORM2 ||
           op == ExprOp::REDUCE_SUM_SQUARES;
}

inline bool isReductionOp(ExprOp op) {
    return isValueReductionOp(op) || op == ExprOp::REDUCE_ARGMIN || op == ExprOp::REDUCE_ARGMAX;
}

inline bool isSoftmaxOp(ExprOp op) { return op == ExprOp::SOFTMAX || op == ExprOp::RAGGED_SOFTMAX_BACKWARD; }

// Operations that terminate an ordinary fused elementwise Expression region and
// execute as their own physical compiler stage. Keep this definition shared with
// EquationCompiler so higher-level ownership decisions (for example CustomLayer
// optimizer fusion) use exactly the same boundary semantics as code generation.
inline bool isExpressionCompilerStageBoundaryOp(ExprOp op) {
    switch (op) {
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
        case ExprOp::SOFTMAX:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::SCAN:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::CUDA_KERNEL_OUTPUT:
            return true;
        default:
            return false;
    }
}

// Validate ordinary dense broadcasting and return the target dimensions.
// BROADCAST_TO never carries dtype conversion semantics; it only expands the
// logical index domain using standard trailing-axis broadcasting rules.
[[nodiscard]] std::vector<uint64_t> inferBroadcastToOutputDims(
    const std::vector<uint64_t>& input_dims,
    const std::vector<uint64_t>& target_dims);

struct ExprNode {
    ExprOp op;
#ifdef THOR_DEBUG
    ExpressionExecutionProvenance execution_provenance = ExpressionExecutionProvenance::Forward;
#endif
    uint32_t lhs = UINT32_MAX;
    uint32_t rhs = UINT32_MAX;  // unused for unary/scalar ops
    uint32_t aux = UINT32_MAX;  // third input for ternary ops like GEMM
    uint32_t input_slot = UINT32_MAX;
    double scalar_fp = 0.0;
    double alpha_fp = 1.0;
    double beta_fp = 0.0;
    uint32_t alpha_node = UINT32_MAX;
    uint32_t beta_node = UINT32_MAX;
    bool transpose_lhs = false;
    bool transpose_rhs = false;
    bool transpose_aux = false;
    MatmulEpilogue matmul_epilogue = MatmulEpilogue::Default;
    MatmulBackwardEpilogue matmul_backward_epilogue = MatmulBackwardEpilogue::Default;
    uint32_t matmul_epilogue_aux = UINT32_MAX;
    // BR4: the forward cuBLASLt GELU epilogue owns an auxiliary output containing
    // the preactivation required by DGELU. This is an output-state contract, not
    // an additional expression parent.
    bool matmul_forward_epilogue_aux = false;
    MatmulPackedRowBinding matmul_packed_row_binding = MatmulPackedRowBinding::None;
    uint64_t matmul_packed_row_capacity = 0;
    // A packed-row MATMUL by column group (a grouped convolution's GEMMs): `groups` products in one stage, each on its
    // own column block of the packed-row operands, which stay rank-2 [rows, groups * columns] tensors. An operand that
    // is not bound to the packed rows is the groups' matrices one after another. With g groups:
    //   RowsA                        out[:, j n ...] = lhs[:, j k ...] x rhs_j       lhs [A, g k], rhs [g k, n], out [A, g n]
    //   RowsA, transpose_rhs         out[:, j k ...] = lhs[:, j n ...] x rhs_j^T     lhs [A, g n], rhs [g k, n], out [A, g k]
    //   RowsAAndRowsB, transpose_lhs out_j = lhs[:, j k ...]^T x rhs[:, j n ...]     lhs [A, g k], rhs [A, g n], out [g k, n]
    // The second and third are the first's gradients, so autodiff stays within the three (columnGroupMatmulOutputDims).
    uint32_t matmul_column_groups = 1;
    ConvolutionSpatial2d conv_spatial_2d{};
    ConvolutionSpatial3d conv_spatial_3d{};
    uint64_t conv_groups = 1;
    // DIRECT_CONV1D and its routes. A dense DIRECT_CONV1D leaves the channel counts 0 (they come from the
    // operands' dimensions).
    ConvolutionSpatial1d ragged_conv_spatial_1d{};
    uint64_t ragged_conv1d_input_channels = 0;
    uint64_t ragged_conv1d_output_channels = 0;
    uint64_t ragged_conv1d_kernel_width = 0;
    uint64_t ragged_conv1d_groups = 1;
    // DIRECT_CONV1D: the epilogue applied to z = the convolution + the bias, in FP32, as the JSON
    // of an ExpressionDefinition with one input "z" and one output (directConv1dEpilogueJson); empty for none.
    std::string direct_conv1d_epilogue;
    // DIRECT_CONV1D on ragged values: the node is a fold (DirectConv1dSource.h). Its input is [A, R * C_out], a plane of
    // C_out channels for each tap (the output of the channel-mixing GEMM), its filter operand is a scalar constant that
    // is not read, and output[t, c] = epilogue(bias + sum over k of input[t - pre + k * dilation, k * C_out + c]).
    // ragged_conv1d_input_channels is R * C_out and ragged_conv1d_groups is 1.
    // On a fold's gradient routes (DIRECT_CONV1D_BACKWARD_X: d input, the unfold; DIRECT_CONV1D_BACKWARD_BIAS) the
    // input operand is what the epilogue's derivative is taken at, [A, C_out] behind the fold's extent marker: the
    // fold's output y, or its pre-activation (direct_conv1d_fold_preactivation). The planes are not read. There is no
    // DIRECT_CONV1D_BACKWARD_FILTER route.
    bool direct_conv1d_fold = false;
    // A fold's pre-activation z [A, C_out], the sums before the bias and the epilogue, in the fold's output dtype: what
    // an epilogue's derivative is taken at when its result does not give it (Epilogue::result_derivative is empty).
    // On a fold's gradient routes: the input operand carries z, not y.
    // On a fold: its stage also stores z (one more output of the same kernel). Never set by a builder: a forward
    // equation compiled to retain it sets it, with the node of the forward expression the retained value belongs to
    // (not serialized; the compiler may renumber nodes).
    bool direct_conv1d_fold_preactivation = false;
    uint32_t direct_conv1d_fold_preactivation_node = UINT32_MAX;
    // A stage-local DIRECT_CONV1D and its DIRECT_CONV1D_BACKWARD_* routes: a ragged channel-mixing convolution whose
    // packed GEMM and fold were joined into one stage when its plan was compiled (EquationCompiler's
    // fuseMixConv1dStages; RaggedMixConv1d.h runs it). Never built by a builder and never in an expression that
    // AutoDiff sees: those hold the MATMUL and the fold. Its operands are x [A, C_in], the filter in the GEMM's layout
    // [C_in, R * C_out / groups] and the bias; ragged_conv1d_input_channels is 0 (it is x's, known when stamped), and
    // the pre-activation fields are the fold's. On its routes x, the filter, dY and the bias are where a
    // convolution's routes have them, and beta_node is what the epilogue's derivative is taken at (the forward's
    // output, or its pre-activation with direct_conv1d_fold_preactivation).
    bool direct_conv1d_mix = false;
    // The GEMMs' compute dtype (the MATMUL's that was joined); std::nullopt: the values' own.
    std::optional<DataType> direct_conv1d_mix_gemm_compute_dtype;
    cudnnSoftmaxAlgorithm_t softmax_algorithm = CUDNN_SOFTMAX_ACCURATE;
    cudnnSoftmaxMode_t softmax_mode = CUDNN_SOFTMAX_MODE_CHANNEL;

    AttentionTensorLayout attention_q_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout attention_k_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout attention_v_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout attention_o_layout = AttentionTensorLayout::BHSD;
    AttentionMaskKind attention_mask_kind = AttentionMaskKind::None;
    int64_t attention_diagonal_left_bound = 0;
    int64_t attention_diagonal_right_bound = 0;
    bool attention_has_scale = false;
    float attention_scale = 0.0f;
    bool attention_use_alibi_mask = false;
    bool attention_use_bias = false;
    bool attention_use_padding_mask = false;
    bool attention_use_ragged_offsets = false;
    // Placement-time per-row sequence capacities for packed [T,H,D] ragged
    // attention. These are semantic S_max values; T remains the physical packed
    // tensor capacity. Zero preserves the legacy rank-4 ragged contract.
    uint64_t attention_ragged_query_max_sequence_length = 0;
    uint64_t attention_ragged_kv_max_sequence_length = 0;
    bool attention_use_paged_kv_cache = false;
    int64_t attention_paged_kv_max_sequence_length = 0;
    float attention_dropout_probability = 0.0f;
    bool attention_use_fp8_forward_scaling = false;
    uint32_t attention_seq_len_q_node = UINT32_MAX;
    uint32_t attention_seq_len_kv_node = UINT32_MAX;
    uint32_t attention_ragged_offset_q_node = UINT32_MAX;
    uint32_t attention_ragged_offset_kv_node = UINT32_MAX;
    uint32_t attention_page_table_k_node = UINT32_MAX;
    uint32_t attention_page_table_v_node = UINT32_MAX;
    uint32_t attention_dropout_seed_node = UINT32_MAX;
    uint32_t attention_dropout_offset_node = UINT32_MAX;
    uint32_t attention_descale_q_node = UINT32_MAX;
    uint32_t attention_descale_k_node = UINT32_MAX;
    uint32_t attention_descale_v_node = UINT32_MAX;
    uint32_t attention_descale_s_node = UINT32_MAX;
    uint32_t attention_scale_s_node = UINT32_MAX;
    uint32_t attention_scale_o_node = UINT32_MAX;
    uint32_t attention_amax_s_node = UINT32_MAX;
    uint32_t attention_amax_o_node = UINT32_MAX;

    uint32_t rope_sequence_axis = 2;
    uint32_t rope_head_dim_axis = 3;
    uint64_t rope_rotary_dim = 0;
    double rope_base = 10000.0;
    int64_t rope_position_offset = 0;
    bool rope_interleaved = false;
    bool rope_inverse = false;
    RotaryScalingKind rope_scaling_kind = RotaryScalingKind::None;
    double rope_scaling_factor = 1.0;
    uint64_t rope_original_max_position_embeddings = 0;
    double rope_attention_factor = 1.0;
    double rope_yarn_beta_fast = 32.0;
    double rope_yarn_beta_slow = 1.0;
    double rope_llama3_low_freq_factor = 1.0;
    double rope_llama3_high_freq_factor = 4.0;
    std::vector<double> rope_long_rope_short_factors;
    std::vector<double> rope_long_rope_long_factors;
    // Optional one-element tensor metadata supplying the logical effective sequence length for
    // sequence-length-dependent scaling (Dynamic-NTK/LongRoPE). UINT32_MAX means use the
    // physical sequence-axis extent. This dependency is structural metadata and is not differentiable.
    uint32_t rope_effective_sequence_length_node = UINT32_MAX;
    // Optional rank-1 tensor containing one absolute position per element along rope_sequence_axis.
    // This is structural, non-differentiable metadata. When present, it replaces sequence-coordinate +
    // rope_position_offset for angle generation; rope_position_offset must be zero.
    uint32_t rope_position_ids_node = UINT32_MAX;
    bool rope_allow_in_place_materialization = false;

    uint64_t rms_norm_normalized_feature_count = 0;
    double rms_norm_epsilon = 1.0e-5;
    CudnnRmsNormFusedActivation rms_norm_fused_activation = CudnnRmsNormFusedActivation::NONE;
    // Non-zero only for packed ragged values. This is the number of packed
    // ragged rows represented by the flattened RMSNorm outer dimension; runtime
    // execution selects a cached row-capacity bucket from that domain.
    uint64_t rms_norm_packed_row_capacity = 0;

    uint64_t layer_norm_normalized_feature_count = 0;
    double layer_norm_epsilon = 1.0e-5;
    // Non-zero only for packed ragged values. Like RMSNorm, LayerNorm views
    // each logical value as one normalization sample across its channel tail and
    // runtime execution selects a finite row-capacity bucket from this domain.
    uint64_t layer_norm_packed_row_capacity = 0;

    bool embedding_has_padding_index = false;
    uint64_t embedding_padding_index = 0;

    ScanOp scan_op = ScanOp::Sum;
    ScanMode scan_mode = ScanMode::Exclusive;
    uint64_t scan_axis = UINT64_MAX;  // UINT64_MAX means final axis.
    bool scan_reverse = false;

    // Ragged runtime-extent metadata. RAGGED_VALUEWISE_EXTENT uses rhs as the
    // physical row-partition carrier. The device payload source is explicit so
    // fused kernels distinguish full [B+1] offsets from managed [1] active-count
    // inputs. Explicit segmented stages still use full offsets.
    RaggedRuntimeExtentSource ragged_runtime_extent_source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
    // ragged_runtime_offsets_input_slot is compiler-lowered stage metadata for packed
    // MATMUL/RMSNORM/LAYERNORM and is UINT32_MAX on ordinary user-authored expression nodes.
    uint32_t ragged_runtime_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_runtime_batch_size = 0;
    uint64_t ragged_runtime_max_active_values = 0;
    uint64_t ragged_runtime_max_values_per_row = 0;
    uint64_t ragged_runtime_elements_per_value = 1;
    bool segmented_broadcast_normalize_by_length = false;

    // For INPUT / RUNTIME_SCALAR nodes only: actual dtype of the bound runtime value.
    std::optional<DataType> input_tensor_dtype = std::nullopt;

    // Value semantics for this node.
    std::optional<DataType> output_dtype = std::nullopt;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> backward_output_dtype = std::nullopt;
    std::optional<DataType> backward_compute_dtype = std::nullopt;

    // for shape/reduction nodes only
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> reshape_dims;
    std::vector<uint64_t> view_dims;
    std::vector<uint64_t> view_strides;
    uint64_t view_element_offset = 0;
    std::vector<uint64_t> squeeze_axes;
    std::vector<uint64_t> unsqueeze_axes;
    std::vector<uint64_t> fill_dims;
    // BROADCAST_TO target dimensions. Keep this distinct from fill_dims: the
    // operation preserves input values while changing their logical index domain.
    std::vector<uint64_t> broadcast_dims;

    // For CUDA_KERNEL_OUTPUT nodes only. All output nodes for one custom CUDA
    // kernel application share cuda_kernel_spec_index and differ by
    // cuda_kernel_output_index. cuda_kernel_input_nodes contains the graph
    // inputs to the kernel in the user-declared ABI order.
    uint32_t cuda_kernel_spec_index = UINT32_MAX;
    uint32_t cuda_kernel_output_index = UINT32_MAX;
    std::vector<uint32_t> cuda_kernel_input_nodes;
};

struct NamedInput {
    enum class Kind : uint8_t {
        Tensor,
        RuntimeScalarFp32,
        TensorRuntimeScalar,
    };

    std::string name;
    uint32_t slot;
    Kind kind = Kind::Tensor;
};

struct OutputMaterializationContract {
    // Physical requirements on the returned output tensor belong here rather than
    // in the mathematical expression DAG. In particular, do not append algebraic
    // identities such as value + fill(0) to force a storage dtype, or
    // where(cond, value, value) merely to manufacture a distinct output allocation.
    // Genuine value/shape transformations remain explicit mathematical operations.
    std::optional<DataType> storage_dtype = std::nullopt;
    // When true, this named output's returned tensor allocation must not alias
    // the allocation returned for any other named output.
    bool require_distinct_storage = false;

    [[nodiscard]] bool isDefault() const { return !storage_dtype.has_value() && !require_distinct_storage; }

    bool operator==(const OutputMaterializationContract&) const = default;
};

struct NamedOutput {
    std::string name;
    uint32_t node_idx;
    OutputMaterializationContract materialization;
};

// Logical output roots stay in the persistent DAG until an explicit physical
// materialization boundary such as Outputs::physicalOutputs().
struct LogicalNamedOutput {
    std::string name;
    LogicalExpression node;
    OutputMaterializationContract materialization;
};

struct PhysicalExpression {
    std::vector<ExprNode> nodes;
    std::vector<NamedInput> inputs;
    std::vector<std::shared_ptr<const CudaKernelExpression>> cuda_kernel_expressions;
    uint32_t output_node = UINT32_MAX;

    uint32_t numInputs() const { return static_cast<uint32_t>(inputs.size()); }

    uint32_t getOrCreateInputSlot(const std::string& name, NamedInput::Kind kind = NamedInput::Kind::Tensor);

    std::set<std::string> getInputNames() const {
        std::set<std::string> names;
        for (const auto& in : inputs) {
            names.insert(in.name);
        }
        return names;
    }
};

// Return true when the value rooted at output_node depends on any physical
// stage-boundary operation. This answers a deliberately stronger question than
// merely checking the output node itself: an elementwise cast/scale applied to
// a GEMM/reduction gradient still crosses that materialization boundary.
inline bool expressionSubgraphContainsStageBoundary(const PhysicalExpression& expr, uint32_t output_node) {
    if (output_node == UINT32_MAX || output_node >= expr.nodes.size()) {
        return false;
    }

    std::vector<uint8_t> visit_state(expr.nodes.size(), 0);
    std::function<bool(uint32_t)> visit = [&](uint32_t node_idx) -> bool {
        if (node_idx == UINT32_MAX) {
            return false;
        }
        if (node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Expression subgraph references an out-of-range node.");
        }
        if (visit_state[node_idx] == 2) {
            return false;
        }
        if (visit_state[node_idx] == 3) {
            return true;
        }
        if (visit_state[node_idx] == 1) {
            throw std::runtime_error("Expression subgraph contains a cycle.");
        }

        const ExprNode& node = expr.nodes[node_idx];
        if (isExpressionCompilerStageBoundaryOp(node.op)) {
            visit_state[node_idx] = 3;
            return true;
        }

        visit_state[node_idx] = 1;
        auto parentHasBoundary = [&](uint32_t parent_idx) { return parent_idx != UINT32_MAX && visit(parent_idx); };
        bool has_boundary = parentHasBoundary(node.lhs) || parentHasBoundary(node.rhs) || parentHasBoundary(node.aux) ||
                            parentHasBoundary(node.alpha_node) || parentHasBoundary(node.beta_node) ||
                            parentHasBoundary(node.matmul_epilogue_aux) ||
                            parentHasBoundary(node.rope_effective_sequence_length_node) ||
                            parentHasBoundary(node.rope_position_ids_node) ||
                            parentHasBoundary(node.attention_seq_len_q_node) ||
                            parentHasBoundary(node.attention_seq_len_kv_node) ||
                            parentHasBoundary(node.attention_ragged_offset_q_node) ||
                            parentHasBoundary(node.attention_ragged_offset_kv_node) ||
                            parentHasBoundary(node.attention_page_table_k_node) ||
                            parentHasBoundary(node.attention_page_table_v_node) ||
                            parentHasBoundary(node.attention_dropout_seed_node) ||
                            parentHasBoundary(node.attention_dropout_offset_node) ||
                            parentHasBoundary(node.attention_descale_q_node) ||
                            parentHasBoundary(node.attention_descale_k_node) ||
                            parentHasBoundary(node.attention_descale_v_node) ||
                            parentHasBoundary(node.attention_descale_s_node) ||
                            parentHasBoundary(node.attention_scale_s_node) ||
                            parentHasBoundary(node.attention_scale_o_node) ||
                            parentHasBoundary(node.attention_amax_s_node) ||
                            parentHasBoundary(node.attention_amax_o_node);
        if (!has_boundary && node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                if (parentHasBoundary(input_node)) {
                    has_boundary = true;
                    break;
                }
            }
        }

        visit_state[node_idx] = has_boundary ? 3 : 2;
        return has_boundary;
    };

    return visit(output_node);
}

#ifdef THOR_DEBUG
// Collapse node-level provenance to the provenance of one physical stage.
// Derivative work takes precedence over ordinary forward work.
inline ExpressionExecutionProvenance expressionExecutionProvenance(const PhysicalExpression& expr) {
    for (const ExprNode& node : expr.nodes) {
        if (node.execution_provenance == ExpressionExecutionProvenance::BackwardGradient) {
            return ExpressionExecutionProvenance::BackwardGradient;
        }
    }
    return ExpressionExecutionProvenance::Forward;
}
#endif

struct PhysicalConditionalOutputs;

struct PhysicalOutputs {
    std::shared_ptr<PhysicalExpression> expr;
    std::vector<NamedOutput> outputs;
    std::shared_ptr<PhysicalConditionalOutputs> conditional;

    [[nodiscard]] bool isConditional() const { return static_cast<bool>(conditional); }
};

struct PhysicalConditionalOutputs {
    PhysicalOutputs predicate;
    PhysicalOutputs then_branch;
    PhysicalOutputs else_branch;
};

struct ExpressionDefinition {
    PhysicalOutputs outputs;
    std::vector<std::string> expected_input_names;
    std::vector<std::string> expected_output_names;
    std::string canonical_hash;
    mutable nlohmann::json cuda_kernel_manifest_signature;

    [[nodiscard]] nlohmann::json architectureJson() const;
    [[nodiscard]] nlohmann::json architectureJsonWithCudaKernelManifestSignature() const;
    [[nodiscard]] bool hasCudaKernelExpressions() const;
    [[nodiscard]] std::vector<std::string> cudaKernelSigningPublicKeys() const;
    [[nodiscard]] std::vector<CudaKernelOutOfBandKeys> cudaKernelOutOfBandKeys() const;
    [[nodiscard]] std::vector<CudaKernelSourceInspection> cudaKernelSourceInfo() const;
    [[nodiscard]] std::vector<std::string> cudaKernelSources() const;
    [[nodiscard]] nlohmann::json cudaKernelSourceInfoJson() const;
    void allowUnsafeLoadedCudaKernelSourceCompilation(const std::string& trusted_ed25519_public_key,
                                                       const std::string& trusted_source_decryption_key = "");
    [[nodiscard]] static ExpressionDefinition fromOutputs(const Outputs& outputs);
    [[nodiscard]] static ExpressionDefinition deserialize(const nlohmann::json& j,
                                                        bool allow_unsafe_loaded_cuda_source = false,
                                                        const std::string& trusted_ed25519_public_key = "",
                                                        const std::string& trusted_source_decryption_key = "");
    void validate() const;
};

class Outputs {
   public:
    [[nodiscard]] std::vector<std::string> outputNames() const;
    [[nodiscard]] Expression outputExpression(size_t index) const;
    [[nodiscard]] Expression outputExpression(const std::string& name) const;
    [[nodiscard]] std::set<std::string> getInputNames() const;
    [[nodiscard]] bool isConditional() const { return static_cast<bool>(conditional_outputs); }

    // Ordinary Outputs are logical. This is the explicit boundary that lowers
    // every named root in one context so shared ancestry remains shared.
    [[nodiscard]] PhysicalOutputs physicalOutputs() const;

    // Ordinary physical roots are imported through one importer context.
    // Conditional packages remain physical because conditional execution is a
    // compiler/runtime packaging concern rather than an Expression DAG node.
    [[nodiscard]] static Outputs fromPhysicalOutputs(PhysicalOutputs physicalOutputs);

    // Every named root of `parts`, in order, as one Outputs: lowered and compiled together, so outputs of the same
    // shape come out of one kernel. Each output keeps its materialization contract. The parts must be ordinary (not
    // conditional) and their output names distinct.
    [[nodiscard]] static Outputs combine(const std::vector<Outputs>& parts);

    [[nodiscard]] static Outputs conditional(const Expression& predicate, const Outputs& then_outputs, const Outputs& else_outputs);
    [[nodiscard]] static Outputs ifElse(const Expression& predicate, const Outputs& then_outputs, const Outputs& else_outputs) {
        return conditional(predicate, then_outputs, else_outputs);
    }
    [[nodiscard]] static Outputs ifElifElse(const Expression& predicate,
                                            const Outputs& then_outputs,
                                            const std::vector<std::pair<Expression, Outputs>>& elif_branches,
                                            const Outputs& else_outputs);

   private:
    std::vector<LogicalNamedOutput> logical_outputs;

    // Conditional execution is intentionally still represented by the existing
    // physical package. These fields are empty for ordinary Outputs.
    std::shared_ptr<PhysicalExpression> conditional_expr;
    std::vector<NamedOutput> conditional_named_outputs;
    std::shared_ptr<PhysicalConditionalOutputs> conditional_outputs;

    explicit Outputs(std::vector<LogicalNamedOutput> logical_outputs)
        : logical_outputs(std::move(logical_outputs)) {}

    Outputs(std::shared_ptr<PhysicalExpression> conditional_expr,
            std::vector<NamedOutput> conditional_named_outputs,
            std::shared_ptr<PhysicalConditionalOutputs> conditional_outputs)
        : conditional_expr(std::move(conditional_expr)),
          conditional_named_outputs(std::move(conditional_named_outputs)),
          conditional_outputs(std::move(conditional_outputs)) {}

    friend class Expression;
};

struct AttentionOptions {
    AttentionTensorLayout q_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout k_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout v_layout = AttentionTensorLayout::BHSD;
    AttentionTensorLayout o_layout = AttentionTensorLayout::BHSD;
    AttentionMaskKind mask_kind = AttentionMaskKind::None;
    int64_t diagonal_left_bound = 0;
    int64_t diagonal_right_bound = 0;
    std::optional<float> attention_scale = std::nullopt;
    bool use_alibi_mask = false;
    bool use_padding_mask = false;
    // Optional semantic S_max capacities for canonical packed ragged q/o and
    // k/v. High-level RaggedTensor Attention populates these from
    // max_values_per_row. Low-level legacy rank-4 ragged expressions may leave
    // them zero because their rank-4 S dimension already is S_max.
    uint64_t ragged_query_max_sequence_length = 0;
    uint64_t ragged_kv_max_sequence_length = 0;
    float dropout_probability = 0.0f;
    bool use_fp8_forward_scaling = false;
    bool use_paged_kv_cache = false;
    int64_t paged_kv_max_sequence_length = 0;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> output_dtype = std::nullopt;
};

class Expression {
   public:
    [[nodiscard]] static Stream& getNextHelperStream(uint32_t gpu_num);

    [[nodiscard]] Expression(double value);

    [[nodiscard]] std::set<std::string> getInputNames() const;

    [[nodiscard]] static Outputs outputs(const std::vector<std::pair<std::string, Expression>>& named_exprs);
    [[nodiscard]] static Outputs outputs(std::initializer_list<std::pair<std::string, Expression>> named_exprs);

    [[nodiscard]] static Expression input(const std::string& name,
                                          std::optional<DataType> compute_dtype = std::nullopt,
                                          std::optional<DataType> output_dtype = std::nullopt);
    [[nodiscard]] static Expression runtimeScalar(const std::string& name,
                                                  std::optional<DataType> compute_dtype = std::nullopt,
                                                  std::optional<DataType> output_dtype = std::nullopt);
    [[nodiscard]] static Expression tensorRuntimeScalar(const std::string& name,
                                                        std::optional<DataType> compute_dtype = std::nullopt,
                                                        std::optional<DataType> output_dtype = std::nullopt);
    [[nodiscard]] static Expression constantScalar(double value);
    [[nodiscard]] static Expression fill(double value,
                                         const std::vector<uint64_t>& dims,
                                         std::optional<DataType> output_dtype = std::nullopt);

    [[nodiscard]] PhysicalExpression expression() const;
    [[nodiscard]] bool isSameLogicalNode(const Expression& other) const {
        return node && other.node && node.get() == other.node.get();
    }

    [[nodiscard]] Expression operator+(const Expression& other) const;
    [[nodiscard]] Expression operator-(const Expression& other) const;
    [[nodiscard]] Expression operator*(const Expression& other) const;
    [[nodiscard]] Expression operator/(const Expression& other) const;

    [[nodiscard]] Expression operator==(const Expression& other) const;
    [[nodiscard]] Expression operator!=(const Expression& other) const;
    [[nodiscard]] Expression operator<(const Expression& other) const;
    [[nodiscard]] Expression operator<=(const Expression& other) const;
    [[nodiscard]] Expression operator>(const Expression& other) const;
    [[nodiscard]] Expression operator>=(const Expression& other) const;

    [[nodiscard]] Expression operator-() const;
    [[nodiscard]] Expression operator!() const;

    [[nodiscard]] Expression equal(const Expression& other) const;
    [[nodiscard]] Expression notEqual(const Expression& other) const;
    [[nodiscard]] Expression lessThan(const Expression& other) const;
    [[nodiscard]] Expression lessEqual(const Expression& other) const;
    [[nodiscard]] Expression greaterThan(const Expression& other) const;
    [[nodiscard]] Expression greaterEqual(const Expression& other) const;
    [[nodiscard]] Expression logicalAnd(const Expression& other) const;
    [[nodiscard]] Expression logicalOr(const Expression& other) const;
    [[nodiscard]] Expression logicalNot() const;
    [[nodiscard]] Expression cast(DataType output_dtype) const;
    [[nodiscard]] Expression select(const Expression& true_value, const Expression& false_value) const;

    [[nodiscard]] static Expression equal(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression notEqual(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression lessThan(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression lessEqual(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression greaterThan(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression greaterEqual(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression logicalAnd(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression logicalOr(const Expression& lhs, const Expression& rhs);
    [[nodiscard]] static Expression logicalNot(const Expression& input);
    [[nodiscard]] static Expression cast(const Expression& input, DataType output_dtype) { return input.cast(output_dtype); }
    [[nodiscard]] static Expression where(const Expression& condition, const Expression& true_value, const Expression& false_value);
    [[nodiscard]] static Expression select(const Expression& condition, const Expression& true_value, const Expression& false_value);
    // Inverted dropout: each element kept with probability 1 - p and scaled by 1 / (1 - p), or 0 (DropOutMask.h).
    // `seed` and `sequence` are INT64 scalars (normally tensor runtime scalars, DropOutRuntimeState's bindings): the
    // mask is a function of them and of each element's flat index in this value's dimensions, so it fuses into any
    // pointwise stage and its backward regenerates the same mask. p in [0, 1]; p = 0 is this value unchanged.
    [[nodiscard]] Expression dropout(const Expression& seed, const Expression& sequence, double probability) const;

    [[nodiscard]] Expression abs() const;
    [[nodiscard]] Expression ceil() const;
    [[nodiscard]] Expression floor() const;
    [[nodiscard]] Expression round() const;
    [[nodiscard]] Expression trunc() const;
    [[nodiscard]] Expression sin() const;
    [[nodiscard]] Expression cos() const;
    [[nodiscard]] Expression tan() const;
    [[nodiscard]] Expression csc() const;
    [[nodiscard]] Expression sec() const;
    [[nodiscard]] Expression cot() const;
    [[nodiscard]] Expression asin() const;
    [[nodiscard]] Expression acos() const;
    [[nodiscard]] Expression atan() const;
    [[nodiscard]] Expression acsc() const;
    [[nodiscard]] Expression asec() const;
    [[nodiscard]] Expression acot() const;
    [[nodiscard]] Expression sinh() const;
    [[nodiscard]] Expression cosh() const;
    [[nodiscard]] Expression csch() const;
    [[nodiscard]] Expression sech() const;
    [[nodiscard]] Expression coth() const;
    [[nodiscard]] Expression asinh() const;
    [[nodiscard]] Expression acosh() const;
    [[nodiscard]] Expression atanh() const;
    [[nodiscard]] Expression acsch() const;
    [[nodiscard]] Expression asech() const;
    [[nodiscard]] Expression acoth() const;
    [[nodiscard]] Expression erf() const;
    [[nodiscard]] Expression erfc() const;
    [[nodiscard]] Expression erfcx() const;
    [[nodiscard]] Expression erfinv() const;
    [[nodiscard]] Expression erfcinv() const;
    [[nodiscard]] Expression tgamma() const;
    [[nodiscard]] Expression lgamma() const;
    [[nodiscard]] Expression digamma() const;
    [[nodiscard]] Expression ln() const;
    [[nodiscard]] Expression log1p() const;
    [[nodiscard]] Expression log2() const;
    [[nodiscard]] Expression log10() const;
    [[nodiscard]] Expression log(double base) const;
    [[nodiscard]] Expression exp() const;
    [[nodiscard]] Expression expm1() const;
    [[nodiscard]] Expression exp2() const;
    [[nodiscard]] Expression exp10() const;
    [[nodiscard]] Expression sqrt() const;
    [[nodiscard]] static Expression sqrt(const Expression& expr);
    [[nodiscard]] Expression normcdf() const;
    [[nodiscard]] Expression rotaryPositionEmbedding(RotaryPositionEmbeddingOptions options = {}) const;
    [[nodiscard]] Expression rotaryPositionEmbeddingWithEffectiveSequenceLength(
        const Expression& effective_sequence_length, RotaryPositionEmbeddingOptions options) const;
    [[nodiscard]] Expression rotaryPositionEmbeddingWithPositionIds(
        const Expression& position_ids, RotaryPositionEmbeddingOptions options = {}) const;
    [[nodiscard]] Expression rotaryPositionEmbeddingWithPositionIdsAndEffectiveSequenceLength(
        const Expression& position_ids,
        const Expression& effective_sequence_length,
        RotaryPositionEmbeddingOptions options) const;
    [[nodiscard]] Expression rope(RotaryPositionEmbeddingOptions options = {}) const { return rotaryPositionEmbedding(std::move(options)); }
    [[nodiscard]] static Expression rotaryPositionEmbedding(const Expression& input, RotaryPositionEmbeddingOptions options = {}) {
        return input.rotaryPositionEmbedding(std::move(options));
    }
    [[nodiscard]] static Expression rope(const Expression& input, RotaryPositionEmbeddingOptions options = {}) {
        return input.rotaryPositionEmbedding(std::move(options));
    }
    [[nodiscard]] Expression reshape(const std::vector<uint64_t>& new_dims) const;
    [[nodiscard]] Expression broadcastTo(const std::vector<uint64_t>& target_dims) const;
    [[nodiscard]] static Expression broadcastTo(const Expression& input, const std::vector<uint64_t>& target_dims) {
        return input.broadcastTo(target_dims);
    }
    [[nodiscard]] Expression stridedView(const std::vector<uint64_t>& dims,
                                         const std::vector<uint64_t>& strides_elements,
                                         uint64_t element_offset = 0) const;
    [[nodiscard]] Expression stridedViewBackward(const std::vector<uint64_t>& source_dims,
                                                 const std::vector<uint64_t>& view_dims,
                                                 const std::vector<uint64_t>& view_strides_elements,
                                                 uint64_t view_element_offset = 0) const;
    [[nodiscard]] Expression unsqueeze(const std::vector<uint64_t>& unsqueeze_axes) const;
    [[nodiscard]] Expression squeeze(const std::vector<uint64_t>& squeeze_axes) const;
    [[nodiscard]] Expression transpose() const;
    // Gathers along `axis` with UINT32/UINT64 indices; an index >= dims[axis] yields 0.
    [[nodiscard]] Expression takeAlongAxis(const Expression& indices, int64_t axis = -1) const;
    [[nodiscard]] static Expression takeAlongAxis(const Expression& input, const Expression& indices, int64_t axis = -1);
    // A reverse scan runs each row from its last element to its first (SegmentedScan.h): "so far" counts from the
    // row's end, and of equal elements an arg scan takes the first it meets, the last in the row.
    [[nodiscard]] Expression scan(ScanOp op = ScanOp::Sum, int64_t axis = -1, bool inclusive = true, bool reverse = false) const;
    [[nodiscard]] static Expression scan(const Expression& input,
                                         ScanOp op = ScanOp::Sum,
                                         int64_t axis = -1,
                                         bool inclusive = true,
                                         bool reverse = false);
    [[nodiscard]] Expression exclusiveScanSum(int64_t axis = -1) const { return scan(ScanOp::Sum, axis, false); }
    [[nodiscard]] Expression inclusiveScanSum(int64_t axis = -1) const { return scan(ScanOp::Sum, axis, true); }
    [[nodiscard]] Expression prefixCount(bool inclusive = true, int64_t axis = -1) const;
    [[nodiscard]] Expression segmentedScan(const Expression& offsets,
                                           ScanOp op = ScanOp::Sum,
                                           bool inclusive = true,
                                           bool reverse = false) const;
    [[nodiscard]] static Expression segmentedScan(const Expression& input,
                                                  const Expression& offsets,
                                                  ScanOp op = ScanOp::Sum,
                                                  bool inclusive = true,
                                                  bool reverse = false);
    [[nodiscard]] Expression segmentedReduceSum(const Expression& offsets) const;
    [[nodiscard]] Expression segmentedReduceMin(const Expression& offsets) const;
    [[nodiscard]] Expression segmentedReduceMax(const Expression& offsets) const;
    [[nodiscard]] Expression segmentedReduceMean(const Expression& offsets) const;
    [[nodiscard]] static Expression segmentedReduceSum(const Expression& input, const Expression& offsets);
    [[nodiscard]] static Expression segmentedReduceMin(const Expression& input, const Expression& offsets);
    [[nodiscard]] static Expression segmentedReduceMax(const Expression& input, const Expression& offsets);
    [[nodiscard]] static Expression segmentedReduceMean(const Expression& input, const Expression& offsets);
    [[nodiscard]] Expression withRaggedRuntimeExtent(
        const Expression& partition_input,
        uint64_t batch_size,
        uint64_t max_active_values,
        uint64_t elements_per_value,
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS) const;
    [[nodiscard]] std::pair<Expression, Expression> scanWithIndices(ScanOp op,
                                                                    int64_t axis = -1,
                                                                    bool inclusive = true,
                                                                    bool reverse = false) const;
    [[nodiscard]] std::pair<Expression, Expression> segmentedScanWithIndices(const Expression& offsets,
                                                                             ScanOp op,
                                                                             bool inclusive = true,
                                                                             bool reverse = false) const;
    [[nodiscard]] static Expression exclusiveScanSum(const Expression& input, int64_t axis = -1) {
        return scan(input, ScanOp::Sum, axis, false);
    }
    [[nodiscard]] static Expression inclusiveScanSum(const Expression& input, int64_t axis = -1) {
        return scan(input, ScanOp::Sum, axis, true);
    }
    [[nodiscard]] static Expression prefixCount(const Expression& mask, bool inclusive = true, int64_t axis = -1) {
        return mask.prefixCount(inclusive, axis);
    }
    [[nodiscard]] Expression pow(const Expression& exponent) const;

    // Numerically stable activation-shaped expression helpers. These prefer dedicated CUDA special-function
    // expression ops where available (tanhf, log1pf, expm1f, normcdff).
    [[nodiscard]] Expression relu() const;
    [[nodiscard]] Expression sigmoid() const;
    [[nodiscard]] Expression tanh() const;
    [[nodiscard]] Expression softplus() const;
    [[nodiscard]] Expression elu(double alpha = 1.0) const;
    [[nodiscard]] Expression selu() const;
    [[nodiscard]] Expression gelu() const;
    [[nodiscard]] Expression mish() const;
    [[nodiscard]] Expression relu6() const;
    [[nodiscard]] Expression hardTanh(double min_value = -1.0, double max_value = 1.0) const;
    [[nodiscard]] Expression hardSwish() const;
    [[nodiscard]] Expression threshold(double threshold = 0.0, double value = 0.0) const;
    [[nodiscard]] Expression swish() const;
    [[nodiscard]] Expression softmax(cudnnSoftmaxAlgorithm_t algorithm = CUDNN_SOFTMAX_ACCURATE,
                                     cudnnSoftmaxMode_t mode = CUDNN_SOFTMAX_MODE_CHANNEL) const;
    [[nodiscard]] Expression logSoftmax(cudnnSoftmaxMode_t mode = CUDNN_SOFTMAX_MODE_CHANNEL) const;

    // Matrix multiply with NumPy/PyTorch-style batched semantics:
    //   [..., M, K] @ [..., K, N] -> broadcast_batch(...), M, N
    // transpose_lhs/transpose_rhs apply only to the final two matrix axes.
    [[nodiscard]] static Expression matmul(const Expression& lhs,
                                           const Expression& rhs,
                                           bool transpose_lhs = false,
                                           bool transpose_rhs = false,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           std::optional<uint64_t> packed_row_capacity = std::nullopt,
                                           uint32_t column_groups = 1);
    [[nodiscard]] static Expression gemm(const Expression& lhs,
                                         const Expression& rhs,
                                         const Expression& addend,
                                         double alpha = 1.0,
                                         double beta = 1.0,
                                         bool transpose_lhs = false,
                                         bool transpose_rhs = false,
                                         bool transpose_addend = false,
                                         std::optional<DataType> compute_dtype = std::nullopt,
                                         std::optional<DataType> output_dtype = std::nullopt);
    [[nodiscard]] static Expression gemm(const Expression& lhs,
                                         const Expression& rhs,
                                         const Expression& addend,
                                         const Expression& alpha,
                                         const Expression& beta,
                                         bool transpose_lhs = false,
                                         bool transpose_rhs = false,
                                         bool transpose_addend = false,
                                         std::optional<DataType> compute_dtype = std::nullopt,
                                         std::optional<DataType> output_dtype = std::nullopt);

    [[nodiscard]] static Expression rmsNorm(const Expression& input,
                                            const Expression& scale,
                                            uint64_t normalized_feature_count,
                                            double epsilon = 1.0e-5,
                                            std::optional<DataType> compute_dtype = std::nullopt,
                                            std::optional<DataType> output_dtype = std::nullopt,
                                            std::optional<uint64_t> packed_row_capacity = std::nullopt);
    [[nodiscard]] Expression rmsNorm(const Expression& scale,
                                      uint64_t normalized_feature_count,
                                      double epsilon = 1.0e-5,
                                      std::optional<DataType> compute_dtype = std::nullopt,
                                      std::optional<DataType> output_dtype = std::nullopt,
                                      std::optional<uint64_t> packed_row_capacity = std::nullopt) const {
        return rmsNorm(*this, scale, normalized_feature_count, epsilon, compute_dtype, output_dtype, packed_row_capacity);
    }

    [[nodiscard]] static Expression layerNorm(const Expression& input,
                                              const Expression& scale,
                                              const Expression& bias,
                                              uint64_t normalized_feature_count,
                                              double epsilon = 1.0e-5,
                                              std::optional<DataType> compute_dtype = std::nullopt,
                                              std::optional<DataType> output_dtype = std::nullopt,
                                              std::optional<uint64_t> packed_row_capacity = std::nullopt);
    [[nodiscard]] Expression layerNorm(const Expression& scale,
                                       const Expression& bias,
                                       uint64_t normalized_feature_count,
                                       double epsilon = 1.0e-5,
                                       std::optional<DataType> compute_dtype = std::nullopt,
                                       std::optional<DataType> output_dtype = std::nullopt,
                                       std::optional<uint64_t> packed_row_capacity = std::nullopt) const {
        return layerNorm(*this, scale, bias, normalized_feature_count, epsilon, compute_dtype, output_dtype, packed_row_capacity);
    }

    [[nodiscard]] static Expression embeddingLookup(const Expression& indices,
                                                    const Expression& weights,
                                                    std::optional<uint64_t> padding_index = std::nullopt,
                                                    std::optional<DataType> output_dtype = std::nullopt);

    [[nodiscard]] static Expression scaledDotProductAttention(const Expression& q,
                                                              const Expression& k,
                                                              const Expression& v,
                                                              AttentionOptions options = {});
    [[nodiscard]] static Expression scaledDotProductAttentionWithDropout(const Expression& q,
                                                                         const Expression& k,
                                                                         const Expression& v,
                                                                         const Expression& dropout_seed,
                                                                         const Expression& dropout_offset,
                                                                         AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttention(
        const Expression& q, const Expression& k, const Expression& v, const Expression& bias, AttentionOptions options = {});
    [[nodiscard]] static Expression scaledDotProductAttentionWithDropout(const Expression& q,
                                                                         const Expression& k,
                                                                         const Expression& v,
                                                                         const Expression& bias,
                                                                         const Expression& dropout_seed,
                                                                         const Expression& dropout_offset,
                                                                         AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttention(const Expression& q,
                                                              const Expression& k,
                                                              const Expression& v,
                                                              const Expression& q_seq_len,
                                                              const Expression& kv_seq_len,
                                                              AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttentionFp8Forward(const Expression& q,
                                                                        const Expression& k,
                                                                        const Expression& v,
                                                                        const Expression& descale_q,
                                                                        const Expression& descale_k,
                                                                        const Expression& descale_v,
                                                                        const Expression& descale_s,
                                                                        const Expression& scale_s,
                                                                        const Expression& scale_o,
                                                                        const Expression& amax_s,
                                                                        const Expression& amax_o,
                                                                        AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttentionFp8Forward(const Expression& q,
                                                                        const Expression& k,
                                                                        const Expression& v,
                                                                        const Expression& q_seq_len,
                                                                        const Expression& kv_seq_len,
                                                                        const Expression& descale_q,
                                                                        const Expression& descale_k,
                                                                        const Expression& descale_v,
                                                                        const Expression& descale_s,
                                                                        const Expression& scale_s,
                                                                        const Expression& scale_o,
                                                                        const Expression& amax_s,
                                                                        const Expression& amax_o,
                                                                        AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttentionPagedKv(const Expression& q,
                                                                     const Expression& k,
                                                                     const Expression& v,
                                                                     const Expression& q_seq_len,
                                                                     const Expression& kv_seq_len,
                                                                     const Expression& page_table_k,
                                                                     const Expression& page_table_v,
                                                                     AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttentionRagged(const Expression& q,
                                                                    const Expression& k,
                                                                    const Expression& v,
                                                                    const Expression& q_offsets,
                                                                    const Expression& kv_offsets,
                                                                    AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttentionRagged(const Expression& q,
                                                                    const Expression& k,
                                                                    const Expression& v,
                                                                    const Expression& bias,
                                                                    const Expression& q_offsets,
                                                                    const Expression& kv_offsets,
                                                                    AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttentionRagged(const Expression& q,
                                                                    const Expression& k,
                                                                    const Expression& v,
                                                                    const Expression& q_offsets,
                                                                    const Expression& kv_offsets,
                                                                    const Expression& dropout_seed,
                                                                    const Expression& dropout_offset,
                                                                    AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttentionRagged(const Expression& q,
                                                                    const Expression& k,
                                                                    const Expression& v,
                                                                    const Expression& bias,
                                                                    const Expression& q_offsets,
                                                                    const Expression& kv_offsets,
                                                                    const Expression& dropout_seed,
                                                                    const Expression& dropout_offset,
                                                                    AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttention(const Expression& q,
                                                              const Expression& k,
                                                              const Expression& v,
                                                              const Expression& q_seq_len,
                                                              const Expression& kv_seq_len,
                                                              const Expression& dropout_seed,
                                                              const Expression& dropout_offset,
                                                              AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttention(const Expression& q,
                                                              const Expression& k,
                                                              const Expression& v,
                                                              const Expression& bias,
                                                              const Expression& q_seq_len,
                                                              const Expression& kv_seq_len,
                                                              AttentionOptions options);
    [[nodiscard]] static Expression scaledDotProductAttention(const Expression& q,
                                                              const Expression& k,
                                                              const Expression& v,
                                                              const Expression& bias,
                                                              const Expression& q_seq_len,
                                                              const Expression& kv_seq_len,
                                                              const Expression& dropout_seed,
                                                              const Expression& dropout_offset,
                                                              AttentionOptions options);
    [[nodiscard]] static Expression attention(const Expression& q,
                                              const Expression& k,
                                              const Expression& v,
                                              AttentionOptions options = {}) {
        return scaledDotProductAttention(q, k, v, std::move(options));
    }
    [[nodiscard]] static Expression attention(
        const Expression& q, const Expression& k, const Expression& v, const Expression& bias, AttentionOptions options = {}) {
        return scaledDotProductAttention(q, k, v, bias, std::move(options));
    }
    [[nodiscard]] static Expression attention(const Expression& q,
                                              const Expression& k,
                                              const Expression& v,
                                              const Expression& q_seq_len,
                                              const Expression& kv_seq_len,
                                              AttentionOptions options) {
        return scaledDotProductAttention(q, k, v, q_seq_len, kv_seq_len, std::move(options));
    }
    [[nodiscard]] static Expression attention(const Expression& q,
                                              const Expression& k,
                                              const Expression& v,
                                              const Expression& bias,
                                              const Expression& q_seq_len,
                                              const Expression& kv_seq_len,
                                              AttentionOptions options) {
        return scaledDotProductAttention(q, k, v, bias, q_seq_len, kv_seq_len, std::move(options));
    }

    [[nodiscard]] static Expression conv1d(const Expression& input,
                                           const Expression& filter,
                                           ConvolutionSpatial1d spatial = {},
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           uint64_t groups = 1);
    // Thor's direct convolution (DIRECT_CONV1D): x [N, C_in, W], filter [C_out, C_in / groups, kernel_width], an optional
    // bias [C_out], then `epilogue`, a pointwise expression of the single input "z" (z = convolution + bias, FP32) that
    // runs in the same kernel; std::nullopt for none. Accumulates in FP32.
    [[nodiscard]] static Expression directConv1d(const Expression& input,
                                                 const Expression& filter,
                                                 const std::optional<Expression>& bias,
                                                 uint64_t kernel_width,
                                                 ConvolutionSpatial1d spatial = {},
                                                 uint64_t groups = 1,
                                                 const std::optional<Expression>& epilogue = std::nullopt,
                                                 std::optional<DataType> output_dtype = std::nullopt);
    [[nodiscard]] static Expression conv2d(const Expression& input,
                                           const Expression& filter,
                                           ConvolutionSpatial2d spatial,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           uint64_t groups = 1);
    [[nodiscard]] static Expression conv3d(const Expression& input,
                                           const Expression& filter,
                                           ConvolutionSpatial3d spatial,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           uint64_t groups = 1);
    [[nodiscard]] static Expression conv3d(const Expression& input,
                                           const Expression& filter,
                                           int32_t stride_d = 1,
                                           int32_t stride_h = 1,
                                           int32_t stride_w = 1,
                                           int32_t pad_d = 0,
                                           int32_t pad_h = 0,
                                           int32_t pad_w = 0,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           uint64_t groups = 1);

    [[nodiscard]] Expression reduction(ExprOp op,
                                       const std::vector<uint64_t>& reduction_axes,
                                       const std::vector<uint64_t>& squeeze_axes,
                                       std::optional<DataType> compute_dtype) const;
    [[nodiscard]] Expression reduce_sum(const std::vector<uint64_t>& reduction_axes = {},
                                        const std::vector<uint64_t>& squeeze_axes = {},
                                        std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression reduce_prod(const std::vector<uint64_t>& reduction_axes = {},
                                         const std::vector<uint64_t>& squeeze_axes = {},
                                         std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression reduce_min(const std::vector<uint64_t>& reduction_axes = {},
                                        const std::vector<uint64_t>& squeeze_axes = {},
                                        std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression reduce_max(const std::vector<uint64_t>& reduction_axes = {},
                                        const std::vector<uint64_t>& squeeze_axes = {},
                                        std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression argmin(const std::vector<uint64_t>& reduction_axes = {},
                                    const std::vector<uint64_t>& squeeze_axes = {},
                                    std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression argmax(const std::vector<uint64_t>& reduction_axes = {},
                                    const std::vector<uint64_t>& squeeze_axes = {},
                                    std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression reduce_mean(const std::vector<uint64_t>& reduction_axes = {},
                                         const std::vector<uint64_t>& squeeze_axes = {},
                                         std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression reduce_norm1(const std::vector<uint64_t>& reduction_axes = {},
                                          const std::vector<uint64_t>& squeeze_axes = {},
                                          std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression reduce_norm2(const std::vector<uint64_t>& reduction_axes = {},
                                          const std::vector<uint64_t>& squeeze_axes = {},
                                          std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] Expression reduce_sum_squares(const std::vector<uint64_t>& reduction_axes = {},
                                                const std::vector<uint64_t>& squeeze_axes = {},
                                                std::optional<DataType> compute_dtype = std::nullopt) const;

    [[nodiscard]] Expression min(const Expression& other) const;
    [[nodiscard]] Expression max(const Expression& other) const;
    // This value rounded as an accumulating store into `target` (BF16, FP16, FP8_E4M3 or FP8_E5M2) is: stochastically
    // or to nearest, as Thor's stochastic-rounding setting for `target` says when the kernel is compiled
    // (StochasticRound.h). Computed in FP32, `target` output. `seed` is a scalar that changes with every evaluation
    // (a runtime scalar holding stochasticRoundSeed(step)).
    [[nodiscard]] Expression stochasticRound(DataType target, const Expression& seed) const;
    // The stochastic-round op for a target dtype (throws for any other dtype), and back.
    [[nodiscard]] static ExprOp stochasticRoundOp(DataType target);
    [[nodiscard]] static bool isStochasticRoundOp(ExprOp op);
    [[nodiscard]] static DataType stochasticRoundTarget(ExprOp op);

    [[nodiscard]] Expression clamp(const Expression& lower_bound, const Expression& upper_bound) const;
    [[nodiscard]] Expression clamp(double lower_bound, double upper_bound) const;
    [[nodiscard]] static Expression clamp(const Expression& input, const Expression& lower_bound, const Expression& upper_bound);
    [[nodiscard]] static Expression clamp(const Expression& input, double lower_bound, double upper_bound);

    [[nodiscard]] Expression dotProduct(const Expression& other, std::optional<DataType> compute_dtype = std::nullopt) const;
    [[nodiscard]] static Expression dotProduct(const Expression& lhs,
                                               const Expression& rhs,
                                               std::optional<DataType> compute_dtype = std::nullopt);

    [[nodiscard]] Expression outerProduct(const Expression& other,
                                          std::optional<DataType> compute_dtype = std::nullopt,
                                          std::optional<DataType> output_dtype = std::nullopt) const;
    [[nodiscard]] static Expression outerProduct(const Expression& lhs,
                                                 const Expression& rhs,
                                                 std::optional<DataType> compute_dtype = std::nullopt,
                                                 std::optional<DataType> output_dtype = std::nullopt);

    [[nodiscard]] Expression withDTypes(std::optional<DataType> compute_dtype = std::nullopt,
                                        std::optional<DataType> output_dtype = std::nullopt) const;
    [[nodiscard]] Expression withComputeDType(DataType compute_dtype) const;
    [[nodiscard]] Expression withOutputDType(DataType output_dtype) const;

    [[nodiscard]] Expression substituteInput(const std::string& input_name, const Expression& replacement) const;

    [[nodiscard]] static bool isLeafOp(ExprOp op);
    [[nodiscard]] static bool isUnaryOp(ExprOp op);
    [[nodiscard]] static bool isBinaryOp(ExprOp op);
    [[nodiscard]] static bool isTernaryOp(ExprOp op);

   private:
    friend class ExpressionInternalAccess;
    friend class Outputs;
    friend class RaggedExpression;

    LogicalExpression node;

    [[nodiscard]] explicit Expression(LogicalExpression node) : node(std::move(node)) {}

    // Immutable-ready construction seam: callers populate every non-edge semantic
    // attribute before construction; these helpers bind only the operand edges.
    [[nodiscard]] static Expression binaryOp(const Expression& lhsExpr, const Expression& rhsExpr, ExprOp op);
    [[nodiscard]] static Expression binaryOp(const Expression& lhsExpr, const Expression& rhsExpr, ExprNode semantics);
    [[nodiscard]] static Expression segmentedScanWithRaggedMetadata(const Expression& input,
                                                                    const Expression& offsets,
                                                                    ScanOp op,
                                                                    bool inclusive,
                                                                    bool reverse,
                                                                    uint64_t ragged_batch_size,
                                                                    uint64_t ragged_max_active_values);
    [[nodiscard]] static Expression segmentedReduceWithRaggedMetadata(const Expression& input,
                                                                      const Expression& offsets,
                                                                      ExprOp op,
                                                                      uint64_t ragged_batch_size,
                                                                      uint64_t ragged_max_active_values,
                                                                      uint64_t ragged_elements_per_value = 1);
    [[nodiscard]] static Expression ternaryOp(const Expression& lhsExpr, const Expression& rhsExpr, const Expression& auxExpr, ExprOp op);
    [[nodiscard]] static Expression ternaryOp(
        const Expression& lhsExpr, const Expression& rhsExpr, const Expression& auxExpr, ExprNode semantics);
    [[nodiscard]] static Expression quaternaryOp(
        const Expression& lhsExpr, const Expression& rhsExpr, const Expression& auxExpr, const Expression& fourthExpr, ExprOp op);
    [[nodiscard]] static Expression quaternaryOp(
        const Expression& lhsExpr, const Expression& rhsExpr, const Expression& auxExpr, const Expression& fourthExpr, ExprNode semantics);
    [[nodiscard]] static Expression unaryOp(const Expression& inputExpr, ExprOp op);
    [[nodiscard]] static Expression unaryOp(const Expression& inputExpr, ExprNode semantics);
    [[nodiscard]] static Expression attentionWithOptionalMetadata(const Expression& q,
                                                                  const Expression& k,
                                                                  const Expression& v,
                                                                  const Expression* bias,
                                                                  const Expression* q_seq_len,
                                                                  const Expression* kv_seq_len,
                                                                  const Expression* q_ragged_offsets,
                                                                  const Expression* kv_ragged_offsets,
                                                                  const Expression* page_table_k,
                                                                  const Expression* page_table_v,
                                                                  const Expression* dropout_seed,
                                                                  const Expression* dropout_offset,
                                                                  AttentionOptions options,
                                                                  const Expression* descale_q = nullptr,
                                                                  const Expression* descale_k = nullptr,
                                                                  const Expression* descale_v = nullptr,
                                                                  const Expression* descale_s = nullptr,
                                                                  const Expression* scale_s = nullptr,
                                                                  const Expression* scale_o = nullptr,
                                                                  const Expression* amax_s = nullptr,
                                                                  const Expression* amax_o = nullptr);

    friend class CudaKernelExpression;
};

inline Expression Expression::sigmoid() const {
    const Expression zero(0.0);
    const Expression one(1.0);

    // Stable for both signs:
    //   x >= 0: 1 / (1 + exp(-x))
    //   x <  0: exp(x) / (1 + exp(x))
    const Expression neg = -*this;
    const Expression numerator = (-neg.max(zero)).exp();
    const Expression denominator = one + (-this->abs()).exp();
    return numerator / denominator;
}

inline Expression Expression::softplus() const {
    const Expression zero(0.0);

    // log(1 + exp(x)) = max(x, 0) + log1p(exp(-abs(x)))
    return this->max(zero) + (-this->abs()).exp().log1p();
}

inline Expression Expression::elu(double alpha) const {
    const Expression zero(0.0);

    // Use expm1(min(x, 0)) so positive x does not evaluate exp(x), and negative values near zero keep precision.
    return this->max(zero) + (this->min(zero).expm1() * Expression(alpha));
}

inline Expression Expression::selu() const {
    const Expression zero(0.0);
    const Expression scale(1.05070098);
    const Expression scaleAlpha(1.758099326);

    return (this->max(zero) * scale) + (this->min(zero).expm1() * scaleAlpha);
}

inline Expression Expression::gelu() const {
    // Exact GELU: x * Phi(x), where Phi is the standard normal CDF. Both
    // branches intentionally reference the same authored expression node; the
    // persistent logical DAG preserves that shared producer through lowering.
    return *this * this->normcdf();
}

std::string formatFloatCanonical(double x);
bool isCommutative(ExprOp op);
std::string opName(ExprOp op);
std::string canonicalizeNode(const PhysicalExpression& expr, uint32_t nodeIndex, std::unordered_map<uint32_t, std::string>& memo);
std::string canonicalize(const PhysicalExpression& expr);
std::string canonicalize(const PhysicalOutputs& outputs);
std::string expressionHash(const PhysicalOutputs& outputs);
std::string canonicalize(const PhysicalExecutionStage& stage);

}  // namespace ThorImplementation

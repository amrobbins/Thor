#pragma once

#include <optional>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <memory>
#include <set>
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
#include "Utilities/Expression/ExprOp.h"
#include "Utilities/Expression/LogicalExpressionFwd.h"
#include "Utilities/TensorOperations/DeepLearning/UpsamplingKind.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"
#include "Utilities/Expression/CudaKernelSecurity.h"

namespace ThorImplementation {
struct PhysicalExecutionStage;
class CudaKernelExpression;
class Expression;
class ExpressionInternalAccess;
class Outputs;
class RaggedExpression;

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

// Validate ordinary dense broadcasting and return the target dimensions.
// BROADCAST_TO never carries dtype conversion semantics; it only expands the
// logical index domain using standard trailing-axis broadcasting rules.
[[nodiscard]] std::vector<uint64_t> inferBroadcastToOutputDims(
    const std::vector<uint64_t>& input_dims,
    const std::vector<uint64_t>& target_dims);

// An attention node's values (ATTENTION and its gradients): ExprNode::attention, present on those ops and only there.
// X(type, name, default). The node's operands, including the attention_*_node references, stay on ExprNode with every
// other edge of the graph, where the generic walkers find them.
//
// THOR_ATTENTION_OPTION_FIELDS are also AttentionOptions' fields, copied as they are. The rest are set from what the
// builder is given: has_scale / scale from AttentionOptions::attention_scale, use_bias from a bias operand,
// use_ragged_offsets from the operands' row partitions.
#define THOR_ATTENTION_OPTION_FIELDS(X) \
    X(AttentionTensorLayout, q_layout, AttentionTensorLayout::BHSD) \
    X(AttentionTensorLayout, k_layout, AttentionTensorLayout::BHSD) \
    X(AttentionTensorLayout, v_layout, AttentionTensorLayout::BHSD) \
    X(AttentionTensorLayout, o_layout, AttentionTensorLayout::BHSD) \
    X(AttentionMaskKind, mask_kind, AttentionMaskKind::None) \
    X(int64_t, diagonal_left_bound, 0) \
    X(int64_t, diagonal_right_bound, 0) \
    X(bool, use_alibi_mask, false) \
    X(bool, use_padding_mask, false) \
    /* Per-row sequence maxima of a ragged attention's partitioned sides (cuDNN's S on packed [T,H,D] storage; T = */ \
    /* B * S_max is the packed capacity). Zero for a dense side, and for non-ragged attention. */ \
    /* RaggedExpression::scaledDotProductAttention fills them from its operands' max_values_per_row. */ \
    X(uint64_t, ragged_query_max_sequence_length, 0) \
    X(uint64_t, ragged_kv_max_sequence_length, 0) \
    X(bool, use_paged_kv_cache, false) \
    X(int64_t, paged_kv_max_sequence_length, 0) \
    X(float, dropout_probability, 0.0f)

#define THOR_ATTENTION_ATTRIBUTE_FIELDS(X) \
    THOR_ATTENTION_OPTION_FIELDS(X) \
    X(bool, has_scale, false) \
    X(float, scale, 0.0f) \
    X(bool, use_bias, false) \
    X(bool, use_ragged_offsets, false)

// A ROPE node's values: ExprNode::rope, present on ROPE and only there. X(type, name, default). Its two optional
// operands (rope_effective_sequence_length_node, rope_position_ids_node) stay on ExprNode.
//
// THOR_ROPE_OPTION_FIELDS are also RotaryPositionEmbeddingOptions' fields, copied as they are. attention_factor is
// resolved from the options' (optional) one and the scaling kind.
#define THOR_ROPE_OPTION_FIELDS(X) \
    X(uint32_t, sequence_axis, 2) \
    X(uint32_t, head_dim_axis, 3) \
    /* 0: the full head-dimension extent, at stamp / codegen time. */ \
    X(uint64_t, rotary_dim, 0) \
    X(double, base, 10000.0) \
    X(int64_t, position_offset, 0) \
    X(bool, interleaved, false) \
    X(bool, inverse, false) \
    X(RotaryScalingKind, scaling_kind, RotaryScalingKind::None) \
    X(double, scaling_factor, 1.0) \
    X(uint64_t, original_max_position_embeddings, 0) \
    X(double, yarn_beta_fast, 32.0) \
    X(double, yarn_beta_slow, 1.0) \
    X(double, llama3_low_freq_factor, 1.0) \
    X(double, llama3_high_freq_factor, 4.0) \
    X(std::vector<double>, long_rope_short_factors, {}) \
    X(std::vector<double>, long_rope_long_factors, {}) \
    /* Lets the planner rotate a private projection output in place instead of materializing a separate RoPE */ \
    /* output. Off by default: out-of-place RoPE benchmarked faster; set it only when memory pressure matters. */ \
    X(bool, allow_in_place_materialization, false)

#define THOR_ROPE_ATTRIBUTE_FIELDS(X) \
    THOR_ROPE_OPTION_FIELDS(X) \
    X(double, attention_factor, 1.0)

#define THOR_EXPR_ATTRIBUTE_DECLARE_FIELD(type, name, default_value) type name = default_value;
struct AttentionAttributes {
    THOR_ATTENTION_ATTRIBUTE_FIELDS(THOR_EXPR_ATTRIBUTE_DECLARE_FIELD)
    bool operator==(const AttentionAttributes&) const = default;
};
struct RopeAttributes {
    THOR_ROPE_ATTRIBUTE_FIELDS(THOR_EXPR_ATTRIBUTE_DECLARE_FIELD)
    bool operator==(const RopeAttributes&) const = default;
};
struct RotaryPositionEmbeddingOptions {
    THOR_ROPE_OPTION_FIELDS(THOR_EXPR_ATTRIBUTE_DECLARE_FIELD)
    // Unset: 1, or YaRN's / LongRoPE's factor for the scaling (buildRopeSemantics).
    std::optional<double> attention_factor = std::nullopt;
    std::optional<DataType> output_dtype = std::nullopt;
    std::optional<DataType> compute_dtype = std::nullopt;
};
#undef THOR_EXPR_ATTRIBUTE_DECLARE_FIELD

// Every field of ExprNode, in declaration order: X(type, name, default, kind, owner), with kind one of Value,
// NodeReference (names another node of the same expression; UINT32_MAX when unset) and NodeReferenceList, and owner
// the ops that may set the field (ExprNodeFieldOwner, ExprNodeFields.h): Any, or one family such as Attention. On
// any other op the field keeps its default, and validate() refuses a node where it does not. This list is the struct:
// ExprNode declares its members from it, so a field cannot exist without a row. Everything that handles a node's
// fields generically walks the same list (ExprNodeFields.h): the JSON a definition saves (every field, under its name),
// the canonical form that keys compiled kernels and plans (every field that differs from its default), the fused
// stage's deduplication key (every field), and validate()'s reference checks. A new field needs a row here and,
// for a type no field had before, that type's overloads in ExprNodeFields.cpp; nothing else.
//
// Attention's and RoPE's values are one field each, an attribute struct held as a std::optional (attention, rope),
// declared from its own list above: present on its family's ops and only there. A new attention or RoPE value is a
// row in that list. Every node reference stays a row here, so the graph's edges are all on ExprNode.
//
// Comments in the list are /* */: it is one macro.
#define THOR_EXPR_NODE_FIELDS(X) \
    X(uint32_t, lhs, UINT32_MAX, NodeReference, Any) \
    X(uint32_t, rhs, UINT32_MAX, NodeReference, Any) /* unused for unary/scalar ops */ \
    X(uint32_t, aux, UINT32_MAX, NodeReference, Any) /* third input for ternary ops like GEMM */ \
    X(uint32_t, input_slot, UINT32_MAX, Value, Any) \
    /* MIN / MAX: at a tie neither operand takes the gradient (ReLU's, ReLU6's, hard tanh's). Without it a tie splits the */ \
    /* gradient between the two, which keeps compositions such as softplus's max(x, 0) + log1p(exp(-|x|)) exact. */ \
    X(bool, tie_passes_no_gradient, false, Value, MinMax) \
    X(double, scalar_fp, 0.0, Value, Any) \
    /* GEMM: alpha_fp * alpha * op(A) op(B) + beta_fp * beta * op(C). A MATMUL is the unscaled product; a scaled one */ \
    /* is a GEMM (Expression::gemm, the GEMM rewrite). */ \
    X(double, alpha_fp, 1.0, Value, Gemm) \
    X(double, beta_fp, 0.0, Value, Gemm) \
    X(uint32_t, alpha_node, UINT32_MAX, NodeReference, Any) \
    X(uint32_t, beta_node, UINT32_MAX, NodeReference, Any) \
    X(bool, transpose_lhs, false, Value, Matmul) \
    X(bool, transpose_rhs, false, Value, Matmul) \
    X(bool, transpose_aux, false, Value, Matmul) \
    /* TRANSPOSE: a rank-1 operand is taken as the row [1, K] first, so its transpose is [K, 1]. The transpose */ \
    /* push-through rewrite (Expression::transpose) sets it on the operands it moves a transpose onto, which broadcast */ \
    /* as rows against the transposed values; a transpose without it refuses a rank-1 operand. */ \
    X(bool, transpose_vector_as_row, false, Value, Transpose) \
    X(MatmulPackedRowBinding, matmul_packed_row_binding, MatmulPackedRowBinding::None, Value, Matmul) \
    X(uint64_t, matmul_packed_row_capacity, 0, Value, Matmul) \
    /* A packed-row MATMUL by column group (a grouped convolution's GEMMs): `groups` products in one stage, each on its */ \
    /* own column block of the packed-row operands, which stay rank-2 [rows, groups * columns] tensors. An operand that */ \
    /* is not bound to the packed rows is the groups' matrices one after another. With g groups: */ \
    /* RowsA                        out[:, j n ...] = lhs[:, j k ...] x rhs_j       lhs [A, g k], rhs [g k, n], out [A, g n] */ \
    /* RowsA, transpose_rhs         out[:, j k ...] = lhs[:, j n ...] x rhs_j^T     lhs [A, g n], rhs [g k, n], out [A, g k] */ \
    /* RowsAAndRowsB, transpose_lhs out_j = lhs[:, j k ...]^T x rhs[:, j n ...]     lhs [A, g k], rhs [A, g n], out [g k, n] */ \
    /* The second and third are the first's gradients, so autodiff stays within the three (columnGroupMatmulOutputDims). */ \
    X(uint32_t, matmul_column_groups, 1, Value, Matmul) \
    X(ConvolutionSpatial2d, conv_spatial_2d, {}, Value, Convolution) \
    X(ConvolutionSpatial3d, conv_spatial_3d, {}, Value, Convolution) \
    X(uint64_t, conv_groups, 1, Value, Convolution) \
    /* A CONV2D, CONV2D_BACKWARD_DATA or CONV2D_BACKWARD_FILTER that may run block-scaled FP8 (Fp8ConvolutionStage.h): */ \
    /* its stage does where Thor's FP8 GEMMs cover it and are faster than cuDNN when it is stamped. */ \
    X(bool, conv_fp8, false, Value, Convolution) \
    /* A CONV2D whose input's / filter's gradient may (Expression::conv2d's recipe): its VJP sets conv_fp8 on them. */ \
    X(bool, conv_fp8_input_gradient, false, Value, Convolution) \
    X(bool, conv_fp8_filter_gradient, false, Value, Convolution) \
    /* DIRECT_CONV1D and its routes. A dense DIRECT_CONV1D leaves the channel counts 0 (they come from the */ \
    /* operands' dimensions). */ \
    X(ConvolutionSpatial1d, ragged_conv_spatial_1d, {}, Value, DirectConv1d) \
    X(uint64_t, ragged_conv1d_input_channels, 0, Value, DirectConv1d) \
    X(uint64_t, ragged_conv1d_output_channels, 0, Value, DirectConv1d) \
    X(uint64_t, ragged_conv1d_kernel_width, 0, Value, DirectConv1d) \
    X(uint64_t, ragged_conv1d_groups, 1, Value, DirectConv1d) \
    /* DIRECT_CONV1D and DIRECT_CONVND: the epilogue applied to z = the convolution + the bias, in FP32, as the JSON */ \
    /* of an ExpressionDefinition with one input "z" and one output (directConv1dEpilogueJson); empty for none. */ \
    X(std::string, direct_conv1d_epilogue, {}, Value, DirectConvolution) \
    /* DIRECT_CONV1D on ragged values: the node is a fold (DirectConv1dSource.h). Its input is [A, R * C_out], a plane of */ \
    /* C_out channels for each tap (the output of the channel-mixing GEMM), its filter operand is a scalar constant that */ \
    /* is not read, and output[t, c] = epilogue(bias + sum over k of input[t - pre + k * dilation, k * C_out + c]). */ \
    /* ragged_conv1d_input_channels is R * C_out and ragged_conv1d_groups is 1. */ \
    /* On a fold's gradient routes (DIRECT_CONV1D_BACKWARD_X: d input, the unfold; DIRECT_CONV1D_BACKWARD_BIAS) the */ \
    /* input operand is what the epilogue's derivative is taken at, [A, C_out] behind the fold's extent marker: the */ \
    /* fold's output y, or its pre-activation (direct_conv1d_fold_preactivation). The planes are not read. There is no */ \
    /* DIRECT_CONV1D_BACKWARD_FILTER route. */ \
    X(bool, direct_conv1d_fold, false, Value, DirectConv1d) \
    /* A fold's pre-activation z [A, C_out], the sums before the bias and the epilogue, in the fold's output dtype: what */ \
    /* an epilogue's derivative is taken at when its result does not give it (Epilogue::result_derivative is empty). */ \
    /* On a fold's gradient routes: the input operand carries z, not y. */ \
    /* On a fold: its stage also stores z (one more output of the same kernel). Never set by a builder: a forward */ \
    /* equation compiled to retain it sets it, with the node of the forward expression the retained value belongs to. */ \
    /* That node is in another expression, so the field is a Value, not a NodeReference: a renumbering of this */ \
    /* expression leaves it alone. */ \
    /* A DIRECT_CONVND has the two as a fold does (DirectConvNdStage.h): its stage stores the sums beside its output */ \
    /* for the node named, and on its gradient routes beta_node is then those sums and not the forward's result. Not */ \
    /* on one whose value is computed another way (its beta_node): no stage of it runs. */ \
    X(bool, direct_conv1d_fold_preactivation, false, Value, DirectConvolution) \
    X(uint32_t, direct_conv1d_fold_preactivation_node, UINT32_MAX, Value, DirectConvolution) \
    /* A stage-local DIRECT_CONV1D and its DIRECT_CONV1D_BACKWARD_* routes: a ragged channel-mixing convolution whose */ \
    /* packed GEMM and fold were joined into one stage when its plan was compiled (EquationCompiler's */ \
    /* fuseMixConv1dStages; RaggedMixConv1d.h runs it). Never built by a builder and never in an expression that */ \
    /* AutoDiff sees: those hold the MATMUL and the fold. Its operands are x [A, C_in], the filter in the GEMM's layout */ \
    /* [C_in, R * C_out / groups] and the bias; ragged_conv1d_input_channels is 0 (it is x's, known when stamped), and */ \
    /* the pre-activation fields are the fold's. On its routes x, the filter, dY and the bias are where a */ \
    /* convolution's routes have them, and beta_node is what the epilogue's derivative is taken at (the forward's */ \
    /* output, or its pre-activation with direct_conv1d_fold_preactivation). */ \
    X(bool, direct_conv1d_mix, false, Value, DirectConv1d) \
    /* The GEMMs' compute dtype (the MATMUL's that was joined); std::nullopt: the values' own. */ \
    X(std::optional<DataType>, direct_conv1d_mix_gemm_compute_dtype, {}, Value, DirectConv1d) \
    X(cudnnSoftmaxAlgorithm_t, softmax_algorithm, CUDNN_SOFTMAX_ACCURATE, Value, Softmax) \
    X(cudnnSoftmaxMode_t, softmax_mode, CUDNN_SOFTMAX_MODE_CHANNEL, Value, Softmax) \
    \
    /* An attention node's values; its operands (the attention_*_node references below) stay on the node. */ \
    X(std::optional<AttentionAttributes>, attention, std::nullopt, Value, Attention) \
    X(uint32_t, attention_seq_len_q_node, UINT32_MAX, NodeReference, Attention) \
    X(uint32_t, attention_seq_len_kv_node, UINT32_MAX, NodeReference, Attention) \
    X(uint32_t, attention_ragged_offset_q_node, UINT32_MAX, NodeReference, Attention) \
    X(uint32_t, attention_ragged_offset_kv_node, UINT32_MAX, NodeReference, Attention) \
    X(uint32_t, attention_page_table_k_node, UINT32_MAX, NodeReference, Attention) \
    X(uint32_t, attention_page_table_v_node, UINT32_MAX, NodeReference, Attention) \
    X(uint32_t, attention_dropout_seed_node, UINT32_MAX, NodeReference, Attention) \
    X(uint32_t, attention_dropout_offset_node, UINT32_MAX, NodeReference, Attention) \
    /* A block-scaled FP8 MATMUL's operand scales: the UINT8 scales (FP8_BLOCK_SCALES_ALONG_*) of the FP8 copy its */ \
    /* lhs / rhs reads. Set only by the planner's lowering of FP8_QUANTIZE_BLOCKS (Fp8BlockLowering.h), never by an */ \
    /* authored expression; UINT32_MAX on every other matmul. */ \
    X(uint32_t, matmul_block_scales_lhs_node, UINT32_MAX, NodeReference, BlockScaledMatmul) \
    X(uint32_t, matmul_block_scales_rhs_node, UINT32_MAX, NodeReference, BlockScaledMatmul) \
    /* A MATMUL whose lhs / rhs gradient GEMM runs block-scaled FP8 (Expression::fp8BlockMatmul): its VJP quantizes */ \
    /* that GEMM's two operands (the upstream gradient and the other forward operand). */ \
    X(bool, matmul_fp8_lhs_gradient, false, Value, BlockScaledMatmul) \
    X(bool, matmul_fp8_rhs_gradient, false, Value, BlockScaledMatmul) \
    /* The gradient GEMMs the two flags above name run on tensor-scaled FP16 copies (Expression::fp16ScaledMatmul) */ \
    /* instead of block-scaled FP8 ones: the VJP quantizes their operands with quantizeFp16TensorScaled. */ \
    X(bool, matmul_gradients_fp16_scaled, false, Value, BlockScaledMatmul) \
    /* An FP8_QUANTIZE_BLOCKS whose copies were already stored (by the layer that computed its matrix, which a reading */ \
    /* layer asked for them at stamping): the FP8 copy along rows and its UINT8 scales, and the copy down the columns */ \
    /* and its scales, each pair or neither. A matmul that reads the quantization along a stored axis reads the stored */ \
    /* pair, and no store is made for it (Fp8BlockLowering.h). Never differentiated. */ \
    X(uint32_t, fp8_stored_rows_node, UINT32_MAX, NodeReference, Fp8StoredBlocks) \
    X(uint32_t, fp8_stored_rows_scales_node, UINT32_MAX, NodeReference, Fp8StoredBlocks) \
    X(uint32_t, fp8_stored_columns_node, UINT32_MAX, NodeReference, Fp8StoredBlocks) \
    X(uint32_t, fp8_stored_columns_scales_node, UINT32_MAX, NodeReference, Fp8StoredBlocks) \
    /* An FP8_QUANTIZE_BLOCKS (and its routes): the pointwise values that produce its matrix (a GEMM's output, plus a */ \
    /* bias, through an activation) are computed in the store kernel, ahead of the quantization, instead of a fused */ \
    /* stage of their own. Set by markFusableFp8BlockProducersInPlace, which knows the dims: every value of that */ \
    /* pointwise region is the matrix's [rows, columns] or a row of it ([columns] or [1, columns]). */ \
    X(bool, fp8_block_fuse_producer, false, Value, Fp8BlockQuantize) \
    \
    /* A RoPE node's values; its two optional operand references (below) stay on the node. */ \
    X(std::optional<RopeAttributes>, rope, std::nullopt, Value, Rope) \
    /* Optional one-element tensor metadata supplying the logical effective sequence length for */ \
    /* sequence-length-dependent scaling (Dynamic-NTK/LongRoPE). UINT32_MAX means use the */ \
    /* physical sequence-axis extent. This dependency is structural metadata and is not differentiable. */ \
    X(uint32_t, rope_effective_sequence_length_node, UINT32_MAX, NodeReference, Rope) \
    /* Optional rank-1 tensor containing one absolute position per element along the RoPE sequence axis. */ \
    /* This is structural, non-differentiable metadata. When present, it replaces sequence-coordinate + */ \
    /* the position offset for angle generation; RopeAttributes::position_offset must be zero. */ \
    X(uint32_t, rope_position_ids_node, UINT32_MAX, NodeReference, Rope) \
    \
    X(uint64_t, rms_norm_normalized_feature_count, 0, Value, RmsNorm) \
    X(double, rms_norm_epsilon, 1.0e-5, Value, RmsNorm) \
    /* Non-zero only for packed ragged values. This is the number of packed */ \
    /* ragged rows represented by the flattened RMSNorm outer dimension; runtime */ \
    /* execution selects a cached row-capacity bucket from that domain. */ \
    X(uint64_t, rms_norm_packed_row_capacity, 0, Value, RmsNorm) \
    \
    X(uint64_t, layer_norm_normalized_feature_count, 0, Value, LayerNorm) \
    X(double, layer_norm_epsilon, 1.0e-5, Value, LayerNorm) \
    /* Non-zero only for packed ragged values. Like RMSNorm, LayerNorm views */ \
    /* each logical value as one normalization sample across its channel tail and */ \
    /* runtime execution selects a finite row-capacity bucket from this domain. */ \
    X(uint64_t, layer_norm_packed_row_capacity, 0, Value, LayerNorm) \
    \
    X(bool, embedding_has_padding_index, false, Value, Embedding) \
    X(uint64_t, embedding_padding_index, 0, Value, Embedding) \
    \
    X(ScanOp, scan_op, ScanOp::Sum, Value, Scan) \
    X(ScanMode, scan_mode, ScanMode::Exclusive, Value, Scan) \
    X(uint64_t, scan_axis, UINT64_MAX, Value, Scan) /* UINT64_MAX means final axis. */ \
    X(bool, scan_reverse, false, Value, Scan) \
    \
    /* Ragged runtime-extent metadata. RAGGED_VALUEWISE_EXTENT uses rhs as the */ \
    /* physical row-partition carrier. The device payload source is explicit so */ \
    /* fused kernels distinguish full [B+1] offsets from managed [1] active-count */ \
    /* inputs. Explicit segmented stages still use full offsets. */ \
    X(RaggedRuntimeExtentSource, ragged_runtime_extent_source, RaggedRuntimeExtentSource::DEVICE_OFFSETS, Value, Any) \
    /* ragged_runtime_offsets_input_slot is compiler-lowered stage metadata for packed */ \
    /* MATMUL/RMSNORM/LAYERNORM and is UINT32_MAX on ordinary user-authored expression nodes. */ \
    X(uint32_t, ragged_runtime_offsets_input_slot, UINT32_MAX, Value, Any) \
    X(uint64_t, ragged_runtime_batch_size, 0, Value, Any) \
    X(uint64_t, ragged_runtime_max_active_values, 0, Value, Any) \
    X(uint64_t, ragged_runtime_max_values_per_row, 0, Value, Any) \
    X(uint64_t, ragged_runtime_elements_per_value, 1, Value, Any) \
    X(bool, segmented_broadcast_normalize_by_length, false, Value, SegmentedBroadcast) \
    \
    /* For INPUT / RUNTIME_SCALAR nodes only: actual dtype of the bound runtime value. */ \
    X(std::optional<DataType>, input_tensor_dtype, std::nullopt, Value, Input) \
    \
    /* Value semantics for this node. */ \
    X(std::optional<DataType>, output_dtype, std::nullopt, Value, Any) \
    X(std::optional<DataType>, compute_dtype, std::nullopt, Value, Any) \
    X(std::optional<DataType>, backward_output_dtype, std::nullopt, Value, Any) \
    X(std::optional<DataType>, backward_compute_dtype, std::nullopt, Value, Any) \
    \
    /* for shape/reduction nodes only */ \
    X(std::vector<uint64_t>, reduction_axes, {}, Value, Any) \
    X(std::vector<uint64_t>, reshape_dims, {}, Value, Reshape) \
    X(std::vector<uint64_t>, view_dims, {}, Value, StridedView) \
    X(std::vector<uint64_t>, view_strides, {}, Value, StridedView) \
    X(uint64_t, view_element_offset, 0, Value, StridedView) \
    /* TAKE_ALONG_AXIS_BACKWARD: the forward input's length on the gather axis; 0 on every other op. */ \
    X(uint64_t, take_along_axis_source_length, 0, Value, TakeAlongAxisBackward) \
    X(std::vector<uint64_t>, squeeze_axes, {}, Value, Squeeze) \
    X(std::vector<uint64_t>, unsqueeze_axes, {}, Value, Unsqueeze) \
    X(std::vector<uint64_t>, fill_dims, {}, Value, TargetDims) \
    /* BROADCAST_TO target dimensions. Keep this distinct from fill_dims: the */ \
    /* operation preserves input values while changing their logical index domain. */ \
    X(std::vector<uint64_t>, broadcast_dims, {}, Value, BroadcastTo) \
    \
    /* POOL and POOL_BACKWARD (Expression::pool): a maximum's or an average's windows over the spatial axes of */ \
    /* [N, spatial..., C], one entry a spatial axis, outermost first. A window's first position along an axis is */ \
    /* output * stride - padding before; padding after only adds outputs. A POOL_BACKWARD has its forward's, and */ \
    /* the forward input's dims as its fill_dims. */ \
    X(bool, pool_average, false, Value, Pooling) \
    X(std::vector<uint64_t>, pool_window, {}, Value, Pooling) \
    X(std::vector<uint64_t>, pool_stride, {}, Value, Pooling) \
    X(std::vector<uint64_t>, pool_padding_before, {}, Value, Pooling) \
    X(std::vector<uint64_t>, pool_padding_after, {}, Value, Pooling) \
    /* A POOL whose forward was asked to keep each maximum's place beside its output for its backward (a retained */ \
    /* pre-activation of the node, ForwardValueRequirementKind::Preactivation), and the node of the forward */ \
    /* expression they are kept for. Set when the forward is compiled to retain them, as a direct convolution's */ \
    /* direct_conv1d_fold_preactivation is; never by a caller. */ \
    X(bool, pool_keeps_places, false, Value, Pooling) \
    X(uint32_t, pool_places_node, UINT32_MAX, Value, Pooling) \
    \
    /* UPSAMPLE and UPSAMPLE_BACKWARD (Expression::upsample, upsampleTo): linear, else nearest, over the spatial */ \
    /* axes of [N, spatial..., C]. One of the two vectors is given, one entry a spatial axis, outermost first: a */ \
    /* whole factor an axis, or the size it is upsampled to. An UPSAMPLE_BACKWARD has its forward's, and the */ \
    /* forward input's dims as its fill_dims. */ \
    X(bool, upsample_linear, false, Value, Upsampling) \
    X(bool, upsample_align_corners, false, Value, Upsampling) \
    X(std::vector<uint64_t>, upsample_scale, {}, Value, Upsampling) \
    X(std::vector<uint64_t>, upsample_size, {}, Value, Upsampling) \
    \
    /* For CUDA_KERNEL_OUTPUT nodes only. All output nodes for one custom CUDA */ \
    /* kernel application share cuda_kernel_spec_index and differ by */ \
    /* cuda_kernel_output_index. */ \
    X(uint32_t, cuda_kernel_spec_index, UINT32_MAX, Value, CudaKernel) \
    X(uint32_t, cuda_kernel_output_index, UINT32_MAX, Value, CudaKernel) \
    /* EINSUM and EINSUM_BACKWARD (Expression::einsum): the equation as written, and on a backward the forward */ \
    /* operand whose gradient it is. */ \
    X(std::string, einsum_equation, {}, Value, Einsum) \
    X(uint32_t, einsum_operand_index, UINT32_MAX, Value, Einsum) \
    /* The operands of an op that takes a list of them, in order: a custom CUDA kernel's inputs in its declared ABI */ \
    /* order; an EINSUM's operands; an EINSUM_BACKWARD's dOutput, then the forward's operands. */ \
    X(std::vector<uint32_t>, operand_list_nodes, {}, NodeReferenceList, OperandList)

struct ExprNode {
    ExprOp op;
#ifdef THOR_DEBUG
    // Debug-only bookkeeping, not part of a node's meaning: not saved, not in the canonical form or any key.
    ExpressionExecutionProvenance execution_provenance = ExpressionExecutionProvenance::Forward;
#endif
#define THOR_EXPR_NODE_DECLARE_FIELD(type, name, default_value, kind, owner) type name = default_value;
    THOR_EXPR_NODE_FIELDS(THOR_EXPR_NODE_DECLARE_FIELD)
#undef THOR_EXPR_NODE_DECLARE_FIELD
};

// Every field of ExprNode that names another node of the same expression, in this order. An operand list
// (operand_list_nodes: a custom kernel's inputs, an einsum's operands) names nodes too and follows these. LogicalDependencyKind's order is this array's. Not
// direct_conv1d_fold_preactivation_node or pool_places_node: each names a node of the forward expression a retained
// value belongs to.
inline constexpr std::array<uint32_t ExprNode::*, 21> kExprNodeReferenceFields = {{
    &ExprNode::lhs,
    &ExprNode::rhs,
    &ExprNode::aux,
    &ExprNode::alpha_node,
    &ExprNode::beta_node,
    &ExprNode::rope_effective_sequence_length_node,
    &ExprNode::rope_position_ids_node,
    &ExprNode::attention_seq_len_q_node,
    &ExprNode::attention_seq_len_kv_node,
    &ExprNode::attention_ragged_offset_q_node,
    &ExprNode::attention_ragged_offset_kv_node,
    &ExprNode::attention_page_table_k_node,
    &ExprNode::attention_page_table_v_node,
    &ExprNode::attention_dropout_seed_node,
    &ExprNode::attention_dropout_offset_node,
    &ExprNode::matmul_block_scales_lhs_node,
    &ExprNode::matmul_block_scales_rhs_node,
    &ExprNode::fp8_stored_rows_node,
    &ExprNode::fp8_stored_rows_scales_node,
    &ExprNode::fp8_stored_columns_node,
    &ExprNode::fp8_stored_columns_scales_node,
}};

// The array above orders the references (it fixes LogicalDependencyKind's order); THOR_EXPR_NODE_FIELDS says which
// fields are references. They must name the same fields.
namespace expr_node_fields_detail {
#define THOR_EXPR_NODE_REFERENCE_Value(name)
#define THOR_EXPR_NODE_REFERENCE_NodeReferenceList(name)
#define THOR_EXPR_NODE_REFERENCE_NodeReference(name) &ExprNode::name,
#define THOR_EXPR_NODE_REFERENCE_ROW(type, name, default_value, kind, owner) THOR_EXPR_NODE_REFERENCE_##kind(name)
inline constexpr auto kListedReferenceFields =
    std::to_array<uint32_t ExprNode::*>({THOR_EXPR_NODE_FIELDS(THOR_EXPR_NODE_REFERENCE_ROW)});
#undef THOR_EXPR_NODE_REFERENCE_NodeReference
#define THOR_EXPR_NODE_REFERENCE_NodeReference(name) #name,
inline constexpr auto kListedReferenceFieldNames = std::to_array<const char*>({THOR_EXPR_NODE_FIELDS(THOR_EXPR_NODE_REFERENCE_ROW)});
#undef THOR_EXPR_NODE_REFERENCE_ROW
#undef THOR_EXPR_NODE_REFERENCE_NodeReference
#undef THOR_EXPR_NODE_REFERENCE_NodeReferenceList
#undef THOR_EXPR_NODE_REFERENCE_Value

constexpr bool referenceArrayNamesTheListedReferences() {
    if (kListedReferenceFields.size() != kExprNodeReferenceFields.size()) {
        return false;
    }
    for (size_t listed = 0; listed < kListedReferenceFields.size(); ++listed) {
        bool found = false;
        for (size_t ordered = 0; ordered < kExprNodeReferenceFields.size(); ++ordered) {
            found = found || kExprNodeReferenceFields[ordered] == kListedReferenceFields[listed];
        }
        if (!found) {
            return false;
        }
    }
    return true;
}
}  // namespace expr_node_fields_detail

static_assert(expr_node_fields_detail::referenceArrayNamesTheListedReferences(),
              "kExprNodeReferenceFields must name exactly the NodeReference rows of THOR_EXPR_NODE_FIELDS.");

// kExprNodeReferenceFields[i]'s field name, from THOR_EXPR_NODE_FIELDS.
inline constexpr std::array<const char*, kExprNodeReferenceFields.size()> kExprNodeReferenceFieldNames = [] {
    std::array<const char*, kExprNodeReferenceFields.size()> names{};
    for (size_t ordered = 0; ordered < kExprNodeReferenceFields.size(); ++ordered) {
        for (size_t listed = 0; listed < expr_node_fields_detail::kListedReferenceFields.size(); ++listed) {
            if (expr_node_fields_detail::kListedReferenceFields[listed] == kExprNodeReferenceFields[ordered]) {
                names[ordered] = expr_node_fields_detail::kListedReferenceFieldNames[listed];
            }
        }
    }
    return names;
}();

// Calls fn(uint32_t&) on every node reference of node (unset ones included, as UINT32_MAX), for a pass that renumbers
// nodes.
//
// These loops index kExprNodeReferenceFields rather than name a member-pointer loop variable: nvcc's front end rewrites
// such a declaration for the host compiler as `uint32_t (ExprNode::*field)`, which g++ -Werror=parentheses rejects in
// every .cu file that includes this header.
template <typename Fn>
void forEachNodeReference(ExprNode& node, Fn&& fn) {
    for (size_t i = 0; i < kExprNodeReferenceFields.size(); ++i) {
        fn(node.*kExprNodeReferenceFields[i]);
    }
    for (uint32_t& input_node : node.operand_list_nodes) {
        fn(input_node);
    }
}

static_assert(kExprNodeReferenceFields.size() == static_cast<size_t>(LogicalDependencyKind::Count),
              "One dependency kind per node reference field.");

// A node's operands, each with its kind (kExprNodeReferenceFields[kind]): lhs / rhs / aux as the op's arity takes them
// (ExprOpInfo::operands), then every other reference that is set, then a custom kernel's inputs, whose kind is
// LogicalDependencyKind::Count. The logical IR sets lhs / rhs / aux exactly as the arity takes them (validateBasicArity),
// so the arity decides. An arity operand is passed even when unset (UINT32_MAX), for a walk to refuse.
// anyNodeOperandOfKind stops at the first operand pred accepts, in that order.
namespace expr_node_operands_detail {
// Node is ExprNode or const ExprNode; pred gets the operand as a reference of the same constness.
template <typename Node, typename Pred>
bool anyOperand(Node& node, Pred&& pred) {
    const ExprOpInfo* info = findExprOpInfo(node.op);
    const ExprOpOperands arity = info != nullptr ? info->operands : ExprOpOperands::Other;
    const size_t value_operands = arity == ExprOpOperands::Unary    ? 1
                                  : arity == ExprOpOperands::Binary  ? 2
                                  : arity == ExprOpOperands::Ternary ? 3
                                                                     : 0;
    for (size_t i = 0; i < kExprNodeReferenceFields.size(); ++i) {
        auto& operand = node.*kExprNodeReferenceFields[i];
        const bool is_operand = i < 3 ? i < value_operands : operand != UINT32_MAX;
        if (is_operand && pred(operand, static_cast<LogicalDependencyKind>(i))) {
            return true;
        }
    }
    for (auto& operand : node.operand_list_nodes) {
        if (pred(operand, LogicalDependencyKind::Count)) {
            return true;
        }
    }
    return false;
}
}  // namespace expr_node_operands_detail

template <typename Pred>
bool anyNodeOperandOfKind(const ExprNode& node, Pred&& pred) {
    return expr_node_operands_detail::anyOperand(node, [&](uint32_t operand, LogicalDependencyKind kind) { return pred(operand, kind); });
}

// The same operands, each passed as the uint32_t& that holds it, for a pass that renumbers a node's operands (a stage
// builder copying a region, a deduplication) and leaves every other reference as it is.
template <typename Fn>
void forEachNodeOperandSlotOfKind(ExprNode& node, Fn&& fn) {
    expr_node_operands_detail::anyOperand(node, [&](uint32_t& operand, LogicalDependencyKind kind) {
        fn(operand, kind);
        return false;
    });
}

template <typename Fn>
void forEachNodeOperandOfKind(const ExprNode& node, Fn&& fn) {
    anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind kind) {
        fn(operand, kind);
        return false;
    });
}

// The same operands without their kinds, unset ones skipped. A walker that should not follow every operand says where
// it stops (ExprTraversal.h); it does not list the fields it follows.
template <typename Pred>
bool anyNodeOperand(const ExprNode& node, Pred&& pred) {
    return anyNodeOperandOfKind(node, [&](uint32_t operand, LogicalDependencyKind) {
        return operand != UINT32_MAX && pred(operand);
    });
}

template <typename Fn>
void forEachNodeOperand(const ExprNode& node, Fn&& fn) {
    anyNodeOperand(node, [&](uint32_t operand) {
        fn(operand);
        return false;
    });
}

// The node a convolution's value is computed by where it is computed another way (its ExprOperandRole::ForwardValue
// operand, its beta), else UINT32_MAX: of a convolution that runs its own forward, and of every other node (a gradient
// route's beta is the forward's result it reads). A direct N-d convolution's (cuDNN's forward with the kernels'
// backward), the library's rank 3 convolution's (Expression::conv3d's `forward`) and its transposed ones'
// (Expression::conv2dBackwardData's).
inline uint32_t convolutionForwardValueNode(const ExprNode& node) {
    const bool has_one = isDirectConvNdForwardOp(node.op) || node.op == ExprOp::CONV3D || node.op == ExprOp::CONV2D_BACKWARD_DATA ||
                         node.op == ExprOp::CONV3D_BACKWARD_DATA;
    return has_one ? node.beta_node : UINT32_MAX;
}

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
        const bool has_boundary = anyNodeOperand(node, visit);

        visit_state[node_idx] = has_boundary ? 3 : 2;
        return has_boundary;
    };

    return visit(output_node);
}

// Whether any node of expr is one of ops.
inline bool expressionHasAnyOp(const PhysicalExpression& expr, std::initializer_list<ExprOp> ops) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [ops](const ExprNode& node) {
        return std::find(ops.begin(), ops.end(), node.op) != ops.end();
    });
}

// RoPE, logical transpose and take-along-axis read their operands at indices computed from the output's logical
// coordinates, so a fused stage that holds one launches through the specialized-broadcast path with its runtime output
// dims. Not STRIDED_VIEW_BACKWARD: it computes its own view-linear index and launches flat. The emitter's
// expressionHasIndexAwareOps (CudaSourceEmitterInternal.h) is this set plus STRIDED_VIEW_BACKWARD.
inline bool expressionNeedsOutputCoordinates(const PhysicalExpression& expr) {
    return expressionHasAnyOp(expr, {ExprOp::ROPE, ExprOp::TRANSPOSE, ExprOp::TAKE_ALONG_AXIS});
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
    // Outputs the forward plan does not write: they stay outputs of the expression (a training backward is seeded
    // through them, by name), but a stamped forward has no such output. A layer's output whose only reader reads it
    // through the FP8 copies the layer stores (CustomLayer::shareFp8BlockCopiesBeforeCompile). Set at stamping, never
    // saved; a backward retaining the value keeps it as it keeps any retained value.
    std::set<std::string> forward_unwritten_outputs;
    // Outputs::withoutKernelFusion. Saved with the definition, and no part of its hash: it changes no value.
    bool kernel_fusion_opted_out = false;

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
    // expressionHash(outputs): the hash of what the definition saves of its graph. Saved with it, and a load checks it.
    std::string content_hash;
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
    // For a graph Thor generated in this process rather than read from a saved record (CustomLayer's batch
    // generalization): it has no stored content_hash, so the hash is computed, not checked. Everything else is read as
    // deserialize() reads it.
    [[nodiscard]] static ExpressionDefinition fromGeneratedJson(const nlohmann::json& j);
    void validate() const;

   private:
    [[nodiscard]] static ExpressionDefinition deserializeGraph(const nlohmann::json& j,
                                                             bool allow_unsafe_loaded_cuda_source,
                                                             const std::string& trusted_ed25519_public_key,
                                                             const std::string& trusted_source_decryption_key,
                                                             bool check_stored_hash);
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

    // The same outputs, opted out of fusing: the kernels Thor emits for them, and for their gradients, are never made one
    // with another layer's (NetworkKernelFusion), however well they would fit. The operations of these outputs are fused
    // with each other as always. Every emitted expression has opted in unless it says this; the switch for a whole network
    // is Network::setKernelFusionEnabled.
    [[nodiscard]] Outputs withoutKernelFusion() const;

    // Every named root of `parts`, in order, as one Outputs: lowered and compiled together, so outputs of the same
    // shape come out of one kernel. Each output keeps its materialization contract. The parts must be ordinary (not
    // conditional) and their output names distinct. Opted out of fusing where any part is.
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

    bool kernel_fusion_opted_out = false;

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

#define THOR_EXPR_ATTRIBUTE_DECLARE_FIELD(type, name, default_value) type name = default_value;
struct StoredFp8Blocks;

struct AttentionOptions {
    THOR_ATTENTION_OPTION_FIELDS(THOR_EXPR_ATTRIBUTE_DECLARE_FIELD)
    // Unset: cuDNN's default, 1 / sqrt(head dim).
    std::optional<float> attention_scale = std::nullopt;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> output_dtype = std::nullopt;
};
#undef THOR_EXPR_ATTRIBUTE_DECLARE_FIELD

class Expression {
   public:
    [[nodiscard]] static Stream& getNextHelperStream(uint32_t gpu_num);

    [[nodiscard]] Expression(double value);

    [[nodiscard]] std::set<std::string> getInputNames() const;

    [[nodiscard]] static Outputs outputs(const std::vector<std::pair<std::string, Expression>>& named_exprs);
    [[nodiscard]] static Outputs outputs(std::initializer_list<std::pair<std::string, Expression>> named_exprs);

    // gradient_dtype: the dtype this input's gradient (`<name>_grad`) is computed and stored in, where it is not the
    // input's own: the GEMM that computes a weight's gradient writes it directly (a block-scaled FP8 weight-gradient
    // GEMM writes FP32 for BF16 weights at the cost of a BF16 output), and the optimizer's update reads it.
    [[nodiscard]] static Expression input(const std::string& name,
                                          std::optional<DataType> compute_dtype = std::nullopt,
                                          std::optional<DataType> output_dtype = std::nullopt,
                                          std::optional<DataType> gradient_dtype = std::nullopt);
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
    // This value in the forward; in the backward its gradient is the incoming gradient times `scale`. The scale is a
    // scalar (a constant, a runtime scalar or a tensor runtime scalar) and gets no gradient. A scale of -1 reverses the
    // gradient (a gradient reversal layer); 0 stops it; 1 is this value unchanged.
    [[nodiscard]] Expression scaleGradient(const Expression& scale) const;
    [[nodiscard]] Expression scaleGradient(double scale) const;
    // This matrix ([rows, columns]) as FP8 by blocks of 32, each with its own power-of-2 scale (UE8M0; Blackwell's
    // native block-scaled format), for a block-scaled FP8 GEMM to read: only Expression::matmul takes it, as either
    // operand, and both of a matmul's operands are quantized alike. The scales travel with the tensor, unseen. Which
    // copies are stored (blocks along the rows, down the columns, or both) is the planner's choice, from the matmuls
    // that read it; one kernel writes them. element_dtype is FP8_E4M3 (the default) or FP8_E5M2, not both E5M2 in one
    // matmul. Its gradient is the incoming gradient itself (straight through), and the backward GEMMs of a quantized
    // matmul read the matrices it quantized (a backward in their dtype).
    [[nodiscard]] Expression quantizeFp8Blocks(DataType element_dtype = DataType::FP8_E4M3) const;
    // The same quantization, with copies of it already stored (by the layer that computed this matrix, at the reading
    // layer's request): a matmul that reads it along a stored axis reads the stored copy and its scales, and no store is
    // made for that axis. An axis not stored is quantized here from this matrix, as above.
    [[nodiscard]] Expression quantizeFp8Blocks(DataType element_dtype, const StoredFp8Blocks& stored) const;
    // This matrix ([rows, columns]) as FP16 under one power-of-2 scale for the whole tensor (Fp16TensorScale.h), for an
    // FP16 GEMM to read: FP16's range moved to where the tensor's values are, so a GEMM on FP16 tensor cores keeps what
    // TF32 would. Only Expression::matmul takes it, as either operand; the other operand is quantized alike (a tensor
    // stored as FP16 is read as it is). The scale is delayed: each write stores under the exponent its previous write's
    // largest magnitude gave, and the first under its own (the store runs twice, once). It travels with the copy, unseen;
    // the GEMM folds both operands' scales into its alpha. One copy serves every GEMM that reads the matrix, whichever
    // way its K runs. Its gradient is the incoming gradient itself (straight through). Any GPU.
    [[nodiscard]] Expression quantizeFp16TensorScaled() const;
    // One of this matrix's block-scaled FP8 copies, or its scales: its blocks of 32 along its rows (32 columns of a row
    // share a scale) or down its columns (32 rows of a column). What a layer outputs where a reading layer asked for
    // its input quantized (StoredFp8Blocks on the reader's side). The copies and scales of one matrix are written by
    // one kernel, which also computes the matrix where its producer is pointwise. Not differentiable.
    [[nodiscard]] Expression fp8BlockCopy(bool along_rows, DataType element_dtype = DataType::FP8_E4M3) const;
    // With the element dtype FP16: the tensor-scaled FP16 copy of this matrix (quantizeFp16TensorScaled) and its scale
    // (UINT32), along_rows true.
    [[nodiscard]] Expression fp8BlockScales(bool along_rows, DataType element_dtype = DataType::FP8_E4M3) const;

    // Which of a matmul's three GEMMs run block-scaled FP8 (E4M3, quantizeFp8Blocks): the forward lhs x rhs, the lhs
    // gradient (upstream gradient x rhs) and the rhs gradient (lhs x upstream gradient). The others run in the operands'
    // own dtype. For a layer y = x W: forward, input gradient (dX) and weight gradient (dW).
    struct Fp8MatmulRecipe {
        bool forward = true;
        bool lhs_gradient = true;
        bool rhs_gradient = true;
    };
    // The same three GEMMs, for fp16ScaledMatmul: which run on tensor-scaled FP16 copies (quantizeFp16TensorScaled).
    using Fp16MatmulRecipe = Fp8MatmulRecipe;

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
    // Max or average pooling of a channels-last tensor [N, spatial..., C] over its 1 to 3 spatial axes, on Thor's
    // kernels (Utilities/TensorOperations/DeepLearning/PoolingKernels.h). `window` and `stride` have one entry a
    // spatial axis, outermost first; so have the paddings, where they are given (none: 0). A window's first position
    // along an axis is output * stride - padding_before, and an axis has the outputs whose windows fit in its padded
    // input. Positions outside the input are not part of a window: a maximum is of the positions inside, and an
    // average divides by how many are inside. Of equal maxima the first in row order takes the gradient. The result
    // has the input's dtype unless one is set. FP32, FP16 and BF16. An average whose windows tile the input, or is of the
    // whole of each axis, is a mean on the reducer, and its gradient a broadcast (GeneralFormLowering.h).
    [[nodiscard]] Expression maxPool(const std::vector<uint64_t>& window,
                                     const std::vector<uint64_t>& stride,
                                     const std::vector<uint64_t>& padding_before = {},
                                     const std::vector<uint64_t>& padding_after = {}) const;
    [[nodiscard]] Expression averagePool(const std::vector<uint64_t>& window,
                                         const std::vector<uint64_t>& stride,
                                         const std::vector<uint64_t>& padding_before = {},
                                         const std::vector<uint64_t>& padding_after = {}) const;
    // Upsampling of a channels-last tensor [N, spatial..., C] over its 1 to 3 spatial axes: by a whole factor an axis
    // (`scale`), or to a size (`size`, any, an axis shorter than the input's too). One entry a spatial axis, outermost
    // first. Along an axis of `in` positions and `out` outputs, output o is
    //   Nearest  the input at floor(o * in / out)
    //   Linear   between the two inputs around coordinate max(0, (o + 0.5) * in / out - 0.5), by how near each is; with
    //            align_corners the coordinate is o * (in - 1) / (out - 1), so that the first and last positions of
    //            input and output are one. Bilinear over two axes, trilinear over three.
    // The result has the input's dtype unless one is set. FP32, FP16 and BF16 on Thor's kernels
    // (Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h). A nearest one whose output is a whole multiple of
    // its input is a broadcast: it fuses with what reads it, and its gradient is a sum (GeneralFormLowering.h).
    [[nodiscard]] Expression upsample(const std::vector<uint64_t>& scale,
                                      UpsamplingKind kind = UpsamplingKind::Nearest,
                                      bool align_corners = false) const;
    [[nodiscard]] Expression upsampleTo(const std::vector<uint64_t>& size,
                                        UpsamplingKind kind = UpsamplingKind::Nearest,
                                        bool align_corners = false) const;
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
    // expression ops where available (tanhf, log1pf, expm1f, and Thor's own normcdf and sigmoid in thor/Math.h).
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
    // x where x > 0, else negative_slope * x. Its gradient is 1 above 0 and negative_slope at and below it: with a slope of
    // 0 it is relu()'s, at 0 as well.
    [[nodiscard]] Expression leakyRelu(double negative_slope = 0.01) const;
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
    // lhs x rhs with the GEMMs the recipe names in block-scaled FP8: the forward reads lhs and rhs quantized
    // (quantizeFp8Blocks), and the VJP quantizes the operands of the gradient GEMMs it names. Each matrix's columns are a
    // multiple of 16 (Fp8BlockStore and cuBLASLt's rule), checked when the GEMMs are planned and stamped.
    // packed_row_capacity: lhs is packed ragged rows (withRaggedRuntimeExtent), as matmul's: a packed-row GEMM over the
    // rows of a bucket. Its operands' copies are stored over that bucket's rows (Fp8BlockLowering.h).
    [[nodiscard]] static Expression fp8BlockMatmul(const Expression& lhs,
                                                   const Expression& rhs,
                                                   bool transpose_lhs,
                                                   bool transpose_rhs,
                                                   Fp8MatmulRecipe recipe,
                                                   std::optional<DataType> output_dtype = std::nullopt,
                                                   std::optional<uint64_t> packed_row_capacity = std::nullopt);
    // lhs x rhs with the GEMMs the recipe names on tensor-scaled FP16 copies of their operands (quantizeFp16TensorScaled):
    // the forward reads lhs and rhs quantized, and the VJP quantizes the operands of the gradient GEMMs it names. The
    // operands are meant to be FP32 (a copy made from BF16 has BF16's bits, one from FP16 nothing new). Where the forward
    // is quantized and output_dtype is not given, the output is FP32.
    [[nodiscard]] static Expression fp16ScaledMatmul(const Expression& lhs,
                                                     const Expression& rhs,
                                                     bool transpose_lhs,
                                                     bool transpose_rhs,
                                                     Fp16MatmulRecipe recipe,
                                                     std::optional<DataType> output_dtype = std::nullopt);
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

    // input: [rows, hidden]. scale and bias: [hidden], or [samples, hidden], each row of them for the next rows / samples rows.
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

    // An einsum over the operands, as the Einsum layer computes it: its equation has no implicit batch axis (the
    // operands' own axes, all of them). It runs as a stage of its own, the einsum plan the layer runs (planned when the
    // shapes are known), so nothing fuses across it; its gradient is the layer's backward, a stage per operand.
    // Operands are FP32, FP16 or BF16, promoted to one dtype (the stage converts the others); the result is that dtype
    // unless output_dtype says otherwise. compute_dtype: FP32 (its GEMMs and sums accumulate in FP32), the only one.
    [[nodiscard]] static Expression einsum(const std::string& equation,
                                           const std::vector<Expression>& operands,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt);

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
    [[nodiscard]] static Expression scaledDotProductAttentionPagedKv(const Expression& q,
                                                                     const Expression& k,
                                                                     const Expression& v,
                                                                     const Expression& q_seq_len,
                                                                     const Expression& kv_seq_len,
                                                                     const Expression& page_table_k,
                                                                     const Expression& page_table_v,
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

    // A cuDNN convolution along a sequence, channels last: input [N, W, C], filter [K, R, C / groups], output
    // [N, W_out, K]. It is the conv2d of [N, W, 1, C] (reshapes of the same storage).
    [[nodiscard]] static Expression conv1d(const Expression& input,
                                           const Expression& filter,
                                           ConvolutionSpatial1d spatial = {},
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           uint64_t groups = 1);
    // Thor's direct convolution (DIRECT_CONV1D) on dense rows, channels last: depthwise, at stride 1 with a padding that
    // keeps the width (causal or same) or, up to 32 taps, at any stride that shares no factor with the dilation and any
    // padding of at most the filter's reach (DirectConv1d::denseDepthwiseCovers). x [N, W, C], filter
    // [C, kernel_width, 1], groups = C, an optional bias [C], then
    // `epilogue`, a pointwise expression of the single input "z" (z = convolution + bias, FP32) that runs in the same
    // kernel; std::nullopt for none. Accumulates in FP32. Other dense convolutions are conv1d's.
    [[nodiscard]] static Expression directConv1d(const Expression& input,
                                                 const Expression& filter,
                                                 const std::optional<Expression>& bias,
                                                 uint64_t kernel_width,
                                                 ConvolutionSpatial1d spatial = {},
                                                 uint64_t groups = 1,
                                                 const std::optional<Expression>& epilogue = std::nullopt,
                                                 std::optional<DataType> output_dtype = std::nullopt);
    // Thor's direct convolution of rank 2 and 3 (DIRECT_CONVND; rank 1 is directConvNd1d, below) on dense rows,
    // channels last: x [N, H, W, C] or [N, D, H, W, C], filter [K, taps..., C / groups] (depthwise: [C, taps..., 1], groups = C), an optional bias [K],
    // then `epilogue` as directConv1d takes it (a pointwise expression of "z" = convolution + bias, in the same
    // kernel). Groups of up to 16 input channels; any stride, dilation and padding with at most the filter's reach of
    // zeros before a row (DirectConvNd::validate). Accumulates in FP32. Its gradients are DIRECT_CONVND_BACKWARD_*,
    // one stage (the input's: groups of up to 16 output channels too, at any stride). Other convolutions are conv2d's
    // and conv3d's.
    // `forward`: the convolution's value computed another way, for a convolution whose forward is the faster on
    // another engine and whose gradients are the faster on these kernels: an expression of the same x, filter and bias
    // that is this convolution with its bias and epilogue (cuDNN's: conv2d or conv3d, + the bias, the activation), of
    // the same dims and output dtype. The node's value is then that expression's and no direct kernel runs forward
    // (the plan's forward is that expression's stages and nothing more); the node's gradients are still its own, one
    // DIRECT_CONVND_BACKWARD_* stage that reads x, the filter, the bias, dY and, where it takes the epilogue's
    // derivative there (directConvNdBackwardReadsResult), this value. No gradient goes into `forward`. That the two
    // are the same function is the caller's to see to: nothing checks it but the output dtype, when the plan is made.
    [[nodiscard]] static Expression directConv2d(const Expression& input,
                                                 const Expression& filter,
                                                 const std::optional<Expression>& bias,
                                                 ConvolutionSpatial2d spatial,
                                                 uint64_t groups,
                                                 const std::optional<Expression>& epilogue = std::nullopt,
                                                 std::optional<DataType> output_dtype = std::nullopt,
                                                 const std::optional<Expression>& forward = std::nullopt);
    [[nodiscard]] static Expression directConv3d(const Expression& input,
                                                 const Expression& filter,
                                                 const std::optional<Expression>& bias,
                                                 ConvolutionSpatial3d spatial,
                                                 uint64_t groups,
                                                 const std::optional<Expression>& epilogue = std::nullopt,
                                                 std::optional<DataType> output_dtype = std::nullopt,
                                                 const std::optional<Expression>& forward = std::nullopt);
    // The same convolution (DIRECT_CONVND) of rank 1: x [N, W, C], filter [K, R, C / groups], y [N, W_out, K], with
    // directConv2d's groups, epilogue and `forward`. It runs on the rank-2 kernels as a last axis of one position
    // (DirectConvNdStage.h). Not directConv1d's node (DIRECT_CONV1D), whose kernels are depthwise and take ragged rows:
    // this one is for a dense convolution along a sequence with groups of several channels.
    [[nodiscard]] static Expression directConvNd1d(const Expression& input,
                                                   const Expression& filter,
                                                   const std::optional<Expression>& bias,
                                                   ConvolutionSpatial1d spatial,
                                                   uint64_t groups,
                                                   const std::optional<Expression>& epilogue = std::nullopt,
                                                   std::optional<DataType> output_dtype = std::nullopt,
                                                   const std::optional<Expression>& forward = std::nullopt);
    // cuDNN convolutions (cross-correlation), channels-last: input [N, spatial..., C], filter [K, taps..., C / groups],
    // output [N, spatial_out..., K]; conv2d's spatial is (H, W), conv3d's (D, H, W).
    [[nodiscard]] static Expression conv2d(const Expression& input,
                                           const Expression& filter,
                                           ConvolutionSpatial2d spatial,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           uint64_t groups = 1);
    // conv2d where the passes the recipe names may run block-scaled FP8 (E4M3): the forward, the input's gradient (lhs)
    // and the filter's (rhs). Each does where Thor's FP8 GEMMs cover it (one group, channels in 16s, a GPU of compute
    // capability 10; stride 1 with "same" padding, or for the forward and the filter's gradient other strides and paddings:
    // fp8ConvolutionSpec) and are the faster when it is stamped; else it is conv2d's. The value and the
    // gradients are the same but for FP8's rounding (Fp8ConvolutionStage.h).
    [[nodiscard]] static Expression fp8Conv2d(const Expression& input,
                                              const Expression& filter,
                                              ConvolutionSpatial2d spatial,
                                              std::optional<DataType> compute_dtype,
                                              std::optional<DataType> output_dtype,
                                              uint64_t groups,
                                              Fp8MatmulRecipe recipe);
    // `forward`: the convolution's value computed another way, where it is (the node's ForwardValue operand, as a
    // direct convolution's): an expression of the same inputs giving the same values, dims and stored dtype, which the
    // plan runs in the convolution's place. The gradients stay this convolution's own, of `input` and `filter`; nothing
    // is differentiated through `forward`. Convolution3d passes the forward as a backward-data pass
    // (conv3dBackwardData below) where that is the faster.
    [[nodiscard]] static Expression conv3d(const Expression& input,
                                           const Expression& filter,
                                           ConvolutionSpatial3d spatial,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt,
                                           uint64_t groups = 1,
                                           const std::optional<Expression>& forward = std::nullopt);
    // The gradient of a rank 3 convolution's input as a value of its own: for a convolution of a [N, D, H, W, C] input
    // with `filter` [K, T, R, S, C / groups], grad_output [N, D', H', W', K] gives [N, D, H, W, C] (the input's extents
    // from the output's, the filter's and `spatial`, as autodiff's node has them where no input is at hand). It is the
    // node autodiff builds for a convolution's input gradient, here as an expression's own: a convolution's forward at
    // stride 1 is one of these on another filter (ForwardAsBackwardDataFilter.h), and it is the transposed convolution
    // of `grad_output`: K channels in, C out, each axis (extent - 1) * stride - pre - post + dilation * (taps - 1) + 1
    // long. Its own gradients: its operand's is the convolution of the output's gradient with `filter`, and the
    // filter's is that convolution's filter gradient with the output's gradient as its input.
    // `output_dims` ([N, D, H, W, C]; the other ranks' likewise) gives the result's shape where it is not that one: a
    // strided convolution maps `stride` input extents to the same output extent, and a transposed convolution with
    // output padding is the longer of them (rows the convolution's windows never reach are zero).
    // `forward`: the value computed another way, as conv3d's; what reads the value reads that expression, fused with it where it is
    // pointwise. ConvolutionTransposeNd passes a GEMM and a permutation where that is the faster.
    [[nodiscard]] static Expression conv3dBackwardData(const Expression& filter,
                                                       const Expression& grad_output,
                                                       ConvolutionSpatial3d spatial,
                                                       std::optional<DataType> compute_dtype = std::nullopt,
                                                       std::optional<DataType> output_dtype = std::nullopt,
                                                       uint64_t groups = 1,
                                                       const std::vector<uint64_t>& output_dims = {},
                                                       const std::optional<Expression>& forward = std::nullopt);
    // The same at rank 2: `filter` [K, R, S, C / groups], grad_output [N, H', W', K], giving [N, H, W, C].
    [[nodiscard]] static Expression conv2dBackwardData(const Expression& filter,
                                                       const Expression& grad_output,
                                                       ConvolutionSpatial2d spatial,
                                                       std::optional<DataType> compute_dtype = std::nullopt,
                                                       std::optional<DataType> output_dtype = std::nullopt,
                                                       uint64_t groups = 1,
                                                       const std::vector<uint64_t>& output_dims = {},
                                                       const std::optional<Expression>& forward = std::nullopt);
    // And along a sequence: `filter` [K, R, C / groups], grad_output [N, W', K], giving [N, W, C]. It is the rank 2 one
    // of [N, W', 1, K], as conv1d is conv2d's.
    [[nodiscard]] static Expression conv1dBackwardData(const Expression& filter,
                                                       const Expression& grad_output,
                                                       ConvolutionSpatial1d spatial = {},
                                                       std::optional<DataType> compute_dtype = std::nullopt,
                                                       std::optional<DataType> output_dtype = std::nullopt,
                                                       uint64_t groups = 1,
                                                       const std::vector<uint64_t>& output_dims = {},
                                                       const std::optional<Expression>& forward = std::nullopt);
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
    // binaryOp, of a node whose value may be computed another way (convolutionForwardValueNode).
    [[nodiscard]] static Expression convolutionOp(const Expression& lhs, const Expression& rhs, const std::optional<Expression>& forward, ExprNode semantics);
    [[nodiscard]] Expression boundedWithoutGradientAt(ExprOp op, double bound) const;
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
    // directConv2d's, directConv3d's and directConvNd1d's node: the geometry of rank 3, a rank-2 convolution's depth
    // entries the defaults and a rank-1 convolution's height entries too.
    [[nodiscard]] static Expression directConvNd(const Expression& input,
                                                 const Expression& filter,
                                                 const std::optional<Expression>& bias,
                                                 const ConvolutionSpatial3d& spatial,
                                                 uint64_t groups,
                                                 const std::optional<Expression>& epilogue,
                                                 std::optional<DataType> output_dtype,
                                                 const std::optional<Expression>& forward,
                                                 const char* name);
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
                                                                  AttentionOptions options);

    friend class CudaKernelExpression;
};

// The FP8 copies of a matrix stored before a quantizeFp8Blocks reads it (Expression::quantizeFp8Blocks): along rows, down
// columns, or both, each an FP8 copy with its UINT8 scales (Expression::fp8BlockCopy / fp8BlockScales of the same
// matrix, in the layer that computed it).
struct StoredFp8Blocks {
    std::optional<Expression> along_rows;
    std::optional<Expression> along_rows_scales;
    std::optional<Expression> along_columns;
    std::optional<Expression> along_columns_scales;
};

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

std::string opName(ExprOp op);
// The canonical form: equal text for graphs whose nodes have the same op and fields and the same structure (a
// commutative op's operands in either order). Each distinct subgraph is written once and referenced by number, so the
// text grows with the number of distinct nodes, not with the number of paths through shared ones. It compares graphs
// within a process (LayerEpilogue); it is not saved, and compiled kernels are keyed by their emitted source instead.
std::string canonicalize(const PhysicalExpression& expr);
std::string canonicalize(const PhysicalOutputs& outputs);
// The content hash of a definition of outputs (ExpressionDefinition::content_hash).
std::string expressionHash(const PhysicalOutputs& outputs);

}  // namespace ThorImplementation

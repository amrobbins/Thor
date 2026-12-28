#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ThorImplementation {

// Serialized by name (exprOpExternalName), never by value, so ops may be added or ordered anywhere.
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
    SIGMOID,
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
    // Internal ragged softmax exact-prefix backward boundary.
    RAGGED_SOFTMAX_BACKWARD,
    // LayerNorm VJP routes.
    LAYERNORM_BACKWARD_X,
    LAYERNORM_BACKWARD_SCALE,
    LAYERNORM_BACKWARD_BIAS,
    // Elementwise (value, seed): the FP32 value rounded as an accumulating store into the target dtype is, given back
    // as the FP32 value of the result (exact in the target): stochastically (up or down in magnitude with the
    // probability of the bits dropped, the random bits a hash of the value's bits and the seed's) where Thor's
    // stochastic-rounding setting says so for the target, to nearest otherwise. See StochasticRound.h.
    STOCHASTIC_ROUND_BF16,
    STOCHASTIC_ROUND_FP16,
    STOCHASTIC_ROUND_FP8_E4M3,
    STOCHASTIC_ROUND_FP8_E5M2,
    // Thor's direct convolution for few input channels per group (DirectConv1d.h): one launch, the bias and the epilogue
    // fused. lhs: dense x [N, C_in, W], or packed ragged values [A, C_in] through a direct RAGGED_VALUEWISE_EXTENT over
    // device offsets (stride 1; the output keeps the rows). rhs: the filter [C_out, C_in / groups, R]. aux: the bias
    // [C_out], or SCALAR_FP 0 for none. Geometry in ragged_conv_spatial_1d and ragged_conv1d_*, ragged capacities in
    // ragged_runtime_* (0 for dense), the epilogue in direct_conv1d_epilogue.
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
    // is the same op applied to the incoming gradient. Computed in FP32.
    DROPOUT,
    // TAKE_ALONG_AXIS's gradient with respect to its input (binary): lhs is the incoming gradient, in the indices' dims;
    // rhs is the forward's indices (UINT32 or UINT64). The axis is in reduction_axes, as on the forward, and the
    // input's length on that axis in take_along_axis_source_length. The result has the indices' dims with that axis
    // replaced by the length: element k of a fiber is the sum, in index order, of the gradients whose index is k, and
    // 0 where no index is k; an out-of-range index (which reads 0 in the forward) contributes nothing. Its own stage.
    TAKE_ALONG_AXIS_BACKWARD,
    // Thor's direct depthwise convolution of rank 2 or 3 on dense rows, channels last (DirectConvNd.h): one launch, the
    // bias and the epilogue fused. lhs: x [N, spatial..., C], the rank its own (4 dims: rank 2; 5: rank 3). rhs: the
    // filter [C, taps..., 1]. aux: the bias [C], or SCALAR_FP 0 for none. Geometry in conv_spatial_3d (at rank 2 its
    // depth entries are the defaults), conv_groups = C, the epilogue in direct_conv1d_epilogue. A family of its own
    // beside DIRECT_CONV1D, whose node also carries the ragged kernels, the fold and the mixing convolution.
    DIRECT_CONVND,
    // Its gradients, one route each, run together by one stage: dX, dW and dBias. lhs, rhs: the forward's x and
    // filter; aux: dY (the forward output's dtype); alpha_node: the forward's bias (or its SCALAR_FP). The forward's
    // geometry and epilogue are copied; the pre-activation is recomputed from x.
    DIRECT_CONVND_BACKWARD_X,
    DIRECT_CONVND_BACKWARD_FILTER,
    DIRECT_CONVND_BACKWARD_BIAS,
    // Elementwise (value, scale): the value itself in the forward; its gradient is the incoming gradient times the
    // scale (Expression::scaleGradient). The scale is a scalar (a constant, a runtime scalar or a tensor runtime
    // scalar) and is never differentiated. A scale of -1 is a gradient reversal; 0 stops the gradient.
    SCALE_GRADIENT,
    // x as FP8 stored by blocks of 32 with a UE8M0 scale each (Expression::quantizeFp8Blocks): what a block-scaled
    // FP8 GEMM reads. The node's output_dtype is the element type (FP8_E4M3 or FP8_E5M2); its scales travel with it,
    // unseen. Only a MATMUL reads it: the planner lowers it (Fp8BlockLowering.h) to the routes below, the copies and
    // scales each reading GEMM needs, and gives the GEMM the scales.
    // With the element type FP16 it is the tensor-wide quantization for FP16 GEMMs (Expression::quantizeFp16TensorScaled,
    // Fp16TensorScale.h; the tests for it are in Fp16TensorRoutes.h): one power-of-2 scale for the whole tensor. It
    // travels the same way: the same lowering, to one copy (FP8_BLOCKS_ALONG_ROWS of element type FP16, whichever way a
    // GEMM's K runs) and that copy's scale (FP8_BLOCK_SCALES_ALONG_ROWS of UINT32, a Fp16TensorScale::Scale), written by
    // the FP16 tensor store. The names are the FP8 path's, which it shares.
    FP8_QUANTIZE_BLOCKS,
    // The routes of one quantized tensor (lhs: the tensor quantized), one Fp8BlockStore stage writing them all: the
    // FP8 copy whose blocks run along its rows (32 columns of a row share a scale), that copy's UINT8 scales in
    // cuBLASLt's tiles, and the same down its columns (32 rows of a column share a scale).
    FP8_BLOCKS_ALONG_ROWS,
    FP8_BLOCK_SCALES_ALONG_ROWS,
    FP8_BLOCKS_ALONG_COLUMNS,
    FP8_BLOCK_SCALES_ALONG_COLUMNS,
    // Expression::einsum: its operands in operand_list_nodes, its equation in einsum_equation. Its own stage
    // (EinsumStage.h) runs the einsum the Einsum layer runs (Einsum::stampResolvedEquation), so nothing fuses across it.
    EINSUM,
    // An EINSUM operand's gradient (einsum_operand_index): operand_list_nodes holds dOutput, then the forward's operands.
    // Its stage runs the Einsum layer's backward for that operand (StampedEinsumOperandBackward).
    EINSUM_BACKWARD,
    // Max or average pooling over one to three spatial axes of a channels-last tensor [N, spatial..., C]
    // (Expression::pool; Thor's kernels, Utilities/TensorOperations/DeepLearning/PoolingKernels.h). Its own stage.
    POOL,
    // A POOL's gradient for its input: lhs the output's gradient, alpha what tells a maximum's place (kPoolBackwardRoles).
    POOL_BACKWARD,
    // Nearest or linear upsampling over one to three spatial axes of a channels-last tensor [N, spatial..., C]
    // (Expression::upsample; Thor's kernels, Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h). Its own stage,
    // but for one that only repeats its input, which a compile that knows the dims makes a broadcast
    // (GeneralFormLowering.h).
    UPSAMPLE,
    // An UPSAMPLE's gradient for its input: lhs the output's gradient.
    UPSAMPLE_BACKWARD,
};

// ---- What each op is: one row per op, in enum order.
//
// The three names are observable (canonical forms and cache keys, the JSON form, fused-kernel tags), so each is kept as
// it was written, not derived from another. Appending an op: list it in isExprOp and isPointwiseOp below and handle it in
// the exhaustive per-op switches (-Wswitch fails the build otherwise), and the static_asserts then require its row. Give
// it a graph in ExprOpCatalogTest's catalogCase too: its tests fail by name until it has one, and then hold the op's
// roles, VJP rule, forward link, stages and kernel source to one another.

// How many operands (lhs, rhs, aux) an op reads: Expression::isLeafOp, isUnaryOp, isBinaryOp, isTernaryOp. Other: a
// CUDA kernel's output, whose inputs are the kernel's.
enum class ExprOpOperands : uint8_t { Leaf, Unary, Binary, Ternary, Other };

// What an operand is to the op that reads it. A pass that treats an op's operands differently by what they are asks
// exprOperandRole (ExprTraversal.h) rather than listing ops: autodiff differentiates through Value operands only, dtype
// resolution takes its dtypes from Value operands only, and so on. lhs / rhs / aux / alpha / beta take their role from the op's row
// below; the family references (matmul's epilogue aux, RoPE's and attention's references, a custom kernel's inputs)
// have one role each, by kind.
enum class ExprOperandRole : uint8_t {
    // The op does not read this operand.
    None,
    // A value the result is computed from. Autodiff follows it; the op's rule gives the derivative, which may be zero
    // (a comparison, an argmax). It takes part in the op's dtype (input dtype, compute requirement). Includes
    // attention's bias and its backward's dO.
    Value,
    // A scalar multiplier of the result: GEMM's dynamic alpha / beta. Differentiable like a Value, but
    // applied in the epilogue in its own dtype, so it takes no part in the op's dtype.
    Scale,
    // Integer positions into another operand: take-along-axis and embedding indices, RoPE position ids.
    Index,
    // Selects or seeds the computation and is never differentiated: WHERE's condition, the seed and sequence of
    // dropout and stochastic rounding, attention's dropout seed and offset.
    Control,
    // Describes the data's layout: row-partition offsets, a ragged marker's carrier, attention's sequence lengths,
    // ragged offsets and page tables, RoPE's effective sequence length.
    Structure,
    // Attention's FP8 descale / scale / amax state.
    Fp8Scaling,
    // A direct N-d convolution's own value, computed another way: cuDNN's convolution with the bias and the epilogue
    // after it (Expression::directConv2d's and directConv3d's `forward`). Where a convolution has one, that is its
    // forward and it has no stage of its own; its kernels run its gradients only. Never differentiated (the
    // convolution's gradients are its own routes', of x, the filter and the bias), and no part of its dtype.
    ForwardValue,
};

// Whether gradients flow through an operand of this role: Value and Scale operands.
inline constexpr bool isDifferentiableOperandRole(ExprOperandRole role) {
    return role == ExprOperandRole::Value || role == ExprOperandRole::Scale;
}

// The roles of an op's lhs / rhs / aux / alpha / beta. lhs / rhs / aux are not None exactly as far as the op's arity
// goes (checked below).
struct ExprOpOperandRoles {
    ExprOperandRole lhs = ExprOperandRole::None;
    ExprOperandRole rhs = ExprOperandRole::None;
    ExprOperandRole aux = ExprOperandRole::None;
    ExprOperandRole alpha = ExprOperandRole::None;
    ExprOperandRole beta = ExprOperandRole::None;
};

// The common cases: every operand the arity takes is a Value, and the op has no alpha / beta.
inline constexpr ExprOpOperandRoles kNoOperandRoles{};
inline constexpr ExprOpOperandRoles kUnaryValueRoles{.lhs = ExprOperandRole::Value};
inline constexpr ExprOpOperandRoles kBinaryValueRoles{.lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Value};
inline constexpr ExprOpOperandRoles kTernaryValueRoles{
    .lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Value, .aux = ExprOperandRole::Value};
// Values partitioned into rows: lhs the values, rhs their row partition (offsets, or a ragged marker's carrier).
inline constexpr ExprOpOperandRoles kSegmentedValueRoles{.lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Structure};
// A segmented backward: lhs and rhs values (the forward input or output, and the gradient), aux the row partition.
inline constexpr ExprOpOperandRoles kSegmentedBackwardRoles{
    .lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Value, .aux = ExprOperandRole::Structure};
// Stochastic rounding: lhs the value, rhs the seed.
inline constexpr ExprOpOperandRoles kSeededValueRoles{.lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Control};
// A gather: lhs the values (or their gradient), rhs the indices.
inline constexpr ExprOpOperandRoles kGatherRoles{.lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Index};
// WHERE: lhs the condition, rhs / aux the two branches.
inline constexpr ExprOpOperandRoles kWhereRoles{.lhs = ExprOperandRole::Control,
                                                .rhs = ExprOperandRole::Value,
                                                .aux = ExprOperandRole::Value};
// EMBEDDING_LOOKUP: lhs the indices, rhs the table.
inline constexpr ExprOpOperandRoles kEmbeddingLookupRoles{.lhs = ExprOperandRole::Index, .rhs = ExprOperandRole::Value};
// SCALE_GRADIENT: lhs the value, rhs the scale (a scalar the gradient is multiplied by, never differentiated).
inline constexpr ExprOpOperandRoles kScaleGradientRoles{.lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Control};
// DROPOUT: lhs the value, rhs / aux the seed and sequence.
inline constexpr ExprOpOperandRoles kDropoutRoles{.lhs = ExprOperandRole::Value,
                                                  .rhs = ExprOperandRole::Control,
                                                  .aux = ExprOperandRole::Control};
// MATMUL: the two matrices, unscaled (a scaled product is a GEMM).
inline constexpr ExprOpOperandRoles kMatmulRoles{.lhs = ExprOperandRole::Value, .rhs = ExprOperandRole::Value};
// GEMM: A, B, C and optional dynamic alpha / beta (Scales).
inline constexpr ExprOpOperandRoles kGemmRoles{.lhs = ExprOperandRole::Value,
                                               .rhs = ExprOperandRole::Value,
                                               .aux = ExprOperandRole::Value,
                                               .alpha = ExprOperandRole::Scale,
                                               .beta = ExprOperandRole::Scale};
// ATTENTION: q, k, v and alpha the optional bias.
inline constexpr ExprOpOperandRoles kAttentionRoles{.lhs = ExprOperandRole::Value,
                                                    .rhs = ExprOperandRole::Value,
                                                    .aux = ExprOperandRole::Value,
                                                    .alpha = ExprOperandRole::Value};
// A direct convolution's backward: three values, and alpha the forward's bias.
inline constexpr ExprOpOperandRoles kDirectConvBackwardRoles{.lhs = ExprOperandRole::Value,
                                                             .rhs = ExprOperandRole::Value,
                                                             .aux = ExprOperandRole::Value,
                                                             .alpha = ExprOperandRole::Value};
// The library's rank 3 convolution, and its transposed ones: two values (x and the filter), and beta the node's value computed
// another way where it has one (Expression::conv3d's and conv2dBackwardData's `forward`: the same values, the gradients this node's).
inline constexpr ExprOpOperandRoles kConvolutionWithForwardValueRoles{.lhs = ExprOperandRole::Value,
                                                                      .rhs = ExprOperandRole::Value,
                                                                      .beta = ExprOperandRole::ForwardValue};
// A direct N-d convolution: x, the filter and the bias, and beta its value computed another way where it has one.
inline constexpr ExprOpOperandRoles kDirectConvNdRoles{.lhs = ExprOperandRole::Value,
                                                       .rhs = ExprOperandRole::Value,
                                                       .aux = ExprOperandRole::Value,
                                                       .beta = ExprOperandRole::ForwardValue};
// A direct N-d convolution's backward: as a direct convolution's, and beta the forward's result where the epilogue's
// derivative is taken there (directConvNdBackwardReadsResult), or the sums the forward kept
// (directConvNdBackwardReadsKeptSums).
inline constexpr ExprOpOperandRoles kDirectConvNdBackwardRoles{.lhs = ExprOperandRole::Value,
                                                               .rhs = ExprOperandRole::Value,
                                                               .aux = ExprOperandRole::Value,
                                                               .alpha = ExprOperandRole::Value,
                                                               .beta = ExprOperandRole::Value};
// An attention backward: q, k, v, alpha dO and beta the bias.
inline constexpr ExprOpOperandRoles kAttentionBackwardRoles{.lhs = ExprOperandRole::Value,
                                                            .rhs = ExprOperandRole::Value,
                                                            .aux = ExprOperandRole::Value,
                                                            .alpha = ExprOperandRole::Value,
                                                            .beta = ExprOperandRole::Value};

// A POOL's backward: lhs the output's gradient, and alpha what tells where each maximum is: the forward's input where
// no two windows share a position, the places the forward kept beside its output where they do
// (poolKeepsPlaces, ExprShapeRules.h); none for an average. Nothing is differentiated through alpha.
inline constexpr ExprOpOperandRoles kPoolBackwardRoles{.lhs = ExprOperandRole::Value, .alpha = ExprOperandRole::Index};

struct ExprOpInfo {
    ExprOp op;
    // opName: the canonical form's name.
    const char* name;
    // exprOpExternalName: the JSON name, which exprOpFromExternalName reads back.
    const char* external_name;
    // fusedOpTag (EquationCompiler.cpp); null where it has none, and it throws.
    const char* fused_tag;
    ExprOpOperands operands;
    // isExpressionCompilerStageBoundaryOp: the op ends a fused region and runs as its own stage.
    bool stage_boundary;
    // What lhs / rhs / aux / alpha / beta are to the op (exprOperandRole).
    ExprOpOperandRoles operand_roles;
    // The op's backward reads state its forward stage saves beside the output (normalization statistics, attention's
    // softmax statistics), so a backward through it is linked to the real forward that ran. (A backward that reads
    // forward values only binds them as saved-forward inputs; this is for state that is not a value of the graph.)
    // Rows leave it out when false.
    bool backward_reads_forward_state = false;
};

// {op, opName, external name, fused tag, operands, stage boundary, operand roles}
inline constexpr std::array<ExprOpInfo, 149> kExprOpInfo = {{
    {ExprOp::INPUT, "IN", "input", "IN", ExprOpOperands::Leaf, false, kNoOperandRoles},
    {ExprOp::RUNTIME_SCALAR, "RIN", "runtime_scalar", "RSC", ExprOpOperands::Leaf, false, kNoOperandRoles},
    {ExprOp::TENSOR_RUNTIME_SCALAR, "TRIN", "tensor_runtime_scalar", "TRSC", ExprOpOperands::Leaf, false, kNoOperandRoles},
    {ExprOp::SCALAR_FP, "F32", "scalar_fp", "F", ExprOpOperands::Leaf, false, kNoOperandRoles},
    {ExprOp::ADD, "ADD", "add", "ADD", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::SUB, "SUB", "sub", "SUB", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::MUL, "MUL", "mul", "MUL", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::DIV, "DIV", "div", "DIV", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::POW, "POW", "pow", "POW", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::EQUAL, "EQ", "equal", "EQ", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::NOT_EQUAL, "NE", "not_equal", "NE", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::LESS, "LT", "less", "LT", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::LESS_EQUAL, "LE", "less_equal", "LE", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::GREATER, "GT", "greater", "GT", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::GREATER_EQUAL, "GE", "greater_equal", "GE", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::LOGICAL_AND, "LAND", "logical_and", "LAND", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::LOGICAL_OR, "LOR", "logical_or", "LOR", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::LOGICAL_NOT, "LNOT", "logical_not", "LNOT", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::CAST, "CAST", "cast", "CAST", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::WHERE, "WHERE", "where", "WHERE", ExprOpOperands::Ternary, false, kWhereRoles},
    {ExprOp::NEG, "NEG", "neg", "NEG", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ABS, "ABS", "abs", "ABS", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::CEIL, "CEIL", "ceil", "CEIL", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::FLOOR, "FLOOR", "floor", "FLOOR", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ROUND, "ROUND", "round", "ROUND", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::TRUNC, "TRUNC", "trunc", "TRUNC", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::SIN, "SIN", "sin", "SIN", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::COS, "COS", "cos", "COS", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::TAN, "TAN", "tan", "TAN", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ASIN, "ASIN", "asin", "ASIN", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ACOS, "ACOS", "acos", "ACOS", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ATAN, "ATAN", "atan", "ATAN", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::SINH, "SINH", "sinh", "SINH", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::COSH, "COSH", "cosh", "COSH", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ASINH, "ASINH", "asinh", "ASINH", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ACOSH, "ACOSH", "acosh", "ACOSH", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ATANH, "ATANH", "atanh", "ATANH", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ERF, "ERF", "erf", "ERF", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ERFC, "ERFC", "erfc", "ERFC", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ERFCX, "ERFCX", "erfcx", "ERFCX", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ERFINV, "ERFINV", "erfinv", "ERFINV", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ERFCINV, "ERFCINV", "erfcinv", "ERFCINV", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::TGAMMA, "TGAMMA", "tgamma", "TGAMMA", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::LGAMMA, "LGAMMA", "lgamma", "LGAMMA", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::DIGAMMA, "DIGAMMA", "digamma", "DIGAMMA", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::EXP, "EXP", "exp", "EXP", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::EXPM1, "EXPM1", "expm1", "EXPM1", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::EXP2, "EXP2", "exp2", "EXP2", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::EXP10, "EXP10", "exp10", "EXP10", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::LN, "LOG", "ln", "LOG", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::LOG1P, "LOG1P", "log1p", "LOG1P", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::LOG2, "LOG2", "log2", "LOG2", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::LOG10, "LOG10", "log10", "LOG10", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::SQRT, "SQRT", "sqrt", "SQRT", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::TANH, "TANH", "tanh", "TANH", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::NORMCDF, "NORMCDF", "normcdf", "NORMCDF", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::SIGMOID, "SIGMOID", "sigmoid", "SIGMOID", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::ROPE, "ROPE", "rope", "ROPE", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::SOFTMAX, "SOFTMAX", "softmax", "SOFTMAX", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::FILL, "FILL", "fill", "FILL", ExprOpOperands::Leaf, false, kNoOperandRoles},
    {ExprOp::RESHAPE, "RESHAPE", "reshape", "RESHAPE", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::STRIDED_VIEW, "VIEW", "strided_view", "VIEW", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::STRIDED_VIEW_BACKWARD, "VIEW_BWD", "strided_view_backward", "VIEW_BW", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::UNSQUEEZE, "UNSQ", "unsqueeze", "UNSQ", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::SQUEEZE, "SQZ", "squeeze", "SQZ", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::TRANSPOSE, "TRANSPOSE", "transpose", "TRANSPOSE", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::TAKE_ALONG_AXIS, "TAKE_ALONG_AXIS", "take_along_axis", "TAKE", ExprOpOperands::Binary, false, kGatherRoles},
    {ExprOp::MIN, "MIN", "min", "MIN", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::MAX, "MAX", "max", "MAX", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::MIN_GRAD_LEFT, "MIN_GL", "min_grad_left", "MIN_GL", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::MIN_GRAD_RIGHT, "MIN_GR", "min_grad_right", "MIN_GR", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::MAX_GRAD_LEFT, "MAX_GL", "max_grad_left", "MAX_GL", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::MAX_GRAD_RIGHT, "MAX_GR", "max_grad_right", "MAX_GR", ExprOpOperands::Binary, false, kBinaryValueRoles},
    {ExprOp::MATMUL, "MATMUL", "matmul", "MATMUL", ExprOpOperands::Binary, true, kMatmulRoles},
    {ExprOp::GEMM, "GEMM", "gemm", "GEMM", ExprOpOperands::Ternary, true, kGemmRoles},
    {ExprOp::CONV2D, "CONV2D", "conv2d", "CONV2D", ExprOpOperands::Binary, true, kBinaryValueRoles},
    {ExprOp::CONV2D_BACKWARD_DATA, "CONV2D_BWD_DATA", "conv2d_backward_data", "CONV2D_BWD_DATA",
     ExprOpOperands::Binary, true, kConvolutionWithForwardValueRoles},
    {ExprOp::CONV2D_BACKWARD_FILTER, "CONV2D_BWD_FILTER", "conv2d_backward_filter", "CONV2D_BWD_FILTER",
     ExprOpOperands::Binary, true, kBinaryValueRoles},
    {ExprOp::CONV3D, "CONV3D", "conv3d", "CONV3D", ExprOpOperands::Binary, true, kConvolutionWithForwardValueRoles},
    {ExprOp::CONV3D_BACKWARD_DATA, "CONV3D_BWD_DATA", "conv3d_backward_data", "CONV3D_BWD_DATA",
     ExprOpOperands::Binary, true, kConvolutionWithForwardValueRoles},
    {ExprOp::CONV3D_BACKWARD_FILTER, "CONV3D_BWD_FILTER", "conv3d_backward_filter", "CONV3D_BWD_FILTER",
     ExprOpOperands::Binary, true, kBinaryValueRoles},
    {ExprOp::REDUCE_SUM, "RSUM", "reduce_sum", "RSUM", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_PROD, "RPROD", "reduce_prod", "RPROD", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_MIN, "RMIN", "reduce_min", "RMIN", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_MAX, "RMAX", "reduce_max", "RMAX", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_ARGMIN, "RARGMIN", "reduce_argmin", "RARGMIN", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_ARGMAX, "RARGMAX", "reduce_argmax", "RARGMAX", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_MIN_BACKWARD, "RMIN_BW", "reduce_min_backward", "RMIN_BW", ExprOpOperands::Binary, true, kBinaryValueRoles},
    {ExprOp::REDUCE_MAX_BACKWARD, "RMAX_BW", "reduce_max_backward", "RMAX_BW", ExprOpOperands::Binary, true, kBinaryValueRoles},
    {ExprOp::SCAN_MIN_BACKWARD, "SCAN_MIN_BW", "scan_min_backward", "SCAN_MIN_BW", ExprOpOperands::Binary, true, kBinaryValueRoles},
    {ExprOp::SCAN_MAX_BACKWARD, "SCAN_MAX_BW", "scan_max_backward", "SCAN_MAX_BW", ExprOpOperands::Binary, true, kBinaryValueRoles},
    {ExprOp::SEGMENTED_SCAN_MIN_BACKWARD, "SEG_SCAN_MIN_BW", "segmented_scan_min_backward", "SEG_SCAN_MIN_BW",
     ExprOpOperands::Ternary, true, kSegmentedBackwardRoles},
    {ExprOp::SEGMENTED_SCAN_MAX_BACKWARD, "SEG_SCAN_MAX_BW", "segmented_scan_max_backward", "SEG_SCAN_MAX_BW",
     ExprOpOperands::Ternary, true, kSegmentedBackwardRoles},
    {ExprOp::REDUCE_AVG, "RAVG", "reduce_avg", "RAVG", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_NORM1, "RNORM1", "reduce_norm1", "RNORM1", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::REDUCE_NORM2, "RNORM2", "reduce_norm2", "RNORM2", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::SCAN, "SCAN", "scan", "SCAN", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::RMSNORM, "RMSNORM", "rmsnorm", "RMSNORM", ExprOpOperands::Binary, true, kBinaryValueRoles, /*backward_reads_forward_state=*/true},
    {ExprOp::LAYERNORM, "LAYERNORM", "layernorm", "LAYERNORM", ExprOpOperands::Ternary, true, kTernaryValueRoles, /*backward_reads_forward_state=*/true},
    {ExprOp::RMSNORM_BACKWARD_X, "RMSNORM_BW_X", "rmsnorm_backward_x", "RMSNORM_BW_X", ExprOpOperands::Ternary, true, kTernaryValueRoles},
    {ExprOp::RMSNORM_BACKWARD_SCALE, "RMSNORM_BW_SCALE", "rmsnorm_backward_scale", "RMSNORM_BW_SCALE",
     ExprOpOperands::Ternary, true, kTernaryValueRoles},
    {ExprOp::ATTENTION, "ATTENTION", "attention", "ATTENTION", ExprOpOperands::Ternary, true, kAttentionRoles, /*backward_reads_forward_state=*/true},
    {ExprOp::ATTENTION_BACKWARD_Q, "ATTN_BW_Q", "attention_backward_q", "ATTN_BW_Q", ExprOpOperands::Ternary, true, kAttentionBackwardRoles},
    {ExprOp::ATTENTION_BACKWARD_K, "ATTN_BW_K", "attention_backward_k", "ATTN_BW_K", ExprOpOperands::Ternary, true, kAttentionBackwardRoles},
    {ExprOp::ATTENTION_BACKWARD_V, "ATTN_BW_V", "attention_backward_v", "ATTN_BW_V", ExprOpOperands::Ternary, true, kAttentionBackwardRoles},
    {ExprOp::ATTENTION_BACKWARD_BIAS, "ATTN_BW_BIAS", "attention_backward_bias", "ATTN_BW_BIAS",
     ExprOpOperands::Ternary, true, kAttentionBackwardRoles},
    {ExprOp::EMBEDDING_LOOKUP, "EMBEDDING_LOOKUP", "embedding_lookup", "EMBEDDING_LOOKUP",
     ExprOpOperands::Binary, true, kEmbeddingLookupRoles},
    {ExprOp::CUDA_KERNEL_OUTPUT, "CUDA_KERNEL", "cuda_kernel_output", nullptr, ExprOpOperands::Other, true, kNoOperandRoles},
    {ExprOp::SEGMENTED_SCAN, "SEGMENTED_SCAN", "segmented_scan", "SEGMENTED_SCAN", ExprOpOperands::Binary, true, kSegmentedValueRoles},
    {ExprOp::SEGMENTED_REDUCE_SUM, "SEGMENTED_REDUCE_SUM", "segmented_reduce_sum", "SEG_REDUCE_SUM",
     ExprOpOperands::Binary, true, kSegmentedValueRoles},
    {ExprOp::SEGMENTED_REDUCE_MIN, "SEGMENTED_REDUCE_MIN", "segmented_reduce_min", "SEG_REDUCE_MIN",
     ExprOpOperands::Binary, true, kSegmentedValueRoles},
    {ExprOp::SEGMENTED_REDUCE_MAX, "SEGMENTED_REDUCE_MAX", "segmented_reduce_max", "SEG_REDUCE_MAX",
     ExprOpOperands::Binary, true, kSegmentedValueRoles},
    {ExprOp::RAGGED_VALUEWISE_EXTENT, "RAGGED_VALUEWISE_EXTENT", "ragged_valuewise_extent", "RAGGED_EXTENT",
     ExprOpOperands::Binary, false, kSegmentedValueRoles},
    {ExprOp::SEGMENTED_REDUCE_MEAN, "SEGMENTED_REDUCE_MEAN", "segmented_reduce_mean", "SEG_REDUCE_MEAN",
     ExprOpOperands::Binary, true, kSegmentedValueRoles},
    {ExprOp::SEGMENTED_BROADCAST, "SEGMENTED_BROADCAST", "segmented_broadcast", "SEG_BROADCAST",
     ExprOpOperands::Binary, true, kSegmentedValueRoles},
    {ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD, "SEG_REDUCE_MIN_BW", "segmented_reduce_min_backward", "SEG_RMIN_BW",
     ExprOpOperands::Ternary, true, kSegmentedBackwardRoles},
    {ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD, "SEG_REDUCE_MAX_BW", "segmented_reduce_max_backward", "SEG_RMAX_BW",
     ExprOpOperands::Ternary, true, kSegmentedBackwardRoles},
    {ExprOp::BROADCAST_TO, "BROADCAST_TO", "broadcast_to", "BROADCAST_TO", ExprOpOperands::Unary, false, kUnaryValueRoles},
    {ExprOp::REDUCE_SUM_SQUARES, "RSUMSQ", "reduce_sum_squares", "RSUMSQ", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::RAGGED_SOFTMAX_BACKWARD, "RAGGED_SOFTMAX_BWD", "ragged_softmax_backward", "RAGGED_SOFTMAX_BACKWARD",
     ExprOpOperands::Ternary, true, kSegmentedBackwardRoles},
    {ExprOp::LAYERNORM_BACKWARD_X, "LAYERNORM_BW_X", "layernorm_backward_x", nullptr, ExprOpOperands::Ternary, true, kTernaryValueRoles},
    {ExprOp::LAYERNORM_BACKWARD_SCALE, "LAYERNORM_BW_SCALE", "layernorm_backward_scale", nullptr,
     ExprOpOperands::Ternary, true, kTernaryValueRoles},
    {ExprOp::LAYERNORM_BACKWARD_BIAS, "LAYERNORM_BW_BIAS", "layernorm_backward_bias", nullptr,
     ExprOpOperands::Ternary, true, kTernaryValueRoles},
    {ExprOp::STOCHASTIC_ROUND_BF16, "SRND_BF16", "stochastic_round_bf16", "SRND_BF16", ExprOpOperands::Binary, false, kSeededValueRoles},
    {ExprOp::STOCHASTIC_ROUND_FP16, "SRND_FP16", "stochastic_round_fp16", "SRND_FP16", ExprOpOperands::Binary, false, kSeededValueRoles},
    {ExprOp::STOCHASTIC_ROUND_FP8_E4M3, "SRND_E4M3", "stochastic_round_fp8_e4m3", "SRND_E4M3",
     ExprOpOperands::Binary, false, kSeededValueRoles},
    {ExprOp::STOCHASTIC_ROUND_FP8_E5M2, "SRND_E5M2", "stochastic_round_fp8_e5m2", "SRND_E5M2",
     ExprOpOperands::Binary, false, kSeededValueRoles},
    {ExprOp::DIRECT_CONV1D, "DIRECT_CONV1D", "direct_conv1d", "DIRECT_CONV1D", ExprOpOperands::Ternary, true, kTernaryValueRoles},
    {ExprOp::DIRECT_CONV1D_BACKWARD_X, "DIRECT_CONV1D_BW_X", "direct_conv1d_backward_x", "DIRECT_CONV1D_BW_X",
     ExprOpOperands::Ternary, true, kDirectConvBackwardRoles},
    {ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, "DIRECT_CONV1D_BW_FILTER", "direct_conv1d_backward_filter",
     "DIRECT_CONV1D_BW_FILTER", ExprOpOperands::Ternary, true, kDirectConvBackwardRoles},
    {ExprOp::DIRECT_CONV1D_BACKWARD_BIAS, "DIRECT_CONV1D_BW_BIAS", "direct_conv1d_backward_bias",
     "DIRECT_CONV1D_BW_BIAS", ExprOpOperands::Ternary, true, kDirectConvBackwardRoles},
    {ExprOp::DROPOUT, "DROPOUT", "dropout", "DROPOUT", ExprOpOperands::Ternary, false, kDropoutRoles},
    {ExprOp::TAKE_ALONG_AXIS_BACKWARD, "TAKE_BW", "take_along_axis_backward", "TAKE_BW", ExprOpOperands::Binary, true, kGatherRoles},
    {ExprOp::DIRECT_CONVND, "DIRECT_CONVND", "direct_convnd", "DIRECT_CONVND", ExprOpOperands::Ternary, true, kDirectConvNdRoles},
    {ExprOp::DIRECT_CONVND_BACKWARD_X, "DIRECT_CONVND_BW_X", "direct_convnd_backward_x", "DIRECT_CONVND_BW_X",
     ExprOpOperands::Ternary, true, kDirectConvNdBackwardRoles},
    {ExprOp::DIRECT_CONVND_BACKWARD_FILTER, "DIRECT_CONVND_BW_FILTER", "direct_convnd_backward_filter",
     "DIRECT_CONVND_BW_FILTER", ExprOpOperands::Ternary, true, kDirectConvNdBackwardRoles},
    {ExprOp::DIRECT_CONVND_BACKWARD_BIAS, "DIRECT_CONVND_BW_BIAS", "direct_convnd_backward_bias",
     "DIRECT_CONVND_BW_BIAS", ExprOpOperands::Ternary, true, kDirectConvNdBackwardRoles},
    {ExprOp::SCALE_GRADIENT, "SCALE_GRAD", "scale_gradient", "SCALE_GRAD", ExprOpOperands::Binary, false, kScaleGradientRoles},
    {ExprOp::FP8_QUANTIZE_BLOCKS, "FP8_QUANT_BLOCKS", "quantize_fp8_blocks", "FP8_QUANT_BLOCKS", ExprOpOperands::Unary, true,
     kUnaryValueRoles},
    {ExprOp::FP8_BLOCKS_ALONG_ROWS, "FP8_BLOCKS_ROWS", "fp8_blocks_along_rows", "FP8_BLOCKS_ROWS", ExprOpOperands::Unary, true,
     kUnaryValueRoles},
    {ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS, "FP8_SCALES_ROWS", "fp8_block_scales_along_rows", "FP8_SCALES_ROWS",
     ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::FP8_BLOCKS_ALONG_COLUMNS, "FP8_BLOCKS_COLS", "fp8_blocks_along_columns", "FP8_BLOCKS_COLS", ExprOpOperands::Unary,
     true, kUnaryValueRoles},
    {ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS, "FP8_SCALES_COLS", "fp8_block_scales_along_columns", "FP8_SCALES_COLS",
     ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::EINSUM, "EINSUM", "einsum", nullptr, ExprOpOperands::Other, true, kNoOperandRoles},
    {ExprOp::EINSUM_BACKWARD, "EINSUM_BWD", "einsum_backward", nullptr, ExprOpOperands::Other, true, kNoOperandRoles},
    {ExprOp::POOL, "POOL", "pool", "POOL", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::POOL_BACKWARD, "POOL_BW", "pool_backward", "POOL_BW", ExprOpOperands::Unary, true, kPoolBackwardRoles},
    {ExprOp::UPSAMPLE, "UPSAMPLE", "upsample", "UPSAMPLE", ExprOpOperands::Unary, true, kUnaryValueRoles},
    {ExprOp::UPSAMPLE_BACKWARD, "UPSAMPLE_BW", "upsample_backward", "UPSAMPLE_BW", ExprOpOperands::Unary, true, kUnaryValueRoles},
}};

// Whether op is one of the enum's ops. Lists every op and has no default, so that an op added to the enum and not
// here fails the build (-Wswitch, with -Werror).
[[nodiscard]] constexpr bool isExprOp(ExprOp op) noexcept {
    switch (op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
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
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
        case ExprOp::WHERE:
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
        case ExprOp::SIGMOID:
        case ExprOp::ROPE:
        case ExprOp::SOFTMAX:
        case ExprOp::FILL:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::SCAN:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::CUDA_KERNEL_OUTPUT:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::BROADCAST_TO:
        case ExprOp::REDUCE_SUM_SQUARES:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::DROPOUT:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
        case ExprOp::SCALE_GRADIENT:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
            return true;
    }
    return false;
}

[[nodiscard]] consteval bool exprOpInfoRowsAreInEnumOrder() {
    for (size_t i = 0; i < kExprOpInfo.size(); ++i) {
        if (static_cast<size_t>(kExprOpInfo[i].op) != static_cast<size_t>(ExprOp::INPUT) + i) {
            return false;
        }
    }
    return true;
}
static_assert(exprOpInfoRowsAreInEnumOrder(), "kExprOpInfo has one row per op, in enum order");

// After a switch that lists every ExprOp (no default, so -Wswitch flags an op it leaves out): reached only by a value
// outside the enum, such as one read from corrupt data.
[[noreturn]] inline void throwExprOpOutsideEnum(ExprOp op, const char* where) {
    throw std::logic_error(std::string(where) + ": ExprOp value " + std::to_string(static_cast<unsigned>(op)) + " is outside the enum.");
}

// lhs / rhs / aux have a role exactly as far as the op's arity goes.
[[nodiscard]] consteval bool exprOpOperandRolesMatchArity() {
    for (const ExprOpInfo& info : kExprOpInfo) {
        const size_t value_operands = info.operands == ExprOpOperands::Unary     ? 1
                                      : info.operands == ExprOpOperands::Binary  ? 2
                                      : info.operands == ExprOpOperands::Ternary ? 3
                                                                                 : 0;
        const ExprOperandRole roles[3] = {info.operand_roles.lhs, info.operand_roles.rhs, info.operand_roles.aux};
        for (size_t i = 0; i < 3; ++i) {
            if ((roles[i] != ExprOperandRole::None) != (i < value_operands)) {
                return false;
            }
        }
    }
    return true;
}
static_assert(exprOpOperandRolesMatchArity(), "kExprOpInfo: an op's lhs / rhs / aux roles must match its arity");
static_assert(!isExprOp(static_cast<ExprOp>(static_cast<size_t>(ExprOp::INPUT) + kExprOpInfo.size())),
              "an op after kExprOpInfo's last row has no row");

// The op's row, or null for a value that is not an op.
[[nodiscard]] constexpr const ExprOpInfo* findExprOpInfo(ExprOp op) noexcept {
    const size_t value = static_cast<size_t>(op);
    const size_t first = static_cast<size_t>(ExprOp::INPUT);
    if (value < first || value - first >= kExprOpInfo.size()) {
        return nullptr;
    }
    return &kExprOpInfo[value - first];
}


// ---- Op families: which ops a kind of operation covers. A predicate that encodes one pass's own choice of ops (what it
// fuses, recomputes, pushes a transpose through, ...) stays beside that pass.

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
    const ExprOpInfo* info = findExprOpInfo(op);
    return info != nullptr && info->stage_boundary;
}

// The leaf ops that read a stage input: a tensor, a runtime scalar or a tensor runtime scalar.
inline bool isInputOp(ExprOp op) {
    return op == ExprOp::INPUT || op == ExprOp::RUNTIME_SCALAR || op == ExprOp::TENSOR_RUNTIME_SCALAR;
}
inline bool isArgMinMaxOp(ExprOp op) { return op == ExprOp::REDUCE_ARGMIN || op == ExprOp::REDUCE_ARGMAX; }
inline bool isMatmulOp(ExprOp op) { return op == ExprOp::MATMUL || op == ExprOp::GEMM; }
inline bool isConvolutionForwardOp(ExprOp op) { return op == ExprOp::CONV2D || op == ExprOp::CONV3D; }
inline bool isConvolutionBackwardOp(ExprOp op) {
    return op == ExprOp::CONV2D_BACKWARD_DATA || op == ExprOp::CONV2D_BACKWARD_FILTER || op == ExprOp::CONV3D_BACKWARD_DATA ||
           op == ExprOp::CONV3D_BACKWARD_FILTER;
}
inline bool isConvolutionOp(ExprOp op) { return isConvolutionForwardOp(op) || isConvolutionBackwardOp(op); }
inline bool isReduceMinMaxBackwardOp(ExprOp op) {
    return op == ExprOp::REDUCE_MIN_BACKWARD || op == ExprOp::REDUCE_MAX_BACKWARD ||
           op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
}
inline bool isScanMinMaxBackwardOp(ExprOp op) {
    return op == ExprOp::SCAN_MIN_BACKWARD || op == ExprOp::SCAN_MAX_BACKWARD ||
           op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
}
inline bool isScanOp(ExprOp op) { return op == ExprOp::SCAN || op == ExprOp::SEGMENTED_SCAN; }
inline bool isSegmentedReduceOp(ExprOp op) {
    return op == ExprOp::SEGMENTED_REDUCE_SUM || op == ExprOp::SEGMENTED_REDUCE_MIN ||
           op == ExprOp::SEGMENTED_REDUCE_MAX || op == ExprOp::SEGMENTED_REDUCE_MEAN;
}
inline bool isSegmentedBroadcastOp(ExprOp op) { return op == ExprOp::SEGMENTED_BROADCAST; }
inline bool isRmsNormOp(ExprOp op) { return op == ExprOp::RMSNORM; }
inline bool isLayerNormOp(ExprOp op) { return op == ExprOp::LAYERNORM; }
inline bool isDirectConv1dForwardOp(ExprOp op) { return op == ExprOp::DIRECT_CONV1D; }
inline bool isDirectConvNdForwardOp(ExprOp op) { return op == ExprOp::DIRECT_CONVND; }
inline bool isDirectConvNdBackwardOp(ExprOp op) {
    return op == ExprOp::DIRECT_CONVND_BACKWARD_X || op == ExprOp::DIRECT_CONVND_BACKWARD_FILTER ||
           op == ExprOp::DIRECT_CONVND_BACKWARD_BIAS;
}
// Forward or any backward route.
inline bool isAnyDirectConvNdOp(ExprOp op) { return isDirectConvNdForwardOp(op) || isDirectConvNdBackwardOp(op); }
inline bool isDirectConv1dBackwardOp(ExprOp op) {
    return op == ExprOp::DIRECT_CONV1D_BACKWARD_X || op == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ||
           op == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS;
}
inline bool isLayerNormBackwardOp(ExprOp op) {
    return op == ExprOp::LAYERNORM_BACKWARD_X || op == ExprOp::LAYERNORM_BACKWARD_SCALE ||
           op == ExprOp::LAYERNORM_BACKWARD_BIAS;
}
inline bool isRmsNormBackwardOp(ExprOp op) {
    return op == ExprOp::RMSNORM_BACKWARD_X || op == ExprOp::RMSNORM_BACKWARD_SCALE;
}
inline bool isEmbeddingLookupOp(ExprOp op) { return op == ExprOp::EMBEDDING_LOOKUP; }
inline bool isEinsumOp(ExprOp op) { return op == ExprOp::EINSUM; }
inline bool isEinsumBackwardOp(ExprOp op) { return op == ExprOp::EINSUM_BACKWARD; }
inline bool isAnyEinsumOp(ExprOp op) { return isEinsumOp(op) || isEinsumBackwardOp(op); }
inline bool isTakeAlongAxisBackwardOp(ExprOp op) { return op == ExprOp::TAKE_ALONG_AXIS_BACKWARD; }
inline bool isPoolOp(ExprOp op) { return op == ExprOp::POOL; }
inline bool isPoolBackwardOp(ExprOp op) { return op == ExprOp::POOL_BACKWARD; }
inline bool isAnyPoolOp(ExprOp op) { return isPoolOp(op) || isPoolBackwardOp(op); }
inline bool isUpsampleOp(ExprOp op) { return op == ExprOp::UPSAMPLE; }
inline bool isUpsampleBackwardOp(ExprOp op) { return op == ExprOp::UPSAMPLE_BACKWARD; }
inline bool isAnyUpsampleOp(ExprOp op) { return isUpsampleOp(op) || isUpsampleBackwardOp(op); }
inline bool isFp8QuantizeBlocksOp(ExprOp op) { return op == ExprOp::FP8_QUANTIZE_BLOCKS; }
// A route of an Fp8BlockStore stage.
inline bool isFp8BlockRouteOp(ExprOp op) {
    return op == ExprOp::FP8_BLOCKS_ALONG_ROWS || op == ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS || op == ExprOp::FP8_BLOCKS_ALONG_COLUMNS ||
           op == ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS;
}
inline bool isFp8BlockScalesRouteOp(ExprOp op) {
    return op == ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS || op == ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS;
}
inline bool isFp8BlockAlongRowsRouteOp(ExprOp op) {
    return op == ExprOp::FP8_BLOCKS_ALONG_ROWS || op == ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS;
}
inline bool isAttentionForwardOp(ExprOp op) { return op == ExprOp::ATTENTION; }
inline bool isAttentionBackwardOp(ExprOp op) {
    return op == ExprOp::ATTENTION_BACKWARD_Q || op == ExprOp::ATTENTION_BACKWARD_K || op == ExprOp::ATTENTION_BACKWARD_V ||
           op == ExprOp::ATTENTION_BACKWARD_BIAS;
}
inline bool isTransposeOp(ExprOp op) { return op == ExprOp::TRANSPOSE; }

// Convolutions by spatial rank, forward and backward.
inline bool isConv2dExpressionOp(ExprOp op) {
    return op == ExprOp::CONV2D || op == ExprOp::CONV2D_BACKWARD_DATA || op == ExprOp::CONV2D_BACKWARD_FILTER;
}

inline bool isConv3dExpressionOp(ExprOp op) {
    return op == ExprOp::CONV3D || op == ExprOp::CONV3D_BACKWARD_DATA || op == ExprOp::CONV3D_BACKWARD_FILTER;
}

// Forward or any backward route (isDirectConv1dForwardOp, isAttentionForwardOp: the forward alone).
inline bool isAnyDirectConv1dOp(ExprOp op) {
    return op == ExprOp::DIRECT_CONV1D || op == ExprOp::DIRECT_CONV1D_BACKWARD_X || op == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ||
           op == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS;
}

// kExprOpInfo's backward_reads_forward_state: a backward through the op is linked to the real forward that ran.
inline bool exprOpBackwardReadsForwardState(ExprOp op) {
    const ExprOpInfo* info = findExprOpInfo(op);
    return info != nullptr && info->backward_reads_forward_state;
}

inline bool isAnyAttentionOp(ExprOp op) {
    return op == ExprOp::ATTENTION || op == ExprOp::ATTENTION_BACKWARD_Q || op == ExprOp::ATTENTION_BACKWARD_K ||
           op == ExprOp::ATTENTION_BACKWARD_V || op == ExprOp::ATTENTION_BACKWARD_BIAS;
}

inline bool isComparisonOp(ExprOp op) {
    return op == ExprOp::EQUAL || op == ExprOp::NOT_EQUAL || op == ExprOp::LESS || op == ExprOp::LESS_EQUAL ||
           op == ExprOp::GREATER || op == ExprOp::GREATER_EQUAL;
}

inline bool isLogicalOp(ExprOp op) { return op == ExprOp::LOGICAL_AND || op == ExprOp::LOGICAL_OR || op == ExprOp::LOGICAL_NOT; }

inline bool isBooleanOutputOp(ExprOp op) { return isComparisonOp(op) || isLogicalOp(op); }

// An op whose every result element is a function of its operands' elements at the same position (or of scalars). It
// means the same on any view of its operands that keeps their elements in order: the flattened [rows, features] a
// matmul writes, or a ragged tensor's packed values. Not FILL (it has dims), the shape ops, gathers, reductions, scans or
// any stage. Dropout's mask and stochastic rounding's draws follow an element's flat index or value, not its axes. Every
// op is listed, so an appended op must say which it is (-Wswitch).
inline bool isPointwiseOp(ExprOp op) {
    switch (op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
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
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:
        case ExprOp::WHERE:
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
        case ExprOp::SIGMOID:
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
        case ExprOp::DROPOUT:
        case ExprOp::SCALE_GRADIENT:
            return true;
        case ExprOp::ROPE:
        case ExprOp::SOFTMAX:
        case ExprOp::FILL:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::MATMUL:
        case ExprOp::GEMM:
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER:
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER:
        case ExprOp::REDUCE_SUM:
        case ExprOp::REDUCE_PROD:
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_ARGMIN:
        case ExprOp::REDUCE_ARGMAX:
        case ExprOp::REDUCE_MIN_BACKWARD:
        case ExprOp::REDUCE_MAX_BACKWARD:
        case ExprOp::SCAN_MIN_BACKWARD:
        case ExprOp::SCAN_MAX_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
        case ExprOp::REDUCE_AVG:
        case ExprOp::REDUCE_NORM1:
        case ExprOp::REDUCE_NORM2:
        case ExprOp::SCAN:
        case ExprOp::RMSNORM:
        case ExprOp::LAYERNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE:
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS:
        case ExprOp::EMBEDDING_LOOKUP:
        case ExprOp::CUDA_KERNEL_OUTPUT:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
        case ExprOp::BROADCAST_TO:
        case ExprOp::REDUCE_SUM_SQUARES:
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS:
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
            return false;
    }
    return false;
}

// Binary ops whose operands may be swapped: the canonical form and the stage-local CSE order them by node index.
inline bool isCommutativeOp(ExprOp op) {
    return op == ExprOp::ADD || op == ExprOp::MUL || op == ExprOp::MIN || op == ExprOp::MAX || op == ExprOp::EQUAL ||
           op == ExprOp::NOT_EQUAL || op == ExprOp::LOGICAL_AND || op == ExprOp::LOGICAL_OR;
}

inline bool isSegmentedReduceMinMaxBackwardOp(ExprOp op) {
    return op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
}

}  // namespace ThorImplementation

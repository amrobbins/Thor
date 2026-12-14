#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ThorImplementation {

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
    // Internal ragged softmax exact-prefix backward boundary. Keep new internal ops at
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
    // TAKE_ALONG_AXIS's gradient with respect to its input (binary): lhs is the incoming gradient, in the indices' dims;
    // rhs is the forward's indices (UINT32 or UINT64). The axis is in reduction_axes, as on the forward, and the
    // input's length on that axis in take_along_axis_source_length. The result has the indices' dims with that axis
    // replaced by the length: element k of a fiber is the sum, in index order, of the gradients whose index is k, and
    // 0 where no index is k; an out-of-range index (which reads 0 in the forward) contributes nothing. Its own stage.
    // Appended (serialized op values stay stable).
    TAKE_ALONG_AXIS_BACKWARD,
};

// ---- What each op is: one row per op, in enum order.
//
// The three names are observable (canonical forms and cache keys, the JSON form, fused-kernel tags), so each is kept as
// it was written, not derived from another. Appending an op: list it in isExprOp and isPointwiseOp below (-Wswitch fails the
// build otherwise), and the static_asserts then require its row.

// How many operands (lhs, rhs, aux) an op reads: Expression::isLeafOp, isUnaryOp, isBinaryOp, isTernaryOp. Other: a
// CUDA kernel's output, whose inputs are the kernel's.
enum class ExprOpOperands : uint8_t { Leaf, Unary, Binary, Ternary, Other };

struct ExprOpInfo {
    ExprOp op;
    // opName: the canonical form's name.
    const char* name;
    // exprOpExternalName: the JSON name. exprOpFromExternalName also takes a few aliases (Expression.cpp).
    const char* external_name;
    // fusedOpTag (EquationCompiler.cpp); null where it has none, and it throws.
    const char* fused_tag;
    ExprOpOperands operands;
    // isExpressionCompilerStageBoundaryOp: the op ends a fused region and runs as its own stage.
    bool stage_boundary;
};

// {op, opName, external name, fused tag, operands, stage boundary}
inline constexpr std::array<ExprOpInfo, 132> kExprOpInfo = {{
    {ExprOp::INPUT, "IN", "input", "IN", ExprOpOperands::Leaf, false},
    {ExprOp::RUNTIME_SCALAR, "RIN", "runtime_scalar", "RSC", ExprOpOperands::Leaf, false},
    {ExprOp::TENSOR_RUNTIME_SCALAR, "TRIN", "tensor_runtime_scalar", "TRSC", ExprOpOperands::Leaf, false},
    {ExprOp::SCALAR_FP, "F32", "scalar_fp", "F", ExprOpOperands::Leaf, false},
    {ExprOp::ADD, "ADD", "add", "ADD", ExprOpOperands::Binary, false},
    {ExprOp::SUB, "SUB", "sub", "SUB", ExprOpOperands::Binary, false},
    {ExprOp::MUL, "MUL", "mul", "MUL", ExprOpOperands::Binary, false},
    {ExprOp::DIV, "DIV", "div", "DIV", ExprOpOperands::Binary, false},
    {ExprOp::POW, "POW", "pow", "POW", ExprOpOperands::Binary, false},
    {ExprOp::EQUAL, "EQ", "equal", "EQ", ExprOpOperands::Binary, false},
    {ExprOp::NOT_EQUAL, "NE", "not_equal", "NE", ExprOpOperands::Binary, false},
    {ExprOp::LESS, "LT", "less", "LT", ExprOpOperands::Binary, false},
    {ExprOp::LESS_EQUAL, "LE", "less_equal", "LE", ExprOpOperands::Binary, false},
    {ExprOp::GREATER, "GT", "greater", "GT", ExprOpOperands::Binary, false},
    {ExprOp::GREATER_EQUAL, "GE", "greater_equal", "GE", ExprOpOperands::Binary, false},
    {ExprOp::LOGICAL_AND, "LAND", "logical_and", "LAND", ExprOpOperands::Binary, false},
    {ExprOp::LOGICAL_OR, "LOR", "logical_or", "LOR", ExprOpOperands::Binary, false},
    {ExprOp::LOGICAL_NOT, "LNOT", "logical_not", "LNOT", ExprOpOperands::Unary, false},
    {ExprOp::CAST, "CAST", "cast", "CAST", ExprOpOperands::Unary, false},
    {ExprOp::WHERE, "WHERE", "where", "WHERE", ExprOpOperands::Ternary, false},
    {ExprOp::NEG, "NEG", "neg", "NEG", ExprOpOperands::Unary, false},
    {ExprOp::ABS, "ABS", "abs", "ABS", ExprOpOperands::Unary, false},
    {ExprOp::CEIL, "CEIL", "ceil", "CEIL", ExprOpOperands::Unary, false},
    {ExprOp::FLOOR, "FLOOR", "floor", "FLOOR", ExprOpOperands::Unary, false},
    {ExprOp::ROUND, "ROUND", "round", "ROUND", ExprOpOperands::Unary, false},
    {ExprOp::TRUNC, "TRUNC", "trunc", "TRUNC", ExprOpOperands::Unary, false},
    {ExprOp::SIN, "SIN", "sin", "SIN", ExprOpOperands::Unary, false},
    {ExprOp::COS, "COS", "cos", "COS", ExprOpOperands::Unary, false},
    {ExprOp::TAN, "TAN", "tan", "TAN", ExprOpOperands::Unary, false},
    {ExprOp::ASIN, "ASIN", "asin", "ASIN", ExprOpOperands::Unary, false},
    {ExprOp::ACOS, "ACOS", "acos", "ACOS", ExprOpOperands::Unary, false},
    {ExprOp::ATAN, "ATAN", "atan", "ATAN", ExprOpOperands::Unary, false},
    {ExprOp::SINH, "SINH", "sinh", "SINH", ExprOpOperands::Unary, false},
    {ExprOp::COSH, "COSH", "cosh", "COSH", ExprOpOperands::Unary, false},
    {ExprOp::ASINH, "ASINH", "asinh", "ASINH", ExprOpOperands::Unary, false},
    {ExprOp::ACOSH, "ACOSH", "acosh", "ACOSH", ExprOpOperands::Unary, false},
    {ExprOp::ATANH, "ATANH", "atanh", "ATANH", ExprOpOperands::Unary, false},
    {ExprOp::ERF, "ERF", "erf", "ERF", ExprOpOperands::Unary, false},
    {ExprOp::ERFC, "ERFC", "erfc", "ERFC", ExprOpOperands::Unary, false},
    {ExprOp::ERFCX, "ERFCX", "erfcx", "ERFCX", ExprOpOperands::Unary, false},
    {ExprOp::ERFINV, "ERFINV", "erfinv", "ERFINV", ExprOpOperands::Unary, false},
    {ExprOp::ERFCINV, "ERFCINV", "erfcinv", "ERFCINV", ExprOpOperands::Unary, false},
    {ExprOp::TGAMMA, "TGAMMA", "tgamma", "TGAMMA", ExprOpOperands::Unary, false},
    {ExprOp::LGAMMA, "LGAMMA", "lgamma", "LGAMMA", ExprOpOperands::Unary, false},
    {ExprOp::DIGAMMA, "DIGAMMA", "digamma", "DIGAMMA", ExprOpOperands::Unary, false},
    {ExprOp::EXP, "EXP", "exp", "EXP", ExprOpOperands::Unary, false},
    {ExprOp::EXPM1, "EXPM1", "expm1", "EXPM1", ExprOpOperands::Unary, false},
    {ExprOp::EXP2, "EXP2", "exp2", "EXP2", ExprOpOperands::Unary, false},
    {ExprOp::EXP10, "EXP10", "exp10", "EXP10", ExprOpOperands::Unary, false},
    {ExprOp::LN, "LOG", "ln", "LOG", ExprOpOperands::Unary, false},
    {ExprOp::LOG1P, "LOG1P", "log1p", "LOG1P", ExprOpOperands::Unary, false},
    {ExprOp::LOG2, "LOG2", "log2", "LOG2", ExprOpOperands::Unary, false},
    {ExprOp::LOG10, "LOG10", "log10", "LOG10", ExprOpOperands::Unary, false},
    {ExprOp::SQRT, "SQRT", "sqrt", "SQRT", ExprOpOperands::Unary, false},
    {ExprOp::TANH, "TANH", "tanh", "TANH", ExprOpOperands::Unary, false},
    {ExprOp::NORMCDF, "NORMCDF", "normcdf", "NORMCDF", ExprOpOperands::Unary, false},
    {ExprOp::ROPE, "ROPE", "rope", "ROPE", ExprOpOperands::Unary, false},
    {ExprOp::SOFTMAX, "SOFTMAX", "softmax", "SOFTMAX", ExprOpOperands::Unary, true},
    {ExprOp::FILL, "FILL", "fill", "FILL", ExprOpOperands::Leaf, false},
    {ExprOp::RESHAPE, "RESHAPE", "reshape", "RESHAPE", ExprOpOperands::Unary, false},
    {ExprOp::STRIDED_VIEW, "VIEW", "strided_view", "VIEW", ExprOpOperands::Unary, true},
    {ExprOp::STRIDED_VIEW_BACKWARD, "VIEW_BWD", "strided_view_backward", "VIEW_BW", ExprOpOperands::Unary, false},
    {ExprOp::UNSQUEEZE, "UNSQ", "unsqueeze", "UNSQ", ExprOpOperands::Unary, false},
    {ExprOp::SQUEEZE, "SQZ", "squeeze", "SQZ", ExprOpOperands::Unary, false},
    {ExprOp::TRANSPOSE, "TRANSPOSE", "transpose", "TRANSPOSE", ExprOpOperands::Unary, false},
    {ExprOp::TAKE_ALONG_AXIS, "TAKE_ALONG_AXIS", "take_along_axis", "TAKE", ExprOpOperands::Binary, false},
    {ExprOp::MIN, "MIN", "min", "MIN", ExprOpOperands::Binary, false},
    {ExprOp::MAX, "MAX", "max", "MAX", ExprOpOperands::Binary, false},
    {ExprOp::MIN_GRAD_LEFT, "MIN_GL", "min_grad_left", "MIN_GL", ExprOpOperands::Binary, false},
    {ExprOp::MIN_GRAD_RIGHT, "MIN_GR", "min_grad_right", "MIN_GR", ExprOpOperands::Binary, false},
    {ExprOp::MAX_GRAD_LEFT, "MAX_GL", "max_grad_left", "MAX_GL", ExprOpOperands::Binary, false},
    {ExprOp::MAX_GRAD_RIGHT, "MAX_GR", "max_grad_right", "MAX_GR", ExprOpOperands::Binary, false},
    {ExprOp::MATMUL, "MATMUL", "matmul", "MATMUL", ExprOpOperands::Binary, true},
    {ExprOp::GEMM, "GEMM", "gemm", "GEMM", ExprOpOperands::Ternary, true},
    {ExprOp::CONV2D, "CONV2D", "conv2d", "CONV2D", ExprOpOperands::Binary, true},
    {ExprOp::CONV2D_BACKWARD_DATA, "CONV2D_BWD_DATA", "conv2d_backward_data", "CONV2D_BWD_DATA",
     ExprOpOperands::Binary, true},
    {ExprOp::CONV2D_BACKWARD_FILTER, "CONV2D_BWD_FILTER", "conv2d_backward_filter", "CONV2D_BWD_FILTER",
     ExprOpOperands::Binary, true},
    {ExprOp::CONV3D, "CONV3D", "conv3d", "CONV3D", ExprOpOperands::Binary, true},
    {ExprOp::CONV3D_BACKWARD_DATA, "CONV3D_BWD_DATA", "conv3d_backward_data", "CONV3D_BWD_DATA",
     ExprOpOperands::Binary, true},
    {ExprOp::CONV3D_BACKWARD_FILTER, "CONV3D_BWD_FILTER", "conv3d_backward_filter", "CONV3D_BWD_FILTER",
     ExprOpOperands::Binary, true},
    {ExprOp::REDUCE_SUM, "RSUM", "reduce_sum", "RSUM", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_PROD, "RPROD", "reduce_prod", "RPROD", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_MIN, "RMIN", "reduce_min", "RMIN", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_MAX, "RMAX", "reduce_max", "RMAX", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_ARGMIN, "RARGMIN", "reduce_argmin", "RARGMIN", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_ARGMAX, "RARGMAX", "reduce_argmax", "RARGMAX", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_MIN_BACKWARD, "RMIN_BW", "reduce_min_backward", "RMIN_BW", ExprOpOperands::Binary, true},
    {ExprOp::REDUCE_MAX_BACKWARD, "RMAX_BW", "reduce_max_backward", "RMAX_BW", ExprOpOperands::Binary, true},
    {ExprOp::SCAN_MIN_BACKWARD, "SCAN_MIN_BW", "scan_min_backward", "SCAN_MIN_BW", ExprOpOperands::Binary, true},
    {ExprOp::SCAN_MAX_BACKWARD, "SCAN_MAX_BW", "scan_max_backward", "SCAN_MAX_BW", ExprOpOperands::Binary, true},
    {ExprOp::SEGMENTED_SCAN_MIN_BACKWARD, "SEG_SCAN_MIN_BW", "segmented_scan_min_backward", "SEG_SCAN_MIN_BW",
     ExprOpOperands::Ternary, true},
    {ExprOp::SEGMENTED_SCAN_MAX_BACKWARD, "SEG_SCAN_MAX_BW", "segmented_scan_max_backward", "SEG_SCAN_MAX_BW",
     ExprOpOperands::Ternary, true},
    {ExprOp::REDUCE_AVG, "RAVG", "reduce_avg", "RAVG", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_NORM1, "RNORM1", "reduce_norm1", "RNORM1", ExprOpOperands::Unary, true},
    {ExprOp::REDUCE_NORM2, "RNORM2", "reduce_norm2", "RNORM2", ExprOpOperands::Unary, true},
    {ExprOp::SCAN, "SCAN", "scan", "SCAN", ExprOpOperands::Unary, true},
    {ExprOp::RMSNORM, "RMSNORM", "rmsnorm", "RMSNORM", ExprOpOperands::Binary, true},
    {ExprOp::LAYERNORM, "LAYERNORM", "layernorm", "LAYERNORM", ExprOpOperands::Ternary, true},
    {ExprOp::RMSNORM_BACKWARD_X, "RMSNORM_BW_X", "rmsnorm_backward_x", "RMSNORM_BW_X", ExprOpOperands::Ternary, true},
    {ExprOp::RMSNORM_BACKWARD_SCALE, "RMSNORM_BW_SCALE", "rmsnorm_backward_scale", "RMSNORM_BW_SCALE",
     ExprOpOperands::Ternary, true},
    {ExprOp::ATTENTION, "ATTENTION", "attention", "ATTENTION", ExprOpOperands::Ternary, true},
    {ExprOp::ATTENTION_BACKWARD_Q, "ATTN_BW_Q", "attention_backward_q", "ATTN_BW_Q", ExprOpOperands::Ternary, true},
    {ExprOp::ATTENTION_BACKWARD_K, "ATTN_BW_K", "attention_backward_k", "ATTN_BW_K", ExprOpOperands::Ternary, true},
    {ExprOp::ATTENTION_BACKWARD_V, "ATTN_BW_V", "attention_backward_v", "ATTN_BW_V", ExprOpOperands::Ternary, true},
    {ExprOp::ATTENTION_BACKWARD_BIAS, "ATTN_BW_BIAS", "attention_backward_bias", "ATTN_BW_BIAS",
     ExprOpOperands::Ternary, true},
    {ExprOp::EMBEDDING_LOOKUP, "EMBEDDING_LOOKUP", "embedding_lookup", "EMBEDDING_LOOKUP",
     ExprOpOperands::Binary, true},
    {ExprOp::CUDA_KERNEL_OUTPUT, "CUDA_KERNEL", "cuda_kernel_output", nullptr, ExprOpOperands::Other, true},
    {ExprOp::SEGMENTED_SCAN, "SEGMENTED_SCAN", "segmented_scan", "SEGMENTED_SCAN", ExprOpOperands::Binary, true},
    {ExprOp::SEGMENTED_REDUCE_SUM, "SEGMENTED_REDUCE_SUM", "segmented_reduce_sum", "SEG_REDUCE_SUM",
     ExprOpOperands::Binary, true},
    {ExprOp::SEGMENTED_REDUCE_MIN, "SEGMENTED_REDUCE_MIN", "segmented_reduce_min", "SEG_REDUCE_MIN",
     ExprOpOperands::Binary, true},
    {ExprOp::SEGMENTED_REDUCE_MAX, "SEGMENTED_REDUCE_MAX", "segmented_reduce_max", "SEG_REDUCE_MAX",
     ExprOpOperands::Binary, true},
    {ExprOp::RAGGED_VALUEWISE_EXTENT, "RAGGED_VALUEWISE_EXTENT", "ragged_valuewise_extent", "RAGGED_EXTENT",
     ExprOpOperands::Binary, false},
    {ExprOp::SEGMENTED_REDUCE_MEAN, "SEGMENTED_REDUCE_MEAN", "segmented_reduce_mean", "SEG_REDUCE_MEAN",
     ExprOpOperands::Binary, true},
    {ExprOp::SEGMENTED_BROADCAST, "SEGMENTED_BROADCAST", "segmented_broadcast", "SEG_BROADCAST",
     ExprOpOperands::Binary, true},
    {ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD, "SEG_REDUCE_MIN_BW", "segmented_reduce_min_backward", "SEG_RMIN_BW",
     ExprOpOperands::Ternary, true},
    {ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD, "SEG_REDUCE_MAX_BW", "segmented_reduce_max_backward", "SEG_RMAX_BW",
     ExprOpOperands::Ternary, true},
    {ExprOp::BROADCAST_TO, "BROADCAST_TO", "broadcast_to", "BROADCAST_TO", ExprOpOperands::Unary, false},
    {ExprOp::REDUCE_SUM_SQUARES, "RSUMSQ", "reduce_sum_squares", "RSUMSQ", ExprOpOperands::Unary, true},
    {ExprOp::RAGGED_SOFTMAX_BACKWARD, "RAGGED_SOFTMAX_BWD", "ragged_softmax_backward", "RAGGED_SOFTMAX_BACKWARD",
     ExprOpOperands::Ternary, true},
    {ExprOp::LAYERNORM_BACKWARD_X, "LAYERNORM_BW_X", "layernorm_backward_x", nullptr, ExprOpOperands::Ternary, true},
    {ExprOp::LAYERNORM_BACKWARD_SCALE, "LAYERNORM_BW_SCALE", "layernorm_backward_scale", nullptr,
     ExprOpOperands::Ternary, true},
    {ExprOp::LAYERNORM_BACKWARD_BIAS, "LAYERNORM_BW_BIAS", "layernorm_backward_bias", nullptr,
     ExprOpOperands::Ternary, true},
    {ExprOp::STOCHASTIC_ROUND_BF16, "SRND_BF16", "stochastic_round_bf16", "SRND_BF16", ExprOpOperands::Binary, false},
    {ExprOp::STOCHASTIC_ROUND_FP16, "SRND_FP16", "stochastic_round_fp16", "SRND_FP16", ExprOpOperands::Binary, false},
    {ExprOp::STOCHASTIC_ROUND_FP8_E4M3, "SRND_E4M3", "stochastic_round_fp8_e4m3", "SRND_E4M3",
     ExprOpOperands::Binary, false},
    {ExprOp::STOCHASTIC_ROUND_FP8_E5M2, "SRND_E5M2", "stochastic_round_fp8_e5m2", "SRND_E5M2",
     ExprOpOperands::Binary, false},
    {ExprOp::DIRECT_CONV1D, "DIRECT_CONV1D", "direct_conv1d", "DIRECT_CONV1D", ExprOpOperands::Ternary, true},
    {ExprOp::DIRECT_CONV1D_BACKWARD_X, "DIRECT_CONV1D_BW_X", "direct_conv1d_backward_x", "DIRECT_CONV1D_BW_X",
     ExprOpOperands::Ternary, true},
    {ExprOp::DIRECT_CONV1D_BACKWARD_FILTER, "DIRECT_CONV1D_BW_FILTER", "direct_conv1d_backward_filter",
     "DIRECT_CONV1D_BW_FILTER", ExprOpOperands::Ternary, true},
    {ExprOp::DIRECT_CONV1D_BACKWARD_BIAS, "DIRECT_CONV1D_BW_BIAS", "direct_conv1d_backward_bias",
     "DIRECT_CONV1D_BW_BIAS", ExprOpOperands::Ternary, true},
    {ExprOp::DROPOUT, "DROPOUT", "dropout", "DROPOUT", ExprOpOperands::Ternary, false},
    {ExprOp::TAKE_ALONG_AXIS_BACKWARD, "TAKE_BW", "take_along_axis_backward", "TAKE_BW", ExprOpOperands::Binary, true},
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
        case ExprOp::DROPOUT:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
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
inline bool isTakeAlongAxisBackwardOp(ExprOp op) { return op == ExprOp::TAKE_ALONG_AXIS_BACKWARD; }
inline bool isAttentionForwardOp(ExprOp op) { return op == ExprOp::ATTENTION; }
inline bool isAttentionBackwardOp(ExprOp op) {
    return op == ExprOp::ATTENTION_BACKWARD_Q || op == ExprOp::ATTENTION_BACKWARD_K || op == ExprOp::ATTENTION_BACKWARD_V ||
           op == ExprOp::ATTENTION_BACKWARD_BIAS;
}
inline bool isTransposeOp(ExprOp op) { return op == ExprOp::TRANSPOSE; }
inline bool isStageBoundaryOp(ExprOp op) { return isExpressionCompilerStageBoundaryOp(op); }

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
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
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

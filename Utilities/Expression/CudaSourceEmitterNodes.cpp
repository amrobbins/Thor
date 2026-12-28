// Node emission for the CUDA source emitter: casts, compute expressions, constants and aliases, the scalar node
// definition, the index-aware emitters (index-mapped, at an index, strided-view backward, gathers), the tiled
// logical-transpose consumer's scalar side, RoPE and dropout. The emitter's files are listed in
// CudaSourceEmitterInternal.h.
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/CudaSourceEmitterInternal.h"
#include "Utilities/Expression/RopeFrequencies.h"
#include <optional>
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/DropOutMask.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/StageBuilders.h"
#include "Utilities/Expression/StochasticRound.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <cctype>
#include <functional>
#include <iomanip>
#include <set>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

static std::string emitInputStorageIndexForLogicalIndex(std::ostringstream& ss,
                                                        const SpecializedBroadcastGroup* group,
                                                        uint32_t input_slot,
                                                        const std::string& idx_expr,
                                                        const std::string& suffix,
                                                        const std::string& indent,
                                                        bool use_uint32_index_math);

static bool isIntegralScalarCastDType(DataType dtype) {
    switch (dtype) {
        case DataType::UINT8:
        case DataType::INT8:
        case DataType::UINT16:
        case DataType::INT16:
        case DataType::UINT32:
        case DataType::INT32:
        case DataType::UINT64:
        case DataType::INT64:
            return true;
        default:
            return false;
    }
}

// FP32 -> integer, by Thor's rule (ThorLowPrecision::toIntegerSaturating in LowPrecisionFloat.h, which TypeConverter
// uses on the CPU and the GPU): truncate toward zero, saturate (infinities included), and NaN as PTX documents for
// cvt.rzi, i.e. 0 for 8- to 32-bit destinations and the minimum or 2^63 for 64-bit ones. The intrinsics are cvt.rzi;
// 8- and 16-bit destinations clamp the 32-bit result. A plain static_cast is undefined outside the range. Each form
// names float_expr once, so it is evaluated once.
static std::string floatToIntegralScalarExpr(const std::string& float_expr, DataType dst_dtype) {
    switch (dst_dtype) {
        case DataType::INT8:
            return "([](int v) { return static_cast<signed char>(v < -128 ? -128 : (v > 127 ? 127 : v)); })(__float2int_rz(" +
                   float_expr + "))";
        case DataType::INT16:
            return "([](int v) { return static_cast<short>(v < -32768 ? -32768 : (v > 32767 ? 32767 : v)); })(__float2int_rz(" +
                   float_expr + "))";
        case DataType::INT32:
            return "__float2int_rz(" + float_expr + ")";
        case DataType::INT64:
            return "__float2ll_rz(" + float_expr + ")";
        case DataType::UINT8:
            return "([](unsigned int v) { return static_cast<unsigned char>(v > 255u ? 255u : v); })(__float2uint_rz(" + float_expr +
                   "))";
        case DataType::UINT16:
            return "([](unsigned int v) { return static_cast<unsigned short>(v > 65535u ? 65535u : v); })(__float2uint_rz(" +
                   float_expr + "))";
        case DataType::UINT32:
            return "__float2uint_rz(" + float_expr + ")";
        case DataType::UINT64:
            return "__float2ull_rz(" + float_expr + ")";
        default:
            throw runtime_error("Unsupported float to integral cast destination in fused stage emitter: " +
                                TensorDescriptor::getElementTypeName(dst_dtype));
    }
}

static std::string castToIntegralScalarExpr(const std::string& expr, DataType src_dtype, DataType dst_dtype) {
    const std::string dst_type = scalarStorageType(dst_dtype);
    if (src_dtype == DataType::BOOLEAN) {
        return "static_cast<" + dst_type + ">((" + expr + ") ? 1 : 0)";
    }
    switch (src_dtype) {
        case DataType::FP32:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return floatToIntegralScalarExpr(castScalarExpr(expr, src_dtype, DataType::FP32), dst_dtype);
        case DataType::UINT8:
        case DataType::INT8:
        case DataType::UINT16:
        case DataType::INT16:
        case DataType::UINT32:
        case DataType::INT32:
        case DataType::UINT64:
        case DataType::INT64:
            return "static_cast<" + dst_type + ">(" + expr + ")";
        default:
            break;
    }
    throw runtime_error("Unsupported scalar integral cast in fused stage emitter from " + TensorDescriptor::getElementTypeName(src_dtype) + " to " +
                        TensorDescriptor::getElementTypeName(dst_dtype));
}

std::string castScalarExpr(const std::string& expr, DataType src_dtype, DataType dst_dtype) {
    if (src_dtype == dst_dtype) {
        return expr;
    }

    if (isIntegralScalarCastDType(dst_dtype)) {
        return castToIntegralScalarExpr(expr, src_dtype, dst_dtype);
    }

    switch (dst_dtype) {
        case DataType::FP32:
            switch (src_dtype) {
                case DataType::FP32:
                    return expr;
                case DataType::FP16:
                case DataType::BF16:
                    return "float(" + expr + ")";
                case DataType::FP8_E4M3:
                case DataType::FP8_E5M2:
                    return "float(" + expr + ")";
                case DataType::BOOLEAN:
                    return "(" + expr + " ? 1.0f : 0.0f)";
                case DataType::UINT8:
                case DataType::INT8:
                case DataType::UINT16:
                case DataType::INT16:
                case DataType::UINT32:
                case DataType::INT32:
                case DataType::UINT64:
                case DataType::INT64:
                    return "float(" + expr + ")";
                default:
                    break;
            }
            break;

        case DataType::FP16:
            switch (src_dtype) {
                case DataType::BOOLEAN:
                    return "thor::rounding::toFp16((" + expr + ") ? 1.0f : 0.0f)";
                case DataType::FP32:
                    return "thor::rounding::toFp16(" + expr + ")";
                case DataType::FP16:
                    return expr;
                case DataType::BF16:
                    return "thor::rounding::toFp16(float(" + expr + "))";
                // FP8 -> FP16 is exact: convert directly (cvt.rn.f16x2.e4m3x2 / e5m2x2 on sm89+)
                // instead of FP8 -> FP16 -> FP32 -> FP16.
                case DataType::FP8_E4M3:
                    return "__half(__nv_cvt_fp8_to_halfraw((" + expr + ").__x, __NV_E4M3))";
                case DataType::FP8_E5M2:
                    return "__half(__nv_cvt_fp8_to_halfraw((" + expr + ").__x, __NV_E5M2))";
                case DataType::UINT8:
                case DataType::INT8:
                case DataType::UINT16:
                case DataType::INT16:
                case DataType::UINT32:
                case DataType::INT32:
                case DataType::UINT64:
                case DataType::INT64:
                    // Exact through FP32: any integer FP32 must round (> 2^24) overflows FP16 anyway.
                    return "thor::rounding::toFp16(float(" + expr + "))";
                default:
                    break;
            }
            break;

        case DataType::BF16:
            switch (src_dtype) {
                case DataType::BOOLEAN:
                    return "thor::rounding::toBf16((" + expr + ") ? 1.0f : 0.0f)";
                case DataType::FP32:
                    return "thor::rounding::toBf16(" + expr + ")";
                case DataType::FP16:
                    return "thor::rounding::toBf16(float(" + expr + "))";
                case DataType::BF16:
                    return expr;
                case DataType::FP8_E4M3:
                case DataType::FP8_E5M2:
                    return "thor::rounding::toBf16(float(" + expr + "))";
                case DataType::UINT8:
                case DataType::INT8:
                case DataType::UINT16:
                case DataType::INT16:
                    return "thor::rounding::toBf16(float(" + expr + "))";  // exact in FP32
                // Wider integers round once, directly: going through FP32 would double-round above 2^24.
                case DataType::INT32:
                    return "__int2bfloat16_rn(" + expr + ")";
                case DataType::UINT32:
                    return "__uint2bfloat16_rn(" + expr + ")";
                case DataType::INT64:
                    return "__ll2bfloat16_rn(" + expr + ")";
                case DataType::UINT64:
                    return "__ull2bfloat16_rn(" + expr + ")";
                default:
                    break;
            }
            break;

        case DataType::FP8_E4M3:
            switch (src_dtype) {
                case DataType::FP32:
                    return "thor::rounding::toE4m3(" + expr + ")";
                case DataType::FP16:
                    return "thor::rounding::toE4m3(" + expr + ")";
                case DataType::BF16:
                    return "thor::rounding::toE4m3(float(" + expr + "))";
                case DataType::FP8_E4M3:
                    return expr;
                case DataType::BOOLEAN:
                    return "thor::rounding::toE4m3((" + expr + ") ? 1.0f : 0.0f)";
                case DataType::UINT8:
                case DataType::INT8:
                case DataType::UINT16:
                case DataType::INT16:
                case DataType::UINT32:
                case DataType::INT32:
                case DataType::UINT64:
                case DataType::INT64:
                    // Exact through FP32: integers FP32 must round (> 2^24) saturate FP8 anyway.
                    return "thor::rounding::toE4m3(float(" + expr + "))";
                case DataType::FP8_E5M2:
                    return "thor::rounding::toE4m3(float(" + expr + "))";
                default:
                    break;
            }
            break;

        case DataType::FP8_E5M2:
            switch (src_dtype) {
                case DataType::FP32:
                    return "thor::rounding::toE5m2(" + expr + ")";
                case DataType::FP16:
                    return "thor::rounding::toE5m2(" + expr + ")";
                case DataType::BF16:
                    return "thor::rounding::toE5m2(float(" + expr + "))";
                case DataType::FP8_E4M3:
                    return "thor::rounding::toE5m2(float(" + expr + "))";
                case DataType::FP8_E5M2:
                    return expr;
                case DataType::BOOLEAN:
                    return "thor::rounding::toE5m2((" + expr + ") ? 1.0f : 0.0f)";
                case DataType::UINT8:
                case DataType::INT8:
                case DataType::UINT16:
                case DataType::INT16:
                case DataType::UINT32:
                case DataType::INT32:
                case DataType::UINT64:
                case DataType::INT64:
                    // Exact through FP32: integers FP32 must round (> 2^24) saturate FP8 anyway.
                    return "thor::rounding::toE5m2(float(" + expr + "))";
                default:
                    break;
            }
            break;

        case DataType::BOOLEAN:
            switch (src_dtype) {
                case DataType::BOOLEAN:
                    return expr;
                case DataType::FP32:
                case DataType::FP16:
                case DataType::BF16:
                case DataType::FP8_E4M3:
                case DataType::FP8_E5M2:
                case DataType::UINT8:
                case DataType::INT8:
                case DataType::UINT16:
                case DataType::INT16:
                case DataType::UINT32:
                case DataType::INT32:
                case DataType::UINT64:
                case DataType::INT64:
                    return "((" + castScalarExpr(expr, src_dtype, DataType::FP32) + ") != 0.0f)";
                default:
                    break;
            }
            break;

        default:
            break;
    }

    throw runtime_error("Unsupported scalar cast in fused stage emitter from " + TensorDescriptor::getElementTypeName(src_dtype) + " to " +
                        TensorDescriptor::getElementTypeName(dst_dtype));
}

static std::string toFloatExpr(const std::string& expr, DataType src_dtype) { return castScalarExpr(expr, src_dtype, DataType::FP32); }

static std::string emitUnaryComputeExpr(ExprOp op, const std::string& x, DataType compute_dtype) {
    const std::string x_f = toFloatExpr(x, compute_dtype);

    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::CAST:
        case ExprOp::BROADCAST_TO:
            return x;

        case ExprOp::NEG:
            if (compute_dtype == DataType::FP32 || compute_dtype == DataType::FP16 || compute_dtype == DataType::BF16) {
                return "(-" + x + ")";
            }
            return castScalarExpr("(-" + x_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::ABS:
            return castScalarExpr("fabsf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::CEIL:
            return castScalarExpr("ceilf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::FLOOR:
            return castScalarExpr("floorf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ROUND:
            return castScalarExpr("roundf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::TRUNC:
            return castScalarExpr("truncf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::SIN:
            return castScalarExpr("sinf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::COS:
            return castScalarExpr("cosf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::TAN:
            return castScalarExpr("tanf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ASIN:
            return castScalarExpr("asinf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ACOS:
            return castScalarExpr("acosf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ATAN:
            return castScalarExpr("atanf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::SINH:
            return castScalarExpr("sinhf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::COSH:
            return castScalarExpr("coshf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ASINH:
            return castScalarExpr("asinhf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ACOSH:
            return castScalarExpr("acoshf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ATANH:
            return castScalarExpr("atanhf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ERF:
            return castScalarExpr("erff(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ERFC:
            return castScalarExpr("erfcf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ERFCX:
            return castScalarExpr("erfcxf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ERFINV:
            return castScalarExpr("erfinvf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::ERFCINV:
            return castScalarExpr("erfcinvf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::TGAMMA:
            return castScalarExpr("tgammaf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::LGAMMA:
            return castScalarExpr("lgammaf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::DIGAMMA:
            return castScalarExpr("thor::math::digamma(" + x_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::EXP:
            return castScalarExpr("expf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::EXPM1: {
            if (compute_dtype == DataType::FP32) {
                return "expm1f(" + x + ")";
            }
            if (compute_dtype == DataType::FP16) {
                return "thor::rounding::toFp16(expm1f(float(" + x + ")))";
            }
            return castScalarExpr("expm1f(" + x_f + ")", DataType::FP32, compute_dtype);
        }
        case ExprOp::EXP2:
            return castScalarExpr("exp2f(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::EXP10:
            return castScalarExpr("exp10f(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::LN:
            return castScalarExpr("logf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::LOG1P: {
            if (compute_dtype == DataType::FP32) {
                return "log1pf(" + x + ")";
            }
            if (compute_dtype == DataType::FP16) {
                return "thor::rounding::toFp16(log1pf(float(" + x + ")))";
            }
            return castScalarExpr("log1pf(" + x_f + ")", DataType::FP32, compute_dtype);
        }
        case ExprOp::LOG2:
            return castScalarExpr("log2f(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::LOG10:
            return castScalarExpr("log10f(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::SQRT:
            return castScalarExpr("sqrtf(" + x_f + ")", DataType::FP32, compute_dtype);
        case ExprOp::TANH: {
            if (compute_dtype == DataType::FP32) {
                return "tanhf(" + x + ")";
            }
            // In FP32 and rounded once, as every other transcendental here (FP16's htanh is a half-precision approximation).
            return castScalarExpr("tanhf(" + x_f + ")", DataType::FP32, compute_dtype);
        }
        case ExprOp::SIGMOID: {
            // Thor's logistic (thor/Math.h): in FP32 and rounded once, as every transcendental here.
            if (compute_dtype == DataType::FP32) {
                return "thor::math::sigmoid(" + x + ")";
            }
            if (compute_dtype == DataType::FP16) {
                return "thor::rounding::toFp16(thor::math::sigmoid(float(" + x + ")))";
            }
            return castScalarExpr("thor::math::sigmoid(" + x_f + ")", DataType::FP32, compute_dtype);
        }
        case ExprOp::NORMCDF: {
            // Thor's Phi (thor/Math.h), not CUDA's normcdff.
            if (compute_dtype == DataType::FP32) {
                return "thor::math::normcdf(" + x + ")";
            }
            if (compute_dtype == DataType::FP16) {
                return "thor::rounding::toFp16(thor::math::normcdf(float(" + x + ")))";
            }
            return castScalarExpr("thor::math::normcdf(" + x_f + ")", DataType::FP32, compute_dtype);
        }
        case ExprOp::LOGICAL_NOT:
            if (compute_dtype == DataType::BOOLEAN) {
                return "(!" + x + ")";
            }
            return "!(" + x_f + " != 0.0f)";

        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return x;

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
        case ExprOp::WHERE:
        case ExprOp::ROPE:
        case ExprOp::SOFTMAX:
        case ExprOp::FILL:
        case ExprOp::STRIDED_VIEW_BACKWARD:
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
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
        case ExprOp::SEGMENTED_SCAN:
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
        case ExprOp::SEGMENTED_BROADCAST:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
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
        case ExprOp::SCALE_GRADIENT:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
            throw runtime_error("Unsupported unary op in fused stage emitter.");
    }
    throwExprOpOutsideEnum(op, "emitUnaryComputeExpr");
}

static std::string emitBinaryComputeExpr(ExprOp op, const std::string& a, const std::string& b, DataType compute_dtype) {
    const std::string a_f = toFloatExpr(a, compute_dtype);
    const std::string b_f = toFloatExpr(b, compute_dtype);

    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::ADD:
            if (compute_dtype == DataType::FP32 || compute_dtype == DataType::FP16 || compute_dtype == DataType::BF16) {
                return "(" + a + " + " + b + ")";
            }
            return castScalarExpr("(" + a_f + " + " + b_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::SUB:
            if (compute_dtype == DataType::FP32 || compute_dtype == DataType::FP16 || compute_dtype == DataType::BF16 ||
                compute_dtype == DataType::UINT32 || compute_dtype == DataType::UINT64) {
                return "(" + a + " - " + b + ")";
            }
            return castScalarExpr("(" + a_f + " - " + b_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::MUL:
            if (compute_dtype == DataType::FP32 || compute_dtype == DataType::FP16 || compute_dtype == DataType::BF16) {
                return "(" + a + " * " + b + ")";
            }
            return castScalarExpr("(" + a_f + " * " + b_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::DIV:
            if (compute_dtype == DataType::FP32 || compute_dtype == DataType::FP16 || compute_dtype == DataType::BF16) {
                return "(" + a + " / " + b + ")";
            }
            return castScalarExpr("(" + a_f + " / " + b_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::POW:
            return castScalarExpr("powf(" + a_f + ", " + b_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::MIN:
            return castScalarExpr("fminf(" + a_f + ", " + b_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::MAX:
            return castScalarExpr("fmaxf(" + a_f + ", " + b_f + ")", DataType::FP32, compute_dtype);

        case ExprOp::EQUAL:
            return "(" + a_f + " == " + b_f + ")";
        case ExprOp::NOT_EQUAL:
            return "(" + a_f + " != " + b_f + ")";
        case ExprOp::LESS:
            return "(" + a_f + " < " + b_f + ")";
        case ExprOp::LESS_EQUAL:
            return "(" + a_f + " <= " + b_f + ")";
        case ExprOp::GREATER:
            return "(" + a_f + " > " + b_f + ")";
        case ExprOp::GREATER_EQUAL:
            return "(" + a_f + " >= " + b_f + ")";
        case ExprOp::LOGICAL_AND:
            if (compute_dtype == DataType::BOOLEAN) {
                return "(" + a + " && " + b + ")";
            }
            return "((" + a_f + " != 0.0f) && (" + b_f + " != 0.0f))";
        case ExprOp::LOGICAL_OR:
            if (compute_dtype == DataType::BOOLEAN) {
                return "(" + a + " || " + b + ")";
            }
            return "((" + a_f + " != 0.0f) || (" + b_f + " != 0.0f))";

        case ExprOp::MIN_GRAD_LEFT:
            return castScalarExpr(
                "((" + a_f + " < " + b_f + ") ? 1.0f : ((" + a_f + " > " + b_f + ") ? 0.0f : 0.5f))", DataType::FP32, compute_dtype);

        case ExprOp::MIN_GRAD_RIGHT:
            return castScalarExpr(
                "((" + a_f + " > " + b_f + ") ? 1.0f : ((" + a_f + " < " + b_f + ") ? 0.0f : 0.5f))", DataType::FP32, compute_dtype);

        case ExprOp::MAX_GRAD_LEFT:
            return castScalarExpr(
                "((" + a_f + " > " + b_f + ") ? 1.0f : ((" + a_f + " < " + b_f + ") ? 0.0f : 0.5f))", DataType::FP32, compute_dtype);

        case ExprOp::MAX_GRAD_RIGHT:
            return castScalarExpr(
                "((" + a_f + " < " + b_f + ") ? 1.0f : ((" + a_f + " > " + b_f + ") ? 0.0f : 0.5f))", DataType::FP32, compute_dtype);

        case ExprOp::SCALE_GRADIENT:
            // The value itself: the scale acts on the gradient only (AutoDiffVjp).
            return a;

        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            // Scalar paths only: the node's compute dtype is FP32, which keeps a stage holding it off the packed
            // 16-bit paths, and it is not in the float2 / logical-transpose vector lists.
            return castScalarExpr(std::string(stochasticRoundDeviceFunction(Expression::stochasticRoundTarget(op))) + "(" + a_f + ", " +
                                      b_f + ")",
                                  DataType::FP32,
                                  compute_dtype);

        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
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
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD:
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
        case ExprOp::DROPOUT:
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD:
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD:
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD:
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS:
            throw runtime_error("Unsupported binary op in fused stage emitter.");
    }
    throwExprOpOutsideEnum(op, "emitBinaryComputeExpr");
}

std::string emitFp32UnaryComputeExpr(ExprOp op, const std::string& x) { return emitUnaryComputeExpr(op, x, DataType::FP32); }

std::string emitFp32BinaryComputeExpr(ExprOp op, const std::string& a, const std::string& b) {
    return emitBinaryComputeExpr(op, a, b, DataType::FP32);
}

static std::string emitWhereComputeExpr(const std::string& cond, const std::string& true_value, const std::string& false_value) {
    return "(" + cond + " ? " + true_value + " : " + false_value + ")";
}

// An elementwise op's value in its compute dtype (WHERE, a binary op or a unary op), or nullopt for any other op.
// `operand(child, dtype)` gives an operand's value in a dtype. An index-aware emitter writes an operand's declarations
// into the kernel as it gives its value, so the operands are asked for in a stated order: the last operand first. That is
// the order GCC builds have always given these kernels; C++ left it to the compiler while the operands were emitted
// inside one argument list (clang went first to last). Used by emitIndexMappedScalarValue,
// emitTiledLogicalTransposeConsumerScalarValue and, for binary and unary ops, emitScalarValueAtIndex.
static std::optional<std::string> emitIndexAwareScalarElementwiseExpr(const ExprNode& n,
                                                                      DataType compute_dtype,
                                                                      const std::function<std::string(uint32_t, DataType)>& operand) {
    if (n.op == ExprOp::WHERE) {
        const std::string false_value = operand(n.aux, compute_dtype);
        const std::string true_value = operand(n.rhs, compute_dtype);
        const std::string condition = operand(n.lhs, DataType::BOOLEAN);
        return emitWhereComputeExpr(condition, true_value, false_value);
    }
    if (Expression::isBinaryOp(n.op)) {
        const std::string rhs = operand(n.rhs, compute_dtype);
        const std::string lhs = operand(n.lhs, compute_dtype);
        return emitBinaryComputeExpr(n.op, lhs, rhs, compute_dtype);
    }
    if (Expression::isUnaryOp(n.op)) {
        return emitUnaryComputeExpr(n.op, operand(n.lhs, compute_dtype), compute_dtype);
    }
    return std::nullopt;
}

// The value v takes when held in dtype, by Thor's rounding rules (Rounding.h: through FP32, round to nearest even, FP8
// satfinite), or nullopt for a dtype constant folding does not go through (integers, booleans, FP64): such a node is left
// to the device, whose casts and integer arithmetic are not real arithmetic.
static std::optional<double> constantHeldIn(DataType dtype, double v) {
    switch (dtype) {
        case DataType::FP32:
            return static_cast<double>(thor::rounding::toFp32(v));
        case DataType::FP16:
            return static_cast<double>(__half2float(thor::rounding::toFp16(v)));
        case DataType::BF16:
            return static_cast<double>(__bfloat162float(thor::rounding::toBf16(v)));
        case DataType::FP8_E4M3:
            return static_cast<double>(static_cast<float>(thor::rounding::toE4m3(v)));
        case DataType::FP8_E5M2:
            return static_cast<double>(static_cast<float>(thor::rounding::toE5m2(v)));
        default:
            return std::nullopt;
    }
}

// A constant subexpression's value as the device would compute it: a leaf constant is its literal held in its output
// dtype; an op rounds each operand to its compute dtype, computes, and holds the result in its compute dtype (the dtype
// a non-leaf value is emitted in, emittedScalarNodeValueDType). For + - * / of operands of at most 24 significand bits,
// computing in double and rounding once to the target gives the correctly rounded result, so this is the device's value
// to the bit (round to nearest; a fold has no stochastic rounding). Before, folding computed in double regardless of
// dtypes: fill(0.1, BF16) + fill(0.2, BF16) folded to 0.3 where the device computes 0.30029296875, and an INT32 fill of
// 2.7 reached an FP32 consumer as 2.7.
static std::optional<double> foldEmitterConstant(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Node index out of range in constant emitter query.");
    }
    const ExprNode& n = expr.nodes[node_idx];
    const std::optional<DataType> held = Expression::isLeafOp(n.op) ? n.output_dtype : n.compute_dtype;
    if (!held.has_value()) {
        return std::nullopt;
    }
    const auto operand = [&](uint32_t child) -> std::optional<double> {
        const std::optional<double> value = foldEmitterConstant(expr, child);
        return value.has_value() ? constantHeldIn(held.value(), value.value()) : std::nullopt;
    };
    switch (n.op) {
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:
            return constantHeldIn(held.value(), n.scalar_fp);
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return operand(n.lhs);
        case ExprOp::NEG: {
            const std::optional<double> value = operand(n.lhs);
            return value.has_value() ? constantHeldIn(held.value(), -value.value()) : std::nullopt;
        }
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV: {
            const std::optional<double> lhs = operand(n.lhs);
            const std::optional<double> rhs = lhs.has_value() ? operand(n.rhs) : std::nullopt;
            if (!rhs.has_value()) {
                return std::nullopt;
            }
            const double l = lhs.value();
            const double r = rhs.value();
            const double exact = n.op == ExprOp::ADD ? l + r : n.op == ExprOp::SUB ? l - r : n.op == ExprOp::MUL ? l * r : l / r;
            return constantHeldIn(held.value(), exact);
        }
        default:
            return std::nullopt;
    }
}

bool tryGetEmitterConstantValue(const PhysicalExpression& expr, uint32_t node_idx, double& value) {
    const std::optional<double> folded = foldEmitterConstant(expr, node_idx);
    if (folded.has_value()) {
        value = folded.value();
    }
    return folded.has_value();
}

static bool isEmitterConstantZero(const PhysicalExpression& expr, uint32_t node_idx) {
    double value = 0.0;
    return tryGetEmitterConstantValue(expr, node_idx, value) && value == 0.0;
}

static bool isEmitterConstantOne(const PhysicalExpression& expr, uint32_t node_idx) {
    double value = 0.0;
    return tryGetEmitterConstantValue(expr, node_idx, value) && value == 1.0;
}

bool tryGetEmitterAliasSource(const PhysicalExpression& expr, uint32_t node_idx, uint32_t& source_idx) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Node index out of range in emitter alias query.");
    }

    const ExprNode& n = expr.nodes[node_idx];
    switch (n.op) {
        case ExprOp::RESHAPE:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            source_idx = n.lhs;
            return true;
        case ExprOp::ADD:
            if (isEmitterConstantZero(expr, n.lhs)) {
                source_idx = n.rhs;
                return true;
            }
            if (isEmitterConstantZero(expr, n.rhs)) {
                source_idx = n.lhs;
                return true;
            }
            return false;
        case ExprOp::SUB:
            if (isEmitterConstantZero(expr, n.rhs)) {
                source_idx = n.lhs;
                return true;
            }
            return false;
        case ExprOp::MUL:
            if (isEmitterConstantOne(expr, n.lhs)) {
                source_idx = n.rhs;
                return true;
            }
            if (isEmitterConstantOne(expr, n.rhs)) {
                source_idx = n.lhs;
                return true;
            }
            return false;
        case ExprOp::DIV:
            if (isEmitterConstantOne(expr, n.rhs)) {
                source_idx = n.lhs;
                return true;
            }
            return false;
        default:
            return false;
    }
}

DataType emittedScalarNodeValueDType(const ExprNode& node) {
    if (Expression::isLeafOp(node.op)) {
        return requireNodeOutputDType(node);
    }
    return requireNodeComputeDType(node);
}

DataType tiledLogicalTransposeFrontierStorageDType(const PhysicalExpression& expr, uint32_t frontier_idx) {
    if (frontier_idx >= expr.nodes.size()) {
        throw runtime_error("Tiled logical-transpose frontier index out of range while selecting storage dtype.");
    }
    const ExprNode& frontier = expr.nodes[frontier_idx];
    if (frontier.op != ExprOp::TRANSPOSE) {
        throw runtime_error("Tiled logical-transpose frontier storage dtype requested for a non-transpose node.");
    }
    return requireNodeOutputDType(frontier);
}

std::string emitResolvedScalarValueExpr(const PhysicalExpression& expr, uint32_t node_idx, DataType target_dtype) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Node index out of range in resolved scalar emitter query.");
    }

    double constant_value = 0.0;
    if (tryGetEmitterConstantValue(expr, node_idx, constant_value)) {
        return castScalarExpr(emitScalarFpLiteral(constant_value), DataType::FP32, target_dtype);
    }

    uint32_t source_idx = UINT32_MAX;
    if (tryGetEmitterAliasSource(expr, node_idx, source_idx)) {
        return emitResolvedScalarValueExpr(expr, source_idx, target_dtype);
    }

    const DataType source_dtype = emittedScalarNodeValueDType(expr.nodes[node_idx]);
    return castScalarExpr(CudaSourceEmitter::ref(node_idx), source_dtype, target_dtype);
}

bool shouldEmitScalarNodeDefinition(const PhysicalExpression& expr, uint32_t node_idx) {
    double constant_value = 0.0;
    if (tryGetEmitterConstantValue(expr, node_idx, constant_value)) {
        return false;
    }

    uint32_t source_idx = UINT32_MAX;
    if (tryGetEmitterAliasSource(expr, node_idx, source_idx)) {
        return false;
    }

    return true;
}

static std::string ropeAxisCoordVar(uint32_t axis) { return "c_" + std::to_string(axis); }
static std::string ropeAxisDimVar(uint32_t axis) { return "out_dim_" + std::to_string(axis); }

static void emitScalarAliasNode(
    std::ostringstream& ss, const PhysicalExpression& expr, uint32_t node_idx, uint32_t source_node_idx, const std::string& indent) {
    const DataType emitted_dtype = emittedScalarNodeValueDType(expr.nodes[node_idx]);
    const std::string output_type = scalarStorageType(emitted_dtype);
    ss << indent << "const " << output_type << " t" << node_idx << " = "
       << emitResolvedScalarValueExpr(expr, source_node_idx, emitted_dtype) << ";\n";
}

std::unordered_set<uint32_t> collectIndexAwareInputNodesToSkipForFlatOutput(const PhysicalExpression& expr,
                                                                            const std::vector<CompiledStageOutput>& outputs) {
    std::unordered_set<uint32_t> reachable;
    std::unordered_set<uint32_t> ordinary_required;
    for (const CompiledStageOutput& output : outputs) {
        if (output.local_node_idx >= expr.nodes.size()) {
            throw runtime_error("Fused output local_node_idx out of range while collecting index-aware input skips.");
        }
        collectRequiredNodes(expr, output.local_node_idx, reachable);
        collectRequiredNodesExcludingIndexAwareChildren(expr, output.local_node_idx, ordinary_required);
    }

    std::unordered_set<uint32_t> index_aware_required;
    for (uint32_t node_idx : reachable) {
        const ExprNode& node = expr.nodes.at(node_idx);
        if (node.op == ExprOp::STRIDED_VIEW_BACKWARD) {
            if (node.lhs >= expr.nodes.size()) {
                throw runtime_error("strided_view_backward node has invalid lhs while collecting index-aware input skips.");
            }
            collectRequiredNodes(expr, node.lhs, index_aware_required);
            continue;
        }
        if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
            if (node.rope_position_ids_node >= expr.nodes.size()) {
                throw runtime_error("RoPE node has invalid position ids while collecting index-aware input skips.");
            }
            collectRequiredNodes(expr, node.rope_position_ids_node, index_aware_required);
        }
    }

    std::unordered_set<uint32_t> skip;
    for (uint32_t node_idx : index_aware_required) {
        if (!ordinary_required.contains(node_idx)) {
            // STRIDED_VIEW_BACKWARD and explicit-position RoPE both consume one
            // dependency in a derived index domain rather than the ordinary
            // output-flat-index domain. Nodes reachable only through one of
            // those structural children must be emitted by that op's
            // index-aware emitter, not by the ordinary flat emitter.
            skip.insert(node_idx);
        }
    }
    return skip;
}

static uint64_t productDims(const std::vector<uint64_t>& dims) {
    uint64_t result = 1;
    for (uint64_t dim : dims) {
        result *= dim;
    }
    return result;
}

static std::vector<uint64_t> packedStrides(const std::vector<uint64_t>& dims) {
    std::vector<uint64_t> strides(dims.size(), 1ULL);
    uint64_t running = 1ULL;
    for (size_t i = dims.size(); i-- > 0;) {
        strides[i] = running;
        running *= dims[i];
    }
    return strides;
}

static std::vector<size_t> stridedViewBackwardStorageAxisOrder(const ExprNode& node) {
    if (node.view_dims.empty() || node.view_dims.size() != node.view_strides.size()) {
        throw std::runtime_error("strided_view_backward requires view dimensions and strides with the same non-zero rank.");
    }
    std::vector<size_t> axes(node.view_dims.size());
    std::iota(axes.begin(), axes.end(), 0);
    std::sort(axes.begin(), axes.end(), [&](size_t lhs, size_t rhs) {
        if (node.view_strides[lhs] != node.view_strides[rhs]) {
            return node.view_strides[lhs] > node.view_strides[rhs];
        }
        // A size-one axis consumes no storage span. When two axes have the same
        // stride, decode the expanding axis first so the size-one coordinate is
        // evaluated only after the residual has fallen below that stride.
        const bool lhs_expands = node.view_dims[lhs] > 1;
        const bool rhs_expands = node.view_dims[rhs] > 1;
        if (lhs_expands != rhs_expands) return lhs_expands;
        return lhs < rhs;
    });
    return axes;
}

std::string nextIndexMappedSuffix(uint32_t node_idx, const std::string& emission_scope, uint32_t& counter) {
    return emission_scope + "_im" + std::to_string(node_idx) + "_" + std::to_string(counter++);
}

std::string nextIndexMappedSuffix(uint32_t node_idx, uint32_t& counter) {
    return nextIndexMappedSuffix(node_idx, "", counter);
}

static void emitBroadcastOffsetForDomain(std::ostringstream& ss,
                                         const std::vector<uint64_t>& input_dims,
                                         const std::vector<uint64_t>& domain_dims,
                                         const std::string& idx_expr,
                                         const std::string& offset_var,
                                         const std::string& indent,
                                         bool use_uint32_index_math) {
    const std::string index_type = emittedIndexType(use_uint32_index_math);

    if (input_dims.empty() || productDims(input_dims) == 1ULL) {
        ss << indent << "const " << index_type << " " << offset_var << " = " << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
        return;
    }

    if (input_dims == domain_dims) {
        ss << indent << "const " << index_type << " " << offset_var << " = " << idx_expr << ";\n";
        return;
    }

    if (input_dims.size() > domain_dims.size()) {
        throw runtime_error("Index-mapped fused transpose input rank exceeds its evaluation domain rank.");
    }

    const std::vector<uint64_t> domain_strides = packedStrides(domain_dims);
    const std::vector<uint64_t> input_strides = packedStrides(input_dims);
    const size_t rank_delta = domain_dims.size() - input_dims.size();

    ss << indent << index_type << " " << offset_var << " = " << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
    for (size_t axis = 0; axis < domain_dims.size(); ++axis) {
        if (axis < rank_delta) {
            continue;
        }

        const size_t input_axis = axis - rank_delta;
        const uint64_t input_dim = input_dims[input_axis];
        if (input_dim == 1ULL) {
            continue;
        }
        if (input_dim != domain_dims[axis]) {
            throw runtime_error("Index-mapped fused transpose input shape is not broadcast-compatible with its evaluation domain.");
        }

        const std::string coord = offset_var + "_c" + std::to_string(axis);
        std::string coord_expr;
        if (domain_strides[axis] == 1ULL) {
            coord_expr = idx_expr;
        } else if (isPowerOfTwo(domain_strides[axis])) {
            coord_expr = "(" + idx_expr + " >> " + std::to_string(log2Exact(domain_strides[axis])) + ")";
        } else {
            coord_expr = "(" + idx_expr + " / " + emitUnsignedLiteral(domain_strides[axis], use_uint32_index_math) + ")";
        }

        if (domain_dims[axis] != 1ULL) {
            if (isPowerOfTwo(domain_dims[axis])) {
                coord_expr = "(" + coord_expr + " & " + emitUnsignedLiteral(domain_dims[axis] - 1ULL, use_uint32_index_math) + ")";
            } else {
                coord_expr = "(" + coord_expr + " % " + emitUnsignedLiteral(domain_dims[axis], use_uint32_index_math) + ")";
            }
        } else {
            coord_expr = emitUnsignedLiteral(0, use_uint32_index_math);
        }

        ss << indent << "const " << index_type << " " << coord << " = " << coord_expr << ";\n";
        if (input_strides[input_axis] == 1ULL) {
            ss << indent << offset_var << " += " << coord << ";\n";
        } else if (isPowerOfTwo(input_strides[input_axis])) {
            ss << indent << offset_var << " += (" << coord << " << " << std::to_string(log2Exact(input_strides[input_axis])) << ");\n";
        } else {
            ss << indent << offset_var << " += " << coord << " * " << emitUnsignedLiteral(input_strides[input_axis], use_uint32_index_math)
               << ";\n";
        }
    }
}

static std::string emitTransposeSourceIndexForDomain(std::ostringstream& ss,
                                                     const std::vector<uint64_t>& transposed_dims,
                                                     const std::string& idx_expr,
                                                     const std::string& var_name,
                                                     const std::string& indent,
                                                     bool use_uint32_index_math) {
    if (transposed_dims.size() < 2) {
        throw runtime_error("Index-mapped fused transpose requires rank >= 2.");
    }

    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const uint64_t num_rows = transposed_dims[transposed_dims.size() - 1];
    const uint64_t num_cols = transposed_dims[transposed_dims.size() - 2];
    const uint64_t matrix_elems = num_rows * num_cols;
    const std::string num_rows_lit = emitUnsignedLiteral(num_rows, use_uint32_index_math);
    const std::string num_cols_lit = emitUnsignedLiteral(num_cols, use_uint32_index_math);
    const std::string matrix_elems_lit = emitUnsignedLiteral(matrix_elems, use_uint32_index_math);

    ss << indent << "const " << index_type << " " << var_name << "_matrix = " << idx_expr << " % " << matrix_elems_lit << ";\n";
    ss << indent << "const " << index_type << " " << var_name << "_batch = " << idx_expr << " - " << var_name << "_matrix;\n";
    ss << indent << "const " << index_type << " " << var_name << "_out_row = " << var_name << "_matrix / " << num_rows_lit << ";\n";
    ss << indent << "const " << index_type << " " << var_name << "_out_col = " << var_name << "_matrix % " << num_rows_lit << ";\n";
    ss << indent << "const " << index_type << " " << var_name << " = " << var_name << "_batch + " << var_name << "_out_col * "
       << num_cols_lit << " + " << var_name << "_out_row;\n";
    return var_name;
}


// Decodes a row-major index over `dims` into per-axis coordinates. The index must lie in
// [0, prod(dims)), so the outermost non-unit coordinate is the remaining quotient itself (no
// modulo) and nothing is divided past the outermost coordinate that is needed. Each non-unit
// axis inside that costs one division by a constant (a shift for powers of two); its coordinate
// is the remainder recovered with a multiply-subtract. Size-1 axes decode to the literal 0.
// Only axes marked in `needed` are materialized (all when `needed` is empty); the others are
// returned as empty strings.
static std::vector<std::string> emitRowMajorCoordinateDecode(std::ostringstream& ss,
                                                            const std::vector<uint64_t>& dims,
                                                            const std::string& idx_expr,
                                                            const std::string& prefix,
                                                            const std::string& indent,
                                                            bool use_uint32_index_math,
                                                            const std::vector<bool>& needed = {}) {
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const size_t rank = dims.size();
    const auto is_needed = [&](size_t axis) { return needed.empty() || needed.at(axis); };
    std::vector<std::string> coords(rank);
    size_t outermost_non_unit = rank;
    size_t outermost_needed = rank;
    for (size_t axis = rank; axis-- > 0;) {
        if (dims[axis] == 0) {
            throw runtime_error("Index-mapped coordinate decode does not support zero-sized dimensions.");
        }
        if (dims[axis] == 1ULL) {
            if (is_needed(axis)) coords[axis] = emitUnsignedLiteral(0, use_uint32_index_math);
            continue;
        }
        outermost_non_unit = axis;
        if (is_needed(axis)) outermost_needed = axis;
    }
    if (outermost_needed == rank) {
        return coords;
    }

    const bool simple_idx = std::all_of(
        idx_expr.begin(), idx_expr.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; });
    std::string residual = simple_idx ? idx_expr : "(" + idx_expr + ")";
    for (size_t axis = rank; axis-- > outermost_needed;) {
        const uint64_t dim = dims[axis];
        if (dim == 1ULL) {
            continue;
        }
        const std::string coord = prefix + "_c" + std::to_string(axis);
        if (axis == outermost_non_unit) {
            coords[axis] = residual;
            break;
        }
        if (axis == outermost_needed) {
            // Last coordinate needed: its remainder alone, no quotient for further axes.
            const std::string remainder = isPowerOfTwo(dim)
                                              ? residual + " & " + emitUnsignedLiteral(dim - 1ULL, use_uint32_index_math)
                                              : residual + " % " + emitUnsignedLiteral(dim, use_uint32_index_math);
            ss << indent << "const " << index_type << " " << coord << " = " << remainder << ";\n";
            coords[axis] = coord;
            break;
        }
        const std::string quotient = prefix + "_q" + std::to_string(axis);
        if (isPowerOfTwo(dim)) {
            ss << indent << "const " << index_type << " " << quotient << " = " << residual << " >> " << log2Exact(dim) << ";\n";
            if (is_needed(axis)) {
                ss << indent << "const " << index_type << " " << coord << " = " << residual << " & "
                   << emitUnsignedLiteral(dim - 1ULL, use_uint32_index_math) << ";\n";
                coords[axis] = coord;
            }
        } else {
            const std::string dim_lit = emitUnsignedLiteral(dim, use_uint32_index_math);
            ss << indent << "const " << index_type << " " << quotient << " = " << residual << " / " << dim_lit << ";\n";
            if (is_needed(axis)) {
                ss << indent << "const " << index_type << " " << coord << " = " << residual << " - " << quotient << " * " << dim_lit
                   << ";\n";
                coords[axis] = coord;
            }
        }
        residual = quotient;
    }
    return coords;
}

// Sum of coord * stride over the axes with a coordinate and a non-zero stride.
static std::string stridedOffsetExpr(const std::vector<std::string>& coords,
                                     const std::vector<uint64_t>& strides,
                                     uint64_t base,
                                     bool use_uint32_index_math) {
    std::string expr;
    const auto append = [&](const std::string& term) { expr += (expr.empty() ? "" : " + ") + term; };
    if (base != 0ULL) append(emitUnsignedLiteral(base, use_uint32_index_math));
    for (size_t axis = 0; axis < coords.size(); ++axis) {
        const uint64_t stride = strides.at(axis);
        if (coords[axis].empty() || stride == 0ULL || coords[axis] == emitUnsignedLiteral(0, use_uint32_index_math)) {
            continue;
        }
        if (stride == 1ULL) {
            append(coords[axis]);
        } else if (isPowerOfTwo(stride)) {
            append("(" + coords[axis] + " << " + std::to_string(log2Exact(stride)) + ")");
        } else {
            append(coords[axis] + " * " + emitUnsignedLiteral(stride, use_uint32_index_math));
        }
    }
    return expr.empty() ? emitUnsignedLiteral(0, use_uint32_index_math) : expr;
}

static uint64_t normalizedTakeAlongAxisForEmitter(const ExprNode& node, uint64_t rank) {
    if (rank == 0) {
        throw runtime_error("take_along_axis requires a non-scalar tensor.");
    }
    const uint64_t encoded_axis = node.reduction_axes.empty() ? UINT64_MAX : node.reduction_axes.front();
    if (encoded_axis == UINT64_MAX) {
        return rank - 1;
    }
    if (encoded_axis >= rank) {
        throw runtime_error("take_along_axis axis is out of range for the input rank.");
    }
    return encoded_axis;
}

static uint64_t validateTakeAlongAxisShapes(const ExprNode& node,
                                           const std::vector<uint64_t>& input_dims,
                                           const std::vector<uint64_t>& indices_dims) {
    if (input_dims.empty() || indices_dims.empty()) {
        throw runtime_error("take_along_axis requires non-scalar input and indices tensors.");
    }
    if (input_dims.size() != indices_dims.size()) {
        throw runtime_error("take_along_axis input and indices tensors must have the same rank.");
    }

    const uint64_t axis = normalizedTakeAlongAxisForEmitter(node, input_dims.size());
    for (size_t i = 0; i < input_dims.size(); ++i) {
        if (i != axis && input_dims[i] != indices_dims[i]) {
            throw runtime_error("take_along_axis input and indices dimensions must match except along the gather axis.");
        }
        if (input_dims[i] == 0 || indices_dims[i] == 0) {
            throw runtime_error("take_along_axis does not support zero-sized dimensions.");
        }
    }
    return axis;
}

// take_along_axis out-of-range semantics. Indices are unsigned (UINT32/UINT64), so the only
// invalid index is one at or past the gather-axis length; such an element reads 0, as an
// out-of-vocabulary EMBEDDING_LOOKUP row does. The bound is checked on the full-width index,
// before it narrows to the kernel index type (a UINT64 index of 2^32 + 1 must not wrap to 1),
// and the gather coordinate of an out-of-range element is 0, so no lane ever reads outside
// the source. The caller selects the zero with the returned in-range flag.
struct TakeAlongAxisGatherIndex {
    std::string coordinate;
    std::string in_range;
};

static TakeAlongAxisGatherIndex emitTakeAlongAxisGatherIndex(std::ostringstream& ss,
                                                             const std::string& selected_value,
                                                             DataType selected_dtype,
                                                             uint64_t axis_dim,
                                                             const std::string& coordinate_var,
                                                             const std::string& in_range_var,
                                                             const std::string& indent,
                                                             bool use_uint32_index_math) {
    const bool narrow_index = isIntegralScalarCastDType(selected_dtype) && selected_dtype != DataType::UINT64 &&
                              selected_dtype != DataType::INT64;
    const bool compare_in_uint32 = use_uint32_index_math && narrow_index && fitsInUInt32(axis_dim);
    const DataType compare_dtype = compare_in_uint32 ? DataType::UINT32 : DataType::UINT64;
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const std::string raw_var = coordinate_var + "_raw";
    ss << indent << "const " << scalarStorageType(compare_dtype) << " " << raw_var << " = "
       << castScalarExpr(selected_value, selected_dtype, compare_dtype) << ";\n";
    ss << indent << "const bool " << in_range_var << " = " << raw_var << " < " << emitUnsignedLiteral(axis_dim, compare_in_uint32)
       << ";\n";
    const std::string narrowed = compare_in_uint32 == use_uint32_index_math ? raw_var : "static_cast<" + index_type + ">(" + raw_var + ")";
    ss << indent << "const " << index_type << " " << coordinate_var << " = " << in_range_var << " ? " << narrowed << " : "
       << emitUnsignedLiteral(0, use_uint32_index_math) << ";\n";
    return {coordinate_var, in_range_var};
}

// Logical (dense row-major) index into the take_along_axis input for the element at idx_expr in
// the indices domain: the indices coordinates with the gathered index on the gather axis. Returns
// the in-range flag of the gathered index (see emitTakeAlongAxisGatherIndex).
static std::string emitTakeAlongAxisSourceIndexForDomain(std::ostringstream& ss,
                                                         const ExprNode& node,
                                                         const std::vector<uint64_t>& input_dims,
                                                         const std::vector<uint64_t>& indices_dims,
                                                         const std::string& idx_expr,
                                                         const std::string& selected_index_expr,
                                                         DataType selected_index_dtype,
                                                         const std::string& var_name,
                                                         const std::string& indent,
                                                         bool use_uint32_index_math) {
    const uint64_t axis = validateTakeAlongAxisShapes(node, input_dims, indices_dims);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    std::vector<bool> needed(indices_dims.size(), true);
    needed[axis] = false;
    std::vector<std::string> coords =
        emitRowMajorCoordinateDecode(ss, indices_dims, idx_expr, var_name, indent, use_uint32_index_math, needed);
    const TakeAlongAxisGatherIndex gather = emitTakeAlongAxisGatherIndex(ss,
                                                                         selected_index_expr,
                                                                         selected_index_dtype,
                                                                         input_dims[axis],
                                                                         var_name + "_gather",
                                                                         var_name + "_in_range",
                                                                         indent,
                                                                         use_uint32_index_math);
    coords[axis] = gather.coordinate;
    ss << indent << "const " << index_type << " " << var_name << " = "
       << stridedOffsetExpr(coords, packedStrides(input_dims), 0, use_uint32_index_math) << ";\n";
    return gather.in_range;
}

static std::optional<size_t> findUsedInputSlotIndex(const SpecializedBroadcastGroup* group, uint32_t input_slot) {
    if (group == nullptr) {
        return std::nullopt;
    }
    for (size_t i = 0; i < group->used_input_slots.size(); ++i) {
        if (group->used_input_slots[i] == input_slot) {
            return i;
        }
    }
    return std::nullopt;
}

static const std::vector<uint64_t>& usedInputVisibleDims(const SpecializedBroadcastGroup& group, size_t used_i) {
    if (used_i >= group.used_input_visible_dims.size() || used_i >= group.used_input_visible_strides.size()) {
        throw runtime_error("Index-aware input storage mapping is missing visible input layout metadata.");
    }
    const std::vector<uint64_t>& dims = group.used_input_visible_dims[used_i];
    if (dims.size() != group.used_input_visible_strides[used_i].size()) {
        throw runtime_error("Index-aware input storage mapping requires visible dimensions and strides with the same rank.");
    }
    return dims;
}

static bool visibleStridesArePacked(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& strides) {
    uint64_t expected_stride = 1ULL;
    for (size_t axis = dims.size(); axis-- > 0;) {
        if (dims[axis] == 1ULL) {
            continue;
        }
        if (strides[axis] != expected_stride) {
            return false;
        }
        expected_stride *= dims[axis];
    }
    return true;
}

// Storage stride of a stage input along each axis of its node dims, or nullopt when the node
// dims and the visible layout do not line up axis for axis (ignoring size-1 axes). An input
// without visible layout metadata is addressed densely.
static std::optional<std::vector<uint64_t>> inputStorageStridesForNodeDims(const SpecializedBroadcastGroup& group,
                                                                           uint32_t input_slot,
                                                                           const std::vector<uint64_t>& node_dims) {
    const std::optional<size_t> used_i = findUsedInputSlotIndex(&group, input_slot);
    if (!used_i.has_value()) {
        return packedStrides(node_dims);
    }
    const std::vector<uint64_t>& dims = usedInputVisibleDims(group, used_i.value());
    const std::vector<uint64_t>& strides = group.used_input_visible_strides[used_i.value()];
    std::vector<uint64_t> node_strides(node_dims.size(), 0ULL);
    size_t visible_axis = 0;
    for (size_t axis = 0; axis < node_dims.size(); ++axis) {
        if (node_dims[axis] == 1ULL) {
            continue;
        }
        while (visible_axis < dims.size() && dims[visible_axis] == 1ULL) ++visible_axis;
        if (visible_axis == dims.size() || dims[visible_axis] != node_dims[axis]) {
            return std::nullopt;
        }
        node_strides[axis] = strides[visible_axis++];
    }
    while (visible_axis < dims.size() && dims[visible_axis] == 1ULL) ++visible_axis;
    if (visible_axis != dims.size()) {
        return std::nullopt;
    }
    return node_strides;
}

// Maps a dense index in a strided view's own domain to the logical index of its source.
// view_dims may contain the Expression copy-dimension marker (0) in the node; callers pass
// the dims resolved by shape inference against the physical input at this placement.
static std::string emitStridedViewSourceIndex(std::ostringstream& ss,
                                              const ExprNode& n,
                                              const std::vector<uint64_t>& view_dims,
                                              const std::string& view_idx_expr,
                                              const std::string& suffix,
                                              const std::string& indent,
                                              bool use_uint32_index_math) {
    if (n.view_dims.empty() || n.view_dims.size() != n.view_strides.size() || view_dims.size() != n.view_dims.size()) {
        throw runtime_error("Index-mapped strided_view emission requires dimensions and strides with the same non-zero rank.");
    }
    for (size_t axis = 0; axis < view_dims.size(); ++axis) {
        if (view_dims[axis] == 0 || n.view_strides[axis] == 0) {
            throw runtime_error("Index-mapped strided_view dimensions and strides must be non-zero.");
        }
    }
    const std::string source_idx = "sv_source_idx" + suffix;
    const std::vector<std::string> coords =
        emitRowMajorCoordinateDecode(ss, view_dims, view_idx_expr, "sv" + suffix, indent, use_uint32_index_math);
    ss << indent << "const " << emittedIndexType(use_uint32_index_math) << " " << source_idx << " = "
       << stridedOffsetExpr(coords, n.view_strides, n.view_element_offset, use_uint32_index_math) << ";\n";
    return source_idx;
}

static std::string emitIndexMappedScalarValueUncached(std::ostringstream& ss,
                                       const PhysicalExpression& expr,
                                       const SpecializedBroadcastGroup& group,
                                       uint32_t node_idx,
                                       const std::string& idx_expr,
                                       const std::vector<uint64_t>& domain_dims,
                                       const std::string& indent,
                                       bool use_uint32_index_math,
                                       const std::string& emission_scope,
                                       PerIndexValueScope& scope) {
    if (node_idx >= expr.nodes.size() || node_idx >= group.node_dims.size()) {
        throw runtime_error("Index-mapped fused emitter node index out of range.");
    }

    const ExprNode& n = expr.nodes[node_idx];
    const DataType emitted_dtype = emittedScalarNodeValueDType(n);
    const std::string output_type = scalarStorageType(emitted_dtype);
    // A physical child can be evaluated from multiple index-aware roots in the
    // same generated CUDA scope (for example, sibling strided-view backward
    // scatters). Namespace temporaries by that root as well as by node/counter.
    const std::string suffix = nextIndexMappedSuffix(node_idx, emission_scope, scope.counter);
    const std::string var = "t" + std::to_string(node_idx) + suffix;

    double folded_constant = 0.0;
    if (!isInputOp(n.op) &&
        tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
        ss << indent << "const " << output_type << " " << var << " = "
           << castScalarExpr(emitScalarFpLiteral(folded_constant), DataType::FP32, emitted_dtype) << ";\n";
        return var;
    }

    switch (n.op) {
        case ExprOp::INPUT: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);

            // The caller's index is expressed in the logical evaluation domain.
            // First collapse any broadcasted axes into this input node's logical
            // dense index. Then map that logical index through the runtime input's
            // visible storage layout. The second step is essential when a stage
            // input is itself a strided tensor view: indexing in[slot][logical]
            // directly would silently treat that view as dense contiguous.
            const std::string logical_offset_var = "logical_offset" + suffix;
            emitBroadcastOffsetForDomain(
                ss, group.node_dims[node_idx], domain_dims, idx_expr, logical_offset_var, indent, use_uint32_index_math);
            const std::string storage_idx = emitInputStorageIndexForLogicalIndex(
                ss, &group, n.input_slot, logical_offset_var, suffix + "_storage", indent, use_uint32_index_math);
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr("in" + std::to_string(n.input_slot) + "[" + storage_idx + "]", input_tensor_dtype, emitted_dtype) << ";\n";
            return var;
        }
        case ExprOp::RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr("in" + std::to_string(n.input_slot), input_tensor_dtype, emitted_dtype) << ";\n";
            return var;
        }
        case ExprOp::TENSOR_RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            const std::string input_storage_type = scalarStorageType(input_tensor_dtype);
            const std::string input_expr = "reinterpret_cast<const " + input_storage_type + "*>(in" + std::to_string(n.input_slot) + ")[0]";
            ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(input_expr, input_tensor_dtype, emitted_dtype)
               << ";\n";
            return var;
        }
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL: {
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr(emitScalarFpLiteral(n.scalar_fp), DataType::FP32, emitted_dtype) << ";\n";
            return var;
        }
        case ExprOp::ROPE:
            throw runtime_error("Index-mapped fused transpose emission does not support nested RoPE; materialize one side first.");
        default:
            break;
    }

    if (n.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        // RAGGED_VALUEWISE_EXTENT changes launch bounds only. Its rhs offsets
        // dependency is structural metadata; scalar value evaluation is exactly
        // the lhs value in the same logical index domain.
        const std::string value = emitIndexMappedScalarValue(
            ss, expr, group, n.lhs, idx_expr, domain_dims, indent, use_uint32_index_math, emission_scope, scope);
        return castScalarExpr(value, emittedScalarNodeValueDType(expr.nodes[n.lhs]), emitted_dtype);
    }

    if (n.op == ExprOp::STRIDED_VIEW_BACKWARD) {
        if (n.view_dims.empty() || n.view_dims.size() != n.view_strides.size() || n.fill_dims.empty()) {
            throw runtime_error("Index-mapped strided_view_backward requires source/view dimensions and strides.");
        }

        std::string eval_idx = idx_expr;
        if (group.node_dims[node_idx] != domain_dims) {
            eval_idx = "svbw_eval_idx" + suffix;
            emitBroadcastOffsetForDomain(
                ss, group.node_dims[node_idx], domain_dims, idx_expr, eval_idx, indent, use_uint32_index_math);
        }

        const std::string in_view = "svbw_in_view" + suffix;
        const std::string residual = "svbw_residual" + suffix;
        const std::string view_linear = "svbw_linear" + suffix;
        ss << indent << "bool " << in_view << " = true;\n";
        ss << indent << emittedIndexType(use_uint32_index_math) << " " << residual << " = static_cast<"
           << emittedIndexType(use_uint32_index_math) << ">(" << eval_idx << ");\n";
        if (n.view_element_offset != 0) {
            ss << indent << "if (" << residual << " < " << emitUnsignedLiteral(n.view_element_offset, use_uint32_index_math)
               << ") { " << in_view << " = false; } else { " << residual << " -= "
               << emitUnsignedLiteral(n.view_element_offset, use_uint32_index_math) << "; }\n";
        }
        const std::vector<size_t> storage_axis_order = stridedViewBackwardStorageAxisOrder(n);
        std::vector<std::string> coords(n.view_dims.size());
        for (size_t axis = 0; axis < n.view_dims.size(); ++axis) {
            const uint64_t dim = n.view_dims[axis];
            const uint64_t stride = n.view_strides[axis];
            if (dim == 0 || stride == 0) {
                throw runtime_error("Index-mapped strided_view_backward dimensions and strides must be non-zero.");
            }
            coords[axis] = "svbw_coord" + suffix + "_" + std::to_string(axis);
            ss << indent << emittedIndexType(use_uint32_index_math) << " " << coords[axis] << " = 0;\n";
        }
        for (size_t axis : storage_axis_order) {
            const uint64_t dim = n.view_dims[axis];
            const uint64_t stride = n.view_strides[axis];
            const std::string& coord = coords[axis];
            ss << indent << "if (" << in_view << ") {\n";
            ss << indent << "  " << coord << " = " << residual << " / "
               << emitUnsignedLiteral(stride, use_uint32_index_math) << ";\n";
            ss << indent << "  if (" << coord << " >= " << emitUnsignedLiteral(dim, use_uint32_index_math) << ") {\n";
            ss << indent << "    " << in_view << " = false;\n";
            ss << indent << "  } else {\n";
            ss << indent << "    " << residual << " -= " << coord << " * " << emitUnsignedLiteral(stride, use_uint32_index_math)
               << ";\n";
            ss << indent << "  }\n";
            ss << indent << "}\n";
        }
        ss << indent << "if (" << residual << " != 0) " << in_view << " = false;\n";
        ss << indent << emittedIndexType(use_uint32_index_math) << " " << view_linear << " = 0;\n";
        for (size_t axis = 0; axis < n.view_dims.size(); ++axis) {
            ss << indent << view_linear << " = " << view_linear << " * "
               << emitUnsignedLiteral(n.view_dims[axis], use_uint32_index_math) << " + " << coords[axis] << ";\n";
        }

        const std::string grad_value = emitIndexMappedScalarValue(ss,
                                                                   expr,
                                                                   group,
                                                                   n.lhs,
                                                                   view_linear,
                                                                   n.view_dims,
                                                                   indent,
                                                                   use_uint32_index_math,
                                                                   emission_scope,
                                                                   scope);
        const DataType grad_dtype = emittedScalarNodeValueDType(expr.nodes[n.lhs]);
        const std::string cast_grad = castScalarExpr(grad_value, grad_dtype, emitted_dtype);
        const std::string zero = castScalarExpr("0.0f", DataType::FP32, emitted_dtype);
        ss << indent << "const " << output_type << " " << var << " = " << in_view << " ? " << cast_grad << " : " << zero
           << ";\n";
        return var;
    }

    if (n.op == ExprOp::TRANSPOSE) {
        // The caller's index collapsed to this node's own (it may be broadcast), then carried to the source: unchanged
        // for a transpose that moves no data, swapped otherwise.
        std::string own_idx = idx_expr;
        if (group.node_dims[node_idx] != domain_dims) {
            own_idx = "transpose_own_idx" + suffix;
            emitBroadcastOffsetForDomain(ss, group.node_dims[node_idx], domain_dims, idx_expr, own_idx, indent, use_uint32_index_math);
        }
        std::string source_idx = own_idx;
        if (!transposeMovesNoData(group, n)) {
            source_idx = "idx" + suffix;
            emitTransposeSourceIndexForDomain(ss, group.node_dims[node_idx], own_idx, source_idx, indent, use_uint32_index_math);
        }
        const std::string value =
            emitIndexMappedScalarValue(ss, expr, group, n.lhs, source_idx, group.node_dims[n.lhs], indent, use_uint32_index_math, emission_scope, scope);
        return castScalarExpr(value, emittedScalarNodeValueDType(expr.nodes[n.lhs]), emitted_dtype);
    }

    if (n.op == ExprOp::TAKE_ALONG_AXIS) {
        // Decode the element's coordinates in the indices domain once. The gathered element's
        // address is then built straight from them: the input's storage strides on every axis,
        // the gathered index on the gather axis. A non-input source gets the dense logical index
        // instead. The indices tensor is read through the same coordinates when it is a
        // non-dense input; otherwise its index is take_idx itself.
        const std::vector<uint64_t>& input_dims = group.node_dims[n.lhs];
        const std::vector<uint64_t>& indices_dims = group.node_dims[n.rhs];
        const uint64_t axis = validateTakeAlongAxisShapes(n, input_dims, indices_dims);
        const std::string index_type = emittedIndexType(use_uint32_index_math);
        const std::string take_idx = "take_eval_idx" + suffix;
        emitBroadcastOffsetForDomain(ss, group.node_dims[node_idx], domain_dims, idx_expr, take_idx, indent, use_uint32_index_math);

        const ExprNode& source_node = expr.nodes[n.lhs];
        const ExprNode& indices_node = expr.nodes[n.rhs];
        const std::optional<std::vector<uint64_t>> source_storage_strides =
            source_node.op == ExprOp::INPUT ? inputStorageStridesForNodeDims(group, source_node.input_slot, input_dims) : std::nullopt;
        const std::vector<uint64_t> source_strides = source_storage_strides.value_or(packedStrides(input_dims));
        std::optional<std::vector<uint64_t>> indices_strides =
            indices_node.op == ExprOp::INPUT ? inputStorageStridesForNodeDims(group, indices_node.input_slot, indices_dims) : std::nullopt;
        if (indices_strides.has_value() && visibleStridesArePacked(indices_dims, indices_strides.value())) {
            indices_strides.reset();
        }

        std::vector<bool> needed(indices_dims.size(), false);
        for (size_t a = 0; a < indices_dims.size(); ++a) {
            needed[a] = (a != axis && source_strides[a] != 0ULL) || (indices_strides.has_value() && indices_strides.value()[a] != 0ULL);
        }
        std::vector<std::string> coords =
            emitRowMajorCoordinateDecode(ss, indices_dims, take_idx, "take" + suffix, indent, use_uint32_index_math, needed);

        const auto emit_input_load = [&](const ExprNode& input_node, uint32_t input_node_idx, const std::string& storage_idx) {
            const DataType value_dtype = emittedScalarNodeValueDType(input_node);
            const std::string load_var =
                "t" + std::to_string(input_node_idx) + nextIndexMappedSuffix(input_node_idx, emission_scope, scope.counter);
            ss << indent << "const " << scalarStorageType(value_dtype) << " " << load_var << " = "
               << castScalarExpr("in" + std::to_string(input_node.input_slot) + "[" + storage_idx + "]",
                                 requireNodeInputTensorDType(input_node),
                                 value_dtype)
               << ";\n";
            return load_var;
        };

        std::string selected_value;
        if (indices_strides.has_value()) {
            selected_value =
                emit_input_load(indices_node, n.rhs, stridedOffsetExpr(coords, indices_strides.value(), 0, use_uint32_index_math));
        } else {
            selected_value = emitIndexMappedScalarValue(
                ss, expr, group, n.rhs, take_idx, indices_dims, indent, use_uint32_index_math, emission_scope, scope);
        }
        const TakeAlongAxisGatherIndex gather = emitTakeAlongAxisGatherIndex(ss,
                                                                             selected_value,
                                                                             emittedScalarNodeValueDType(indices_node),
                                                                             input_dims[axis],
                                                                             "take_gather_idx" + suffix,
                                                                             "take_in_range" + suffix,
                                                                             indent,
                                                                             use_uint32_index_math);
        coords[axis] = gather.coordinate;

        const std::string source_idx = "take_source_idx" + suffix;
        ss << indent << "const " << index_type << " " << source_idx << " = "
           << stridedOffsetExpr(coords, source_strides, 0, use_uint32_index_math) << ";\n";
        const std::string value =
            source_storage_strides.has_value()
                ? emit_input_load(source_node, n.lhs, source_idx)
                : emitIndexMappedScalarValue(
                      ss, expr, group, n.lhs, source_idx, input_dims, indent, use_uint32_index_math, emission_scope, scope);
        const std::string taken = "take_value" + suffix;
        ss << indent << "const " << scalarStorageType(emitted_dtype) << " " << taken << " = " << gather.in_range << " ? "
           << castScalarExpr(value, emittedScalarNodeValueDType(source_node), emitted_dtype) << " : "
           << castScalarExpr("0.0f", DataType::FP32, emitted_dtype) << ";\n";
        return taken;
    }

    if (n.op == ExprOp::STRIDED_VIEW) {
        // A view broadcast by its parent is first collapsed to its own dense index, as for the
        // shape aliases below; decoding view coordinates from the parent-domain index would
        // read the wrong elements (e.g. a [3,1] view in a [3,4] domain).
        std::string view_idx = idx_expr;
        if (group.node_dims[node_idx] != domain_dims) {
            view_idx = "view_idx" + suffix;
            emitBroadcastOffsetForDomain(ss, group.node_dims[node_idx], domain_dims, idx_expr, view_idx, indent, use_uint32_index_math);
        }
        const std::string source_idx =
            emitStridedViewSourceIndex(ss, n, group.node_dims[node_idx], view_idx, suffix, indent, use_uint32_index_math);
        const std::string value = emitIndexMappedScalarValue(
            ss, expr, group, n.lhs, source_idx, group.node_dims[n.lhs], indent, use_uint32_index_math, emission_scope, scope);
        return castScalarExpr(value, emittedScalarNodeValueDType(expr.nodes[n.lhs]), emitted_dtype);
    }

    if (n.op == ExprOp::RESHAPE || n.op == ExprOp::UNSQUEEZE || n.op == ExprOp::SQUEEZE) {
        // Shape-only aliases preserve linear element order, but the alias itself may
        // be broadcast by a parent expression. First map the caller's logical index
        // into this node's own dense domain, then carry that linear index through
        // the alias to its same-numel child. Without this step an unsqueezed [B,1]
        // child evaluated in a [B,D] broadcast domain would incorrectly pass the
        // [B,D] linear index directly to its [B] input.
        std::string alias_idx = idx_expr;
        if (group.node_dims[node_idx] != domain_dims) {
            alias_idx = "alias_idx" + suffix;
            emitBroadcastOffsetForDomain(
                ss, group.node_dims[node_idx], domain_dims, idx_expr, alias_idx, indent, use_uint32_index_math);
        }
        const std::string value = emitIndexMappedScalarValue(
            ss, expr, group, n.lhs, alias_idx, group.node_dims[n.lhs], indent, use_uint32_index_math, emission_scope, scope);
        return castScalarExpr(value, emittedScalarNodeValueDType(expr.nodes[n.lhs]), emitted_dtype);
    }

    const DataType compute_dtype = requireNodeComputeDType(n);
    const std::optional<std::string> elementwise =
        emitIndexAwareScalarElementwiseExpr(n, compute_dtype, [&](uint32_t child_idx, DataType target_dtype) -> std::string {
            const std::string value = emitIndexMappedScalarValue(
                ss, expr, group, child_idx, idx_expr, domain_dims, indent, use_uint32_index_math, emission_scope, scope);
            return castScalarExpr(value, emittedScalarNodeValueDType(expr.nodes[child_idx]), target_dtype);
        });
    if (!elementwise.has_value()) {
        throw runtime_error("Unsupported op in index-mapped fused transpose emitter: " + to_string(static_cast<int>(n.op)));
    }
    const std::string& compute_expr = elementwise.value();

    ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(compute_expr, compute_dtype, emitted_dtype) << ";\n";
    return var;
}

std::string emitIndexMappedScalarValue(std::ostringstream& ss,
                                       const PhysicalExpression& expr,
                                       const SpecializedBroadcastGroup& group,
                                       uint32_t node_idx,
                                       const std::string& idx_expr,
                                       const std::vector<uint64_t>& domain_dims,
                                       const std::string& indent,
                                       bool use_uint32_index_math,
                                       const std::string& emission_scope,
                                       PerIndexValueScope& scope) {
    if (const std::string* written = scope.find(node_idx, idx_expr, domain_dims, indent)) {
        return *written;
    }
    std::string value = emitIndexMappedScalarValueUncached(
        ss, expr, group, node_idx, idx_expr, domain_dims, indent, use_uint32_index_math, emission_scope, scope);
    scope.remember(node_idx, idx_expr, domain_dims, indent, value);
    return value;
}

bool transposeMovesNoData(const SpecializedBroadcastGroup& group, const ExprNode& transpose) {
    if (transpose.op != ExprOp::TRANSPOSE || transpose.lhs == UINT32_MAX || transpose.lhs >= group.node_dims.size()) {
        throw runtime_error("transposeMovesNoData needs a transpose with its operand's dims.");
    }
    const std::vector<uint64_t>& source = group.node_dims[transpose.lhs];
    return source.size() < 2 || source[source.size() - 1] == 1 || source[source.size() - 2] == 1;
}

// The transposes under root that move data (transposeMovesNoData: the others are aliases), as
// collectReachableLogicalTransposeNodes walks them.
static std::vector<uint32_t> collectDataMovingTransposes(const PhysicalExpression& expr,
                                                         const SpecializedBroadcastGroup& group,
                                                         uint32_t root_idx) {
    std::vector<uint32_t> moving;
    for (uint32_t transpose_idx : collectReachableLogicalTransposeNodes(expr, root_idx)) {
        if (!transposeMovesNoData(group, expr.nodes[transpose_idx])) {
            moving.push_back(transpose_idx);
        }
    }
    return moving;
}

bool stageHasDataMovingTranspose(const CompiledExecutionStage& stage, const std::vector<SpecializedBroadcastGroup>& groups) {
    for (const SpecializedBroadcastGroup& group : groups) {
        if (group.node_dims.size() != stage.expr.nodes.size()) {
            // Without the nodes' dims every transpose is taken to move data.
            if (expressionHasAnyOp(stage.expr, {ExprOp::TRANSPOSE})) {
                return true;
            }
            continue;
        }
        for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
            const ExprNode& node = stage.expr.nodes[node_idx];
            if (node.op == ExprOp::TRANSPOSE && !group.node_dims[node_idx].empty() && !transposeMovesNoData(group, node)) {
                return true;
            }
        }
    }
    return false;
}

static std::vector<uint64_t> withoutLeadingOnes(const std::vector<uint64_t>& dims) {
    size_t first = 0;
    while (first < dims.size() && dims[first] == 1) {
        ++first;
    }
    return {dims.begin() + static_cast<std::ptrdiff_t>(first), dims.end()};
}

// Whether every path from node_idx down to the frontier keeps the output's index: the consumer emitter reads a
// frontier's tile value at the tile's own (batch, row, column), which is the output element's index collapsed onto the
// frontier's dims. Elementwise ops pass the index on unchanged, and so does a reshape, squeeze or unsqueeze that only
// adds or drops leading size-1 axes. When the frontier has as many elements as the output (spans_output), nothing on
// the way broadcasts, and every reshape keeps the row-major index. Any other op on the way (another index map) would
// change it. `preserved` is whether the path so far keeps it; visited holds (node, preserved) pairs already walked.
static bool frontierReachedWithOutputIndex(const PhysicalExpression& expr,
                                           const SpecializedBroadcastGroup& group,
                                           uint32_t node_idx,
                                           uint32_t frontier_idx,
                                           bool spans_output,
                                           bool preserved,
                                           std::set<std::pair<uint32_t, bool>>& visited) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size() || !visited.insert({node_idx, preserved}).second) {
        return true;
    }
    if (node_idx == frontier_idx) {
        return preserved;
    }
    const ExprNode& node = expr.nodes[node_idx];
    if (node.op == ExprOp::TRANSPOSE && !transposeMovesNoData(group, node)) {
        return true;  // another frontier: its source is read in its own domain
    }
    if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
        return true;
    }
    bool child_preserved = false;
    switch (node.op) {
        case ExprOp::RESHAPE:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            child_preserved = preserved && node.lhs < group.node_dims.size() &&
                              (spans_output ||
                               withoutLeadingOnes(group.node_dims[node_idx]) == withoutLeadingOnes(group.node_dims[node.lhs]));
            break;
        case ExprOp::TRANSPOSE:  // one that moves no data, an alias of another shape
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::ROPE:
            break;
        default:
            child_preserved = preserved;  // elementwise
            break;
    }
    bool ok = true;
    forEachNodeOperandOfKind(node, [&](uint32_t child_idx, LogicalDependencyKind kind) {
        if (FollowValueOperands{}(node, kind, child_idx)) {
            ok = ok && frontierReachedWithOutputIndex(expr, group, child_idx, frontier_idx, spans_output, child_preserved, visited);
        }
    });
    return ok;
}

std::optional<std::vector<uint32_t>> tryFindTiledLogicalTransposeConsumerFrontiers(
    const CompiledExecutionStage& stage, const std::vector<SpecializedBroadcastGroup>& groups) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || stageHasTransposedMaterializedOutput(stage.outputs)) {
        return std::nullopt;
    }
    if (groups.size() != 1 || groups[0].output_indices.empty()) {
        return std::nullopt;
    }

    const SpecializedBroadcastGroup& group = groups[0];
    if (group.node_dims.size() != stage.expr.nodes.size() || group.output_dims.size() < 2) {
        return std::nullopt;
    }
    if (expressionHasAnyOp(stage.expr, {ExprOp::ROPE})) {
        return std::nullopt;
    }

    std::unordered_set<uint32_t> output_index_set;
    output_index_set.reserve(group.output_indices.size());
    for (uint32_t out_idx : group.output_indices) {
        if (out_idx >= stage.outputs.size() || !output_index_set.insert(out_idx).second) {
            return std::nullopt;
        }
    }
    if (output_index_set.size() != stage.outputs.size()) {
        // A tiled logical-transpose launch has one grid/domain. Only select it
        // when every stage output belongs to this one resolved broadcast group.
        return std::nullopt;
    }

    std::vector<uint32_t> transpose_nodes;
    for (uint32_t out_idx : group.output_indices) {
        const CompiledStageOutput& output = stage.outputs[out_idx];
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Tiled logical-transpose consumer output local node out of range.");
        }
        if (stage.expr.nodes[output.local_node_idx].op == ExprOp::TRANSPOSE) {
            // Terminal transposed outputs are handled by the materialized tiled-transpose path.
            return std::nullopt;
        }

        const std::vector<uint32_t> output_transposes = collectDataMovingTransposes(stage.expr, group, output.local_node_idx);
        transpose_nodes.insert(transpose_nodes.end(), output_transposes.begin(), output_transposes.end());
    }
    if (transpose_nodes.empty()) {
        return std::nullopt;
    }
    std::sort(transpose_nodes.begin(), transpose_nodes.end());
    transpose_nodes.erase(std::unique(transpose_nodes.begin(), transpose_nodes.end()), transpose_nodes.end());

    const std::vector<uint64_t>& out = group.output_dims;
    const size_t out_rank = out.size();
    for (uint32_t frontier_idx : transpose_nodes) {
        const ExprNode& frontier = stage.expr.nodes[frontier_idx];
        if (frontier.lhs == UINT32_MAX || frontier.lhs >= stage.expr.nodes.size()) {
            throw runtime_error("Tiled logical-transpose consumer frontier is missing its lhs.");
        }

        // Auto-swizzle frontiers must be true tile boundaries: the producer side
        // is evaluated in the pre-transpose/source domain and may not itself
        // hold another transpose that moves data. Nested transpose chains need a
        // separate simplification/tiled lowering instead of falling through to a
        // silent strided index-mapped kernel.
        if (!collectDataMovingTransposes(stage.expr, group, frontier.lhs).empty()) {
            return std::nullopt;
        }

        // The frontier is read as whole matrices: its last two axes are the output's, and its leading (batch) axes
        // broadcast to the output's, each the output's extent or 1 (a weight shared by every batch).
        const std::vector<uint64_t>& transposed = group.node_dims[frontier_idx];
        const size_t rank = transposed.size();
        if (rank < 2 || rank > out_rank || transposed[rank - 1] != out[out_rank - 1] || transposed[rank - 2] != out[out_rank - 2]) {
            return std::nullopt;
        }
        for (size_t axis = 0; axis + 2 < rank; ++axis) {
            const uint64_t extent = transposed[axis];
            if (extent != 1 && extent != out[out_rank - rank + axis]) {
                return std::nullopt;
            }
        }

        // And it reaches each output through ops that keep the output's index.
        const bool spans_output = productDims(transposed) == productDims(out);
        std::set<std::pair<uint32_t, bool>> visited;
        for (uint32_t out_idx : group.output_indices) {
            if (!frontierReachedWithOutputIndex(
                    stage.expr, group, stage.outputs[out_idx].local_node_idx, frontier_idx, spans_output, true, visited)) {
                return std::nullopt;
            }
        }
    }

    return transpose_nodes;
}

std::string emitTiledLogicalTransposeFrontierMatrixOffset(std::ostringstream& ss,
                                                          const SpecializedBroadcastGroup& group,
                                                          uint32_t frontier_idx,
                                                          const std::string& indent,
                                                          bool use_uint32_index_math) {
    const std::vector<uint64_t>& transposed = group.node_dims.at(frontier_idx);
    const std::vector<uint64_t>& out = group.output_dims;
    const std::vector<uint64_t> frontier_batch(transposed.begin(), transposed.end() - 2);
    const std::vector<uint64_t> output_batch(out.begin(), out.end() - 2);
    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const std::string batch_var = "frontierBatch_" + std::to_string(frontier_idx);
    const std::string offset_var = "frontierMatrixOffset_" + std::to_string(frontier_idx);
    if (withoutLeadingOnes(frontier_batch) == withoutLeadingOnes(output_batch)) {
        ss << indent << "const " << index_type << " " << batch_var << " = batchIdx;\n";
    } else {
        emitBroadcastOffsetForDomain(ss, frontier_batch, output_batch, "batchIdx", batch_var, indent, use_uint32_index_math);
    }
    ss << indent << "const " << index_type << " " << offset_var << " = " << batch_var << " * numRows * numCols;\n";
    return offset_var;
}

uint32_t tiledLogicalTransposeConsumerSlotBytes(const CompiledExecutionStage& stage,
                                                const std::vector<SpecializedBroadcastGroup>& groups) {
    const std::optional<std::vector<uint32_t>> maybe_frontiers = tryFindTiledLogicalTransposeConsumerFrontiers(stage, groups);
    if (!maybe_frontiers.has_value() || maybe_frontiers->empty()) {
        return sizeof(unsigned int);
    }

    uint32_t max_slot_bytes = 1;
    for (uint32_t frontier_idx : maybe_frontiers.value()) {
        if (frontier_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Tiled logical-transpose consumer frontier index out of range while selecting pack width.");
        }
        const DataType frontier_dtype = tiledLogicalTransposeFrontierStorageDType(stage.expr, frontier_idx);
        const uint32_t dtype_bytes = scalarStorageTypeSizeBytes(frontier_dtype);
        if (dtype_bytes > sizeof(unsigned int)) {
            throw runtime_error("Tiled logical-transpose auto-swizzle currently supports frontier scalar storage types up to 32 bits.");
        }
        max_slot_bytes = std::max(max_slot_bytes, dtype_bytes);
    }
    return max_slot_bytes;
}

uint32_t CudaSourceEmitter::tiledLogicalTransposeConsumerSlotBytes(const CompiledExecutionStage& stage,
                                                                   const std::vector<SpecializedBroadcastGroup>& groups) {
    return ::ThorImplementation::tiledLogicalTransposeConsumerSlotBytes(stage, groups);
}

uint32_t CudaSourceEmitter::tiledLogicalTransposeConsumerPackScalars(const CompiledExecutionStage& stage,
                                                                     const std::vector<SpecializedBroadcastGroup>& groups) {
    const uint32_t slot_bytes = CudaSourceEmitter::tiledLogicalTransposeConsumerSlotBytes(stage, groups);
    return std::max<uint32_t>(1U, static_cast<uint32_t>(sizeof(unsigned int)) / slot_bytes);
}

bool isLogicalTransposeVectorComputeDType(DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::BF16; }

std::string logicalTransposeVectorComputeType(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "half2";
        case DataType::BF16:
            return "__nv_bfloat162";
        default:
            throw runtime_error("Unsupported logical transpose vector compute dtype: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

std::string emitLogicalTransposeVector2PackScalarsAsCompute(const std::string& value0,
                                                            const std::string& value1,
                                                            DataType value_dtype,
                                                            DataType vector_compute_dtype) {
    const std::string lane0 = castScalarExpr(value0, value_dtype, vector_compute_dtype);
    const std::string lane1 = castScalarExpr(value1, value_dtype, vector_compute_dtype);

    switch (vector_compute_dtype) {
        case DataType::FP16:
            return "__halves2half2(" + lane0 + ", " + lane1 + ")";
        case DataType::BF16:
            return "__halves2bfloat162(" + lane0 + ", " + lane1 + ")";
        default:
            throw runtime_error("Unsupported logical transpose vector pack dtype: " +
                                TensorDescriptor::getElementTypeName(vector_compute_dtype));
    }
}

std::string emitLogicalTransposeVector2Lane(const std::string& vector_value, unsigned int lane) {
    if (lane == 0U) {
        return vector_value + ".x";
    }
    if (lane == 1U) {
        return vector_value + ".y";
    }
    throw runtime_error("Vector2 lane extraction supports lane 0 or 1.");
}

static std::optional<uint64_t> productDimsNoOverflow(const std::vector<uint64_t>& dims) {
    uint64_t product = 1;
    for (uint64_t dim : dims) {
        if (dim != 0 && product > std::numeric_limits<uint64_t>::max() / dim) {
            return std::nullopt;
        }
        product *= dim;
    }
    return product;
}

static bool isContiguousMetadataAliasOp(ExprOp op) { return op == ExprOp::RESHAPE || op == ExprOp::UNSQUEEZE || op == ExprOp::SQUEEZE; }

std::optional<TiledLogicalTransposeDenseInputLoad> tryResolveTiledLogicalTransposeDenseInputLoad(
    const PhysicalExpression& expr,
    const SpecializedBroadcastGroup& group,
    uint32_t source_idx,
    const std::vector<uint64_t>& source_domain_dims,
    DataType frontier_dtype) {
    if (source_idx >= expr.nodes.size() || source_idx >= group.node_dims.size()) {
        throw runtime_error("Tiled logical-transpose dense-input load source index out of range.");
    }

    const std::optional<uint64_t> source_numel = productDimsNoOverflow(source_domain_dims);
    if (!source_numel.has_value()) {
        return std::nullopt;
    }

    uint32_t node_idx = source_idx;
    while (true) {
        if (node_idx >= expr.nodes.size() || node_idx >= group.node_dims.size()) {
            throw runtime_error("Tiled logical-transpose dense-input load alias chain is out of range.");
        }

        const ExprNode& node = expr.nodes[node_idx];
        if (emittedScalarNodeValueDType(node) != frontier_dtype) {
            return std::nullopt;
        }

        if (node.op == ExprOp::INPUT) {
            if (node.input_slot >= expr.inputs.size() || expr.inputs[node.input_slot].kind != NamedInput::Kind::Tensor) {
                return std::nullopt;
            }
            const DataType input_dtype = requireNodeInputTensorDType(node);
            if (input_dtype != frontier_dtype) {
                return std::nullopt;
            }
            const std::optional<uint64_t> input_numel = productDimsNoOverflow(group.node_dims[node_idx]);
            if (!input_numel.has_value() || input_numel.value() != source_numel.value()) {
                return std::nullopt;
            }
            return TiledLogicalTransposeDenseInputLoad{node.input_slot, input_dtype};
        }

        if (!isContiguousMetadataAliasOp(node.op) || node.lhs == UINT32_MAX) {
            return std::nullopt;
        }

        const std::optional<uint64_t> alias_numel = productDimsNoOverflow(group.node_dims[node_idx]);
        const std::optional<uint64_t> child_numel =
            node.lhs < group.node_dims.size() ? productDimsNoOverflow(group.node_dims[node.lhs]) : std::nullopt;
        if (!alias_numel.has_value() || !child_numel.has_value() || alias_numel.value() != child_numel.value()) {
            return std::nullopt;
        }

        node_idx = node.lhs;
    }
}

uint32_t CudaSourceEmitter::tiledLogicalTransposeConsumerDensePackedInputLoadCount(const CompiledExecutionStage& stage,
                                                                                   const std::vector<SpecializedBroadcastGroup>& groups) {
    const std::optional<std::vector<uint32_t>> maybe_frontiers = tryFindTiledLogicalTransposeConsumerFrontiers(stage, groups);
    if (!maybe_frontiers.has_value() || maybe_frontiers->empty()) {
        return 0U;
    }

    const uint32_t logical_transpose_pack_scalars = CudaSourceEmitter::tiledLogicalTransposeConsumerPackScalars(stage, groups);
    if (logical_transpose_pack_scalars <= 1U) {
        return 0U;
    }

    const uint32_t logical_transpose_slot_bytes = CudaSourceEmitter::tiledLogicalTransposeConsumerSlotBytes(stage, groups);
    const SpecializedBroadcastGroup& group = groups[0];
    uint32_t count = 0U;
    for (uint32_t frontier_idx : maybe_frontiers.value()) {
        if (frontier_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Tiled logical-transpose packed-load debug frontier index out of range.");
        }
        const ExprNode& frontier = stage.expr.nodes[frontier_idx];
        if (frontier.lhs == UINT32_MAX || frontier.lhs >= group.node_dims.size()) {
            throw runtime_error("Tiled logical-transpose packed-load debug frontier source out of range.");
        }
        const DataType frontier_dtype = requireNodeOutputDType(frontier);
        const std::optional<TiledLogicalTransposeDenseInputLoad> dense_input_load =
            tryResolveTiledLogicalTransposeDenseInputLoad(stage.expr, group, frontier.lhs, group.node_dims[frontier.lhs], frontier_dtype);
        if (dense_input_load.has_value() && scalarStorageTypeSizeBytes(dense_input_load->input_dtype) <= logical_transpose_slot_bytes) {
            ++count;
        }
    }
    return count;
}

static std::string emitTiledLogicalTransposeConsumerScalarValueUncached(
    std::ostringstream& ss,
    const PhysicalExpression& expr,
    const SpecializedBroadcastGroup& group,
    uint32_t node_idx,
    const std::string& idx_expr,
    const std::vector<uint64_t>& domain_dims,
    const std::unordered_map<uint32_t, TiledLogicalTransposeFrontierValue>& frontier_values,
    const std::string& indent,
    bool use_uint32_index_math,
    PerIndexValueScope& scope) {
    if (node_idx >= expr.nodes.size() || node_idx >= group.node_dims.size()) {
        throw runtime_error("Tiled logical-transpose consumer emitter node index out of range.");
    }

    const ExprNode& n = expr.nodes[node_idx];
    const DataType emitted_dtype = emittedScalarNodeValueDType(n);
    const auto frontier_it = frontier_values.find(node_idx);
    if (frontier_it != frontier_values.end()) {
        return castScalarExpr(frontier_it->second.value_expr, frontier_it->second.dtype, emitted_dtype);
    }

    const std::string output_type = scalarStorageType(emitted_dtype);
    const std::string suffix = nextIndexMappedSuffix(node_idx, scope.counter);
    const std::string var = "t" + std::to_string(node_idx) + suffix;

    double folded_constant = 0.0;
    if (!isInputOp(n.op) &&
        tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
        ss << indent << "const " << output_type << " " << var << " = "
           << castScalarExpr(emitScalarFpLiteral(folded_constant), DataType::FP32, emitted_dtype) << ";\n";
        return var;
    }

    switch (n.op) {
        case ExprOp::INPUT: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            const std::string offset_var = "offset" + suffix;
            emitBroadcastOffsetForDomain(ss, group.node_dims[node_idx], domain_dims, idx_expr, offset_var, indent, use_uint32_index_math);
            // A non-dense runtime view maps its logical index through its visible strides.
            const std::string storage_idx =
                emitInputStorageIndexForLogicalIndex(
                    ss, &group, n.input_slot, offset_var, suffix + "_storage", indent, use_uint32_index_math);
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr("in" + std::to_string(n.input_slot) + "[" + storage_idx + "]", input_tensor_dtype, emitted_dtype) << ";\n";
            return var;
        }
        case ExprOp::RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr("in" + std::to_string(n.input_slot), input_tensor_dtype, emitted_dtype) << ";\n";
            return var;
        }
        case ExprOp::TENSOR_RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            const std::string input_storage_type = scalarStorageType(input_tensor_dtype);
            const std::string input_expr = "reinterpret_cast<const " + input_storage_type + "*>(in" + std::to_string(n.input_slot) + ")[0]";
            ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(input_expr, input_tensor_dtype, emitted_dtype)
               << ";\n";
            return var;
        }
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL: {
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr(emitScalarFpLiteral(n.scalar_fp), DataType::FP32, emitted_dtype) << ";\n";
            return var;
        }
        case ExprOp::ROPE:
            throw runtime_error("Tiled logical-transpose consumer emission does not support RoPE in the same fused stage yet.");
        default:
            break;
    }

    if (n.op == ExprOp::TRANSPOSE && !transposeMovesNoData(group, n)) {
        // Every transpose that moves data is a shared-memory frontier value here. One missing would need a dense
        // column read.
        throw runtime_error("Unsupported logical transpose pattern for auto-swizzled fused emission.");
    }

    // A transpose that moves no data keeps the row-major order: an alias, like a reshape.
    if (n.op == ExprOp::RESHAPE || n.op == ExprOp::STRIDED_VIEW || n.op == ExprOp::UNSQUEEZE || n.op == ExprOp::SQUEEZE ||
        n.op == ExprOp::TRANSPOSE) {
        // Same contract as emitIndexMappedScalarValue: collapse the caller's domain index into
        // this node's own dense index first (the node may be broadcast by its parent), then map
        // it to the child's index: unchanged for shape aliases, through the strides for a view.
        std::string own_idx = idx_expr;
        if (group.node_dims[node_idx] != domain_dims) {
            own_idx = "alias_idx" + suffix;
            emitBroadcastOffsetForDomain(ss, group.node_dims[node_idx], domain_dims, idx_expr, own_idx, indent, use_uint32_index_math);
        }
        const std::string child_idx = n.op == ExprOp::STRIDED_VIEW
                                          ? emitStridedViewSourceIndex(ss, n, group.node_dims[node_idx], own_idx, suffix, indent,
                                                                       use_uint32_index_math)
                                          : own_idx;
        const std::string value = emitTiledLogicalTransposeConsumerScalarValue(
            ss, expr, group, n.lhs, child_idx, group.node_dims[n.lhs], frontier_values, indent, use_uint32_index_math, scope);
        return castScalarExpr(value, emittedScalarNodeValueDType(expr.nodes[n.lhs]), emitted_dtype);
    }

    const DataType compute_dtype = requireNodeComputeDType(n);
    const std::optional<std::string> elementwise =
        emitIndexAwareScalarElementwiseExpr(n, compute_dtype, [&](uint32_t child_idx, DataType target_dtype) -> std::string {
            const std::string value = emitTiledLogicalTransposeConsumerScalarValue(
                ss, expr, group, child_idx, idx_expr, domain_dims, frontier_values, indent, use_uint32_index_math, scope);
            return castScalarExpr(value, emittedScalarNodeValueDType(expr.nodes[child_idx]), target_dtype);
        });
    if (!elementwise.has_value()) {
        throw runtime_error("Unsupported op in tiled logical-transpose consumer emitter: " + to_string(static_cast<int>(n.op)));
    }
    const std::string& compute_expr = elementwise.value();

    ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(compute_expr, compute_dtype, emitted_dtype) << ";\n";
    return var;
}

std::string emitTiledLogicalTransposeConsumerScalarValue(
    std::ostringstream& ss,
    const PhysicalExpression& expr,
    const SpecializedBroadcastGroup& group,
    uint32_t node_idx,
    const std::string& idx_expr,
    const std::vector<uint64_t>& domain_dims,
    const std::unordered_map<uint32_t, TiledLogicalTransposeFrontierValue>& frontier_values,
    const std::string& indent,
    bool use_uint32_index_math,
    PerIndexValueScope& scope) {
    if (const std::string* written = scope.find(node_idx, idx_expr, domain_dims, indent)) {
        return *written;
    }
    std::string value = emitTiledLogicalTransposeConsumerScalarValueUncached(
        ss, expr, group, node_idx, idx_expr, domain_dims, frontier_values, indent, use_uint32_index_math, scope);
    scope.remember(node_idx, idx_expr, domain_dims, indent, value);
    return value;
}

static std::string stridedViewForwardSourceIndexVar(uint32_t node_idx, const std::string& suffix) {
    return "sv_source_idx_" + std::to_string(node_idx) + suffix;
}

std::string refWithSuffix(uint32_t idx, const std::string& suffix) { return "t" + to_string(idx) + suffix; }

static std::string stridedViewBackwardSafeSuffix(uint32_t node_idx) { return "_svbw" + std::to_string(node_idx); }

static std::string emitInputStorageIndexForLogicalIndex(std::ostringstream& ss,
                                                        const SpecializedBroadcastGroup* group,
                                                        uint32_t input_slot,
                                                        const std::string& idx_expr,
                                                        const std::string& suffix,
                                                        const std::string& indent,
                                                        bool use_uint32_index_math) {
    const std::optional<size_t> maybe_used_i = findUsedInputSlotIndex(group, input_slot);
    if (!maybe_used_i.has_value()) {
        return idx_expr;
    }

    const size_t used_i = maybe_used_i.value();
    const std::vector<uint64_t>& dims = usedInputVisibleDims(*group, used_i);
    const std::vector<uint64_t>& strides = group->used_input_visible_strides[used_i];
    if (dims.empty()) {
        return "0ULL";
    }
    // Packed visible strides (size-1 axes ignored): the logical index is the storage index.
    if (visibleStridesArePacked(dims, strides)) {
        return idx_expr;
    }

    std::vector<bool> needed(dims.size());
    for (size_t axis = 0; axis < dims.size(); ++axis) needed[axis] = strides[axis] != 0ULL;
    const std::vector<std::string> coords = emitRowMajorCoordinateDecode(
        ss, dims, idx_expr, "input_" + std::to_string(input_slot) + suffix, indent, use_uint32_index_math, needed);
    const std::string storage_idx = "input_storage_idx_" + std::to_string(input_slot) + suffix;
    ss << indent << "const " << emittedIndexType(use_uint32_index_math) << " " << storage_idx << " = "
       << stridedOffsetExpr(coords, strides, 0, use_uint32_index_math) << ";\n";
    return storage_idx;
}

static std::string emitScalarValueAtIndex(std::ostringstream& ss,
                                          const PhysicalExpression& expr,
                                          uint32_t node_idx,
                                          const std::string& idx_expr,
                                          const std::string& suffix,
                                          const std::string& indent,
                                          std::unordered_set<std::string>& emitted,
                                          const SpecializedBroadcastGroup* group = nullptr) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Node index out of range while emitting index-aware scalar value.");
    }

    const ExprNode& n = expr.nodes[node_idx];
    const DataType emitted_dtype = emittedScalarNodeValueDType(n);
    const std::string output_type = scalarStorageType(emitted_dtype);

    double folded_constant = 0.0;
    if (!isInputOp(n.op) &&
        tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
        return castScalarExpr(emitScalarFpLiteral(folded_constant), DataType::FP32, emitted_dtype);
    }

    const std::string key = std::to_string(node_idx) + suffix;
    const std::string var = refWithSuffix(node_idx, suffix);
    if (emitted.contains(key)) {
        return var;
    }

    auto mark_emitted = [&]() { emitted.insert(key); };

    switch (n.op) {
        case ExprOp::INPUT: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            const std::string storage_idx = emitInputStorageIndexForLogicalIndex(
                ss, group, n.input_slot, idx_expr, suffix, indent, /*use_uint32_index_math=*/false);
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr("in" + std::to_string(n.input_slot) + "[" + storage_idx + "]", input_tensor_dtype, emitted_dtype)
               << ";\n";
            mark_emitted();
            return var;
        }
        case ExprOp::RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            ss << indent << "const " << output_type << " " << var << " = "
               << castScalarExpr("in" + std::to_string(n.input_slot), input_tensor_dtype, emitted_dtype) << ";\n";
            mark_emitted();
            return var;
        }
        case ExprOp::TENSOR_RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            const std::string input_storage_type = scalarStorageType(input_tensor_dtype);
            const std::string input_expr = "reinterpret_cast<const " + input_storage_type + "*>(in" + std::to_string(n.input_slot) + ")[0]";
            ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(input_expr, input_tensor_dtype, emitted_dtype)
               << ";\n";
            mark_emitted();
            return var;
        }
        case ExprOp::SCALAR_FP: {
            return castScalarExpr(emitScalarFpLiteral(n.scalar_fp), DataType::FP32, emitted_dtype);
        }
        case ExprOp::FILL: {
            return castScalarExpr(emitScalarFpLiteral(n.scalar_fp), DataType::FP32, emitted_dtype);
        }
        default:
            break;
    }

    if (n.op == ExprOp::DROPOUT) {
        requireNoDropOut(expr, "an index-aware source (under take_along_axis, a strided view or a transpose)");
    }
    if (n.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
        const std::string source_value = emitScalarValueAtIndex(ss, expr, n.lhs, idx_expr, suffix, indent, emitted, group);
        const DataType source_dtype = emittedScalarNodeValueDType(expr.nodes.at(n.lhs));
        ss << indent << "const " << output_type << " " << var << " = "
           << castScalarExpr(source_value, source_dtype, emitted_dtype) << ";\n";
        mark_emitted();
        return var;
    }
    if (n.op == ExprOp::STRIDED_VIEW_BACKWARD) {
        if (n.view_dims.empty() || n.view_dims.size() != n.view_strides.size() || n.fill_dims.empty()) {
            throw runtime_error("Nested strided_view_backward requires source/view dimensions and strides.");
        }
        const std::string in_view = "nested_svbw_in_view_" + std::to_string(node_idx) + suffix;
        const std::string residual = "nested_svbw_residual_" + std::to_string(node_idx) + suffix;
        const std::string view_linear = "nested_svbw_linear_" + std::to_string(node_idx) + suffix;
        ss << indent << "bool " << in_view << " = true;\n";
        ss << indent << "unsigned long long " << residual << " = static_cast<unsigned long long>(" << idx_expr << ");\n";
        if (n.view_element_offset != 0) {
            ss << indent << "if (" << residual << " < " << n.view_element_offset << "ULL) { " << in_view
               << " = false; } else { " << residual << " -= " << n.view_element_offset << "ULL; }\n";
        }
        const std::vector<size_t> storage_axis_order = stridedViewBackwardStorageAxisOrder(n);
        std::vector<std::string> coords(n.view_dims.size());
        for (size_t axis = 0; axis < n.view_dims.size(); ++axis) {
            const uint64_t dim = n.view_dims[axis];
            const uint64_t stride = n.view_strides[axis];
            if (dim == 0 || stride == 0) {
                throw runtime_error("Nested strided_view_backward dimensions and strides must be non-zero.");
            }
            coords[axis] = "nested_svbw_coord_" + std::to_string(node_idx) + "_" + std::to_string(axis) + suffix;
            ss << indent << "unsigned long long " << coords[axis] << " = 0ULL;\n";
        }
        for (size_t axis : storage_axis_order) {
            const uint64_t dim = n.view_dims[axis];
            const uint64_t stride = n.view_strides[axis];
            const std::string& coord = coords[axis];
            ss << indent << "if (" << in_view << ") {\n";
            ss << indent << "  " << coord << " = " << residual << " / " << stride << "ULL;\n";
            ss << indent << "  if (" << coord << " >= " << dim << "ULL) {\n";
            ss << indent << "    " << in_view << " = false;\n";
            ss << indent << "  } else {\n";
            ss << indent << "    " << residual << " -= " << coord << " * " << stride << "ULL;\n";
            ss << indent << "  }\n";
            ss << indent << "}\n";
        }
        ss << indent << "if (" << residual << " != 0ULL) " << in_view << " = false;\n";
        ss << indent << "unsigned long long " << view_linear << " = 0ULL;\n";
        for (size_t axis = 0; axis < n.view_dims.size(); ++axis) {
            ss << indent << view_linear << " = " << view_linear << " * " << n.view_dims[axis] << "ULL + " << coords[axis] << ";\n";
        }
        const std::string nested_suffix = suffix + "_svbw" + std::to_string(node_idx);
        const std::string grad_value = emitScalarValueAtIndex(
            ss, expr, n.lhs, view_linear, nested_suffix, indent, emitted, group);
        const DataType grad_dtype = emittedScalarNodeValueDType(expr.nodes.at(n.lhs));
        const std::string zero = castScalarExpr("0.0f", DataType::FP32, emitted_dtype);
        ss << indent << "const " << output_type << " " << var << " = " << in_view << " ? "
           << castScalarExpr(grad_value, grad_dtype, emitted_dtype) << " : " << zero << ";\n";
        mark_emitted();
        return var;
    }
    if (n.op == ExprOp::ROPE) {
        throw runtime_error("Nested RoPE inside an index-aware scalar source is not supported; materialize the inner RoPE first.");
    }
    if (n.op == ExprOp::TRANSPOSE) {
        throw runtime_error(
            "Nested transpose inside an index-aware scalar source is not supported; materialize the inner transpose first.");
    }

    if (n.op == ExprOp::TAKE_ALONG_AXIS) {
        if (group == nullptr) {
            throw runtime_error("take_along_axis index-aware emission requires specialized broadcast shape metadata.");
        }
        if (n.lhs >= group->node_dims.size() || n.rhs >= group->node_dims.size()) {
            throw runtime_error("take_along_axis child node index out of range for specialized broadcast metadata.");
        }
        const std::string selected_suffix = suffix + "_take_idx" + std::to_string(node_idx);
        const std::string selected_value = emitScalarValueAtIndex(ss, expr, n.rhs, idx_expr, selected_suffix, indent, emitted, group);
        const std::string source_idx = "take_source_idx_" + std::to_string(node_idx) + suffix;
        const std::string in_range = emitTakeAlongAxisSourceIndexForDomain(ss,
                                                                           n,
                                                                           group->node_dims[n.lhs],
                                                                           group->node_dims[n.rhs],
                                                                           idx_expr,
                                                                           selected_value,
                                                                           emittedScalarNodeValueDType(expr.nodes.at(n.rhs)),
                                                                           source_idx,
                                                                           indent,
                                                                           false);
        const std::string nested_suffix = suffix + "_take" + std::to_string(node_idx);
        const std::string source_value = emitScalarValueAtIndex(ss, expr, n.lhs, source_idx, nested_suffix, indent, emitted, group);
        const DataType source_dtype = emittedScalarNodeValueDType(expr.nodes.at(n.lhs));
        ss << indent << "const " << output_type << " " << var << " = " << in_range << " ? "
           << castScalarExpr(source_value, source_dtype, emitted_dtype) << " : " << castScalarExpr("0.0f", DataType::FP32, emitted_dtype)
           << ";\n";
        mark_emitted();
        return var;
    }

    auto child_value_as = [&](uint32_t child_idx, DataType target_dtype) -> std::string {
        const std::string child_value = emitScalarValueAtIndex(ss, expr, child_idx, idx_expr, suffix, indent, emitted, group);
        const DataType child_dtype = emittedScalarNodeValueDType(expr.nodes.at(child_idx));
        return castScalarExpr(child_value, child_dtype, target_dtype);
    };

    if (n.op == ExprOp::STRIDED_VIEW) {
        // Specialized groups carry physical dimensions after copy-dimension
        // markers have been resolved.  The original expression keeps the 0
        // marker for serialization and must not drive address arithmetic.
        const std::vector<uint64_t>& view_dims =
            group != nullptr && node_idx < group->node_dims.size() ? group->node_dims[node_idx] : n.view_dims;
        if (n.view_dims.empty() || n.view_dims.size() != n.view_strides.size() ||
            view_dims.size() != n.view_dims.size()) {
            throw runtime_error("Index-aware strided_view emission requires dimensions and strides with the same non-zero rank.");
        }

        // The flat packet emitters evaluate every lane of a packet, including tail lanes past
        // numel, so this decode keeps the outermost modulo: it keeps those lanes' (discarded)
        // reads inside the source view.
        const std::string source_idx = stridedViewForwardSourceIndexVar(node_idx, suffix);
        const std::string residual_var = "sv_residual_" + std::to_string(node_idx) + suffix;
        ss << indent << "unsigned long long " << residual_var << " = static_cast<unsigned long long>(" << idx_expr << ");\n";
        ss << indent << "unsigned long long " << source_idx << " = " << n.view_element_offset << "ULL;\n";
        for (int64_t axis = static_cast<int64_t>(view_dims.size()) - 1; axis >= 0; --axis) {
            const uint64_t dim = view_dims.at(static_cast<size_t>(axis));
            const uint64_t stride = n.view_strides.at(static_cast<size_t>(axis));
            if (dim == 0 || stride == 0) {
                throw runtime_error("Index-aware strided_view dimensions and strides must be non-zero.");
            }
            const std::string coord_var = "sv_coord_" + std::to_string(node_idx) + "_" + std::to_string(axis) + suffix;
            ss << indent << "const unsigned long long " << coord_var << " = " << residual_var << " % " << dim << "ULL;\n";
            ss << indent << residual_var << " /= " << dim << "ULL;\n";
            ss << indent << source_idx << " += " << coord_var << " * " << stride << "ULL;\n";
        }

        const std::string nested_suffix = suffix + "_sv" + std::to_string(node_idx);
        const std::string source_value = emitScalarValueAtIndex(ss, expr, n.lhs, source_idx, nested_suffix, indent, emitted, group);
        const DataType source_dtype = emittedScalarNodeValueDType(expr.nodes.at(n.lhs));
        ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(source_value, source_dtype, emitted_dtype)
           << ";\n";
        mark_emitted();
        return var;
    }

    if (n.op == ExprOp::RESHAPE || n.op == ExprOp::UNSQUEEZE || n.op == ExprOp::SQUEEZE) {
        const std::string source_value = emitScalarValueAtIndex(ss, expr, n.lhs, idx_expr, suffix, indent, emitted, group);
        const DataType source_dtype = emittedScalarNodeValueDType(expr.nodes.at(n.lhs));
        ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(source_value, source_dtype, emitted_dtype)
           << ";\n";
        mark_emitted();
        return var;
    }

    const DataType compute_dtype = requireNodeComputeDType(n);
    std::string compute_expr;
    if (n.op == ExprOp::WHERE) {
        // First to last, unlike emitIndexAwareScalarElementwiseExpr: this WHERE has always emitted its operands as separate
        // statements in this order, so every build's kernels have it.
        const std::string lhs = child_value_as(n.lhs, DataType::BOOLEAN);
        const std::string rhs = child_value_as(n.rhs, compute_dtype);
        const std::string aux = child_value_as(n.aux, compute_dtype);
        compute_expr = emitWhereComputeExpr(lhs, rhs, aux);
    } else {
        const std::optional<std::string> elementwise = emitIndexAwareScalarElementwiseExpr(n, compute_dtype, child_value_as);
        if (!elementwise.has_value()) {
            throw runtime_error("Unsupported op in index-aware scalar value emitter: " + to_string(static_cast<int>(n.op)));
        }
        compute_expr = elementwise.value();
    }

    ss << indent << "const " << output_type << " " << var << " = " << castScalarExpr(compute_expr, compute_dtype, emitted_dtype) << ";\n";
    mark_emitted();
    return var;
}

static void emitScalarStridedViewBackwardNode(std::ostringstream& ss,
                                              const PhysicalExpression& expr,
                                              uint32_t node_idx,
                                              const std::string& indent,
                                              const SpecializedBroadcastGroup* group = nullptr) {
    const ExprNode& n = expr.nodes.at(node_idx);
    if (n.lhs >= expr.nodes.size()) {
        throw runtime_error("strided_view_backward node has invalid lhs.");
    }

    const uint32_t grad_source_idx = n.lhs;

    const ExprNode& grad_source = expr.nodes.at(grad_source_idx);
    if (n.view_dims.empty() || n.view_dims.size() != n.view_strides.size()) {
        throw runtime_error("strided_view_backward requires view dimensions and strides with the same non-zero rank.");
    }
    if (n.fill_dims.empty()) {
        throw runtime_error("strided_view_backward requires non-empty source dimensions.");
    }

    const DataType emitted_dtype = emittedScalarNodeValueDType(n);
    const std::string output_type = scalarStorageType(emitted_dtype);

    ss << indent << "bool view_bw_in_view_" << node_idx << " = true;\n";
    ss << indent << "unsigned long long view_bw_residual_" << node_idx << " = static_cast<unsigned long long>(idx);\n";
    if (n.view_element_offset != 0) {
        ss << indent << "if (view_bw_residual_" << node_idx << " < " << n.view_element_offset << "ULL) {\n";
        ss << indent << "  view_bw_in_view_" << node_idx << " = false;\n";
        ss << indent << "} else {\n";
        ss << indent << "  view_bw_residual_" << node_idx << " -= " << n.view_element_offset << "ULL;\n";
        ss << indent << "}\n";
    }
    const std::vector<size_t> storage_axis_order = stridedViewBackwardStorageAxisOrder(n);
    std::vector<std::string> coords(n.view_dims.size());
    for (size_t axis = 0; axis < n.view_dims.size(); ++axis) {
        const uint64_t dim = n.view_dims.at(axis);
        const uint64_t stride = n.view_strides.at(axis);
        if (dim == 0 || stride == 0) {
            throw runtime_error("strided_view_backward dimensions and strides must be non-zero.");
        }
        coords[axis] = "coord_" + std::to_string(node_idx) + "_" + std::to_string(axis);
        ss << indent << "unsigned long long " << coords[axis] << " = 0ULL;\n";
    }
    for (size_t axis : storage_axis_order) {
        const uint64_t dim = n.view_dims.at(axis);
        const uint64_t stride = n.view_strides.at(axis);
        const std::string& coord = coords[axis];
        ss << indent << "if (view_bw_in_view_" << node_idx << ") {\n";
        ss << indent << "  " << coord << " = view_bw_residual_" << node_idx << " / " << stride << "ULL;\n";
        ss << indent << "  if (" << coord << " >= " << dim << "ULL) {\n";
        ss << indent << "    view_bw_in_view_" << node_idx << " = false;\n";
        ss << indent << "  } else {\n";
        ss << indent << "    view_bw_residual_" << node_idx << " -= " << coord << " * " << stride << "ULL;\n";
        ss << indent << "  }\n";
        ss << indent << "}\n";
    }
    ss << indent << "if (view_bw_residual_" << node_idx << " != 0ULL) view_bw_in_view_" << node_idx << " = false;\n";
    ss << indent << "unsigned long long view_bw_linear_" << node_idx << " = 0ULL;\n";
    for (size_t axis = 0; axis < n.view_dims.size(); ++axis) {
        ss << indent << "view_bw_linear_" << node_idx << " = view_bw_linear_" << node_idx << " * " << n.view_dims[axis] << "ULL + "
           << coords[axis] << ";\n";
    }
    std::string grad_value;
    if (group != nullptr) {
        if (group->node_dims.size() != expr.nodes.size()) {
            throw runtime_error("strided_view_backward requires per-node dimensions for broadcast-aware child emission.");
        }
        PerIndexValueScope scope;
        grad_value = emitIndexMappedScalarValue(ss,
                                                expr,
                                                *group,
                                                grad_source_idx,
                                                "view_bw_linear_" + std::to_string(node_idx),
                                                n.view_dims,
                                                indent,
                                                /*use_uint32_index_math=*/false,
                                                stridedViewBackwardSafeSuffix(node_idx),
                                                scope);
    } else {
        std::unordered_set<std::string> emitted;
        const std::string suffix = stridedViewBackwardSafeSuffix(node_idx);
        grad_value = emitScalarValueAtIndex(
            ss, expr, grad_source_idx, "view_bw_linear_" + std::to_string(node_idx), suffix, indent, emitted, group);
    }
    const DataType grad_value_dtype = emittedScalarNodeValueDType(grad_source);

    const std::string cast_load = castScalarExpr(grad_value, grad_value_dtype, emitted_dtype);
    const std::string zero = castScalarExpr("0.0f", DataType::FP32, emitted_dtype);
    ss << indent << "const " << output_type << " t" << node_idx << " = view_bw_in_view_" << node_idx << " ? " << cast_load << " : " << zero
       << ";\n";
}

// Static table of turns per position (freq / 2pi) for each pair, as float2 {hi, lo} (ropeTurnsPerPosition).
static std::string emitRopeTurnsTable(const ExprNode& n, uint64_t rotary_dim, bool long_rope_long_factors) {
    const std::vector<std::pair<float, float>> turns = ropeTurnsPerPosition(*n.rope, rotary_dim, long_rope_long_factors);
    std::ostringstream ss;
    ss << "{";
    for (size_t pair = 0; pair < turns.size(); ++pair) {
        ss << (pair == 0 ? "" : ", ") << "{" << emitScalarFpLiteral(turns[pair].first) << ", " << emitScalarFpLiteral(turns[pair].second) << "}";
    }
    ss << "}";
    return ss.str();
}

// Float-float ("double-float") helpers for emit-time tables: value -> {hi, lo} floats.
static std::pair<float, float> splitFloatFloat(long double v) {
    const float hi = static_cast<float>(v);
    return {hi, static_cast<float>(v - static_cast<long double>(hi))};
}

static std::string emitFloat2Literal(long double v) {
    const auto [hi, lo] = splitFloatFloat(v);
    return "{" + emitScalarFpLiteral(hi) + ", " + emitScalarFpLiteral(lo) + "}";
}

// DynamicNTK turns per position, evaluated in float-float (~45 bits) so the angle reduction that
// follows stays exact. The base depends on the runtime sequence length L:
//   base' = base * ratio^(R/(R-2)),  ratio = factor*L/orig - (factor-1)   (only when L > orig)
// so freq_i / 2pi = [base^(-2i/R) / 2pi] * ratio^(-c_i), c_i = 2i/(R-2), and
//   ratio^(-c_i) = 2^(-c_i * log2(ratio)).
// log2 and exp2 are table-driven: 65-entry tables (log2 of 1 + k/64, 2^(k/64)) leave arguments of
// at most 1/128, where five-term series suffice. Every rounded product that must stay rounded is
// pinned with __fmul_rn so nvcc cannot contract it into a neighbouring add. The work is uniform per
// kernel apart from the table reads and roughly 80 float operations per pair.
static void emitRopeDynamicNtkTurns(std::ostringstream& ss,
                                    const ExprNode& n,
                                    uint64_t rotary_dim,
                                    const std::string& effective_seq_len_expr,
                                    const std::string& indent) {
    const std::string in = indent + "    ";
    const long double R = static_cast<long double>(rotary_dim);
    const long double LN2 = 0.693147180559945309417232121458176568L;
    ExprNode unscaled = n;
    unscaled.rope->scaling_kind = RotaryScalingKind::None;
    ss << in << "static const float2 rope_turns_table[] = " << emitRopeTurnsTable(unscaled, rotary_dim, false) << ";\n";
    ss << in << "float2 rope_turns = rope_turns_table[rope_pair_index];\n";
    if (rotary_dim <= 2) {
        return;
    }
    {
        std::ostringstream t;
        t << "{";
        for (uint64_t i = 0; i < rotary_dim / 2; ++i) {
            t << (i ? ", " : "") << emitFloat2Literal(2.0L * static_cast<long double>(i) / (R - 2.0L));
        }
        t << "}";
        ss << in << "static const float2 rope_ntk_exponent[] = " << t.str() << ";\n";
    }
    {
        // {log2(c) hi, log2(c) lo, 1/c (float), c} for c = 1 + k/64.
        std::ostringstream t;
        t << "{";
        for (int k = 0; k <= 64; ++k) {
            const long double c = 1.0L + static_cast<long double>(k) / 64.0L;
            const auto [lhi, llo] = splitFloatFloat(std::log2(c));
            t << (k ? ", " : "") << "{" << emitScalarFpLiteral(lhi) << ", " << emitScalarFpLiteral(llo) << ", "
              << emitScalarFpLiteral(static_cast<float>(1.0L / c)) << ", " << emitScalarFpLiteral(static_cast<float>(c)) << "}";
        }
        t << "}";
        ss << in << "static const float4 rope_log2_table[] = " << t.str() << ";\n";
    }
    {
        std::ostringstream t;
        t << "{";
        for (int k = -32; k <= 32; ++k) {
            t << (k != -32 ? ", " : "") << emitFloat2Literal(std::exp2(static_cast<long double>(k) / 64.0L));
        }
        t << "}";
        ss << in << "static const float2 rope_exp2_table[] = " << t.str() << ";\n";
    }
    const long double factor = static_cast<long double>(n.rope->scaling_factor);
    const long double orig = static_cast<long double>(n.rope->original_max_position_embeddings);
    const auto [a_hi, a_lo] = splitFloatFloat(factor / orig);
    const auto [b_hi, b_lo] = splitFloatFloat(factor - 1.0L);
    const auto [ln2_hi, ln2_lo] = splitFloatFloat(LN2);
    const auto [log2e_hi, log2e_lo] = splitFloatFloat(1.0L / LN2);
    auto f = [](float v) { return emitScalarFpLiteral(v); };

    ss << in << "const float rope_seq_len = fmaxf(" << effective_seq_len_expr << " + "
       << emitScalarFpLiteral(static_cast<double>(std::max<int64_t>(0, n.rope->position_offset))) << ", 1.0f);\n";
    ss << in << "if (rope_seq_len > " << emitScalarFpLiteral(static_cast<double>(n.rope->original_max_position_embeddings)) << ") {\n";
    const std::string b = in + "  ";
    // ratio = A*L - B, A = factor/orig, B = factor - 1 (float-float; L is an exact integer).
    ss << b << "const float rope_p_hi = __fmul_rn(" << f(a_hi) << ", rope_seq_len);\n";
    ss << b << "const float rope_p_lo = fmaf(" << f(a_lo) << ", rope_seq_len, fmaf(" << f(a_hi) << ", rope_seq_len, -rope_p_hi));\n";
    ss << b << "const float rope_q_s = rope_p_hi - " << f(b_hi) << ";\n";
    ss << b << "const float rope_q_bb = rope_q_s - rope_p_hi;\n";
    ss << b << "const float rope_q_e = (rope_p_hi - (rope_q_s - rope_q_bb)) + (-" << f(b_hi) << " - rope_q_bb);\n";
    ss << b << "const float rope_q_l = rope_q_e + (rope_p_lo - " << f(b_lo) << ");\n";
    ss << b << "const float rope_r_hi = rope_q_s + rope_q_l;\n";
    ss << b << "const float rope_r_lo = rope_q_l - (rope_r_hi - rope_q_s);\n";
    // log2(ratio): ratio = 2^e * m, m in [1, 2); m = c_k * (1 + v), |v| <= 1/128.
    ss << b << "const int rope_r_bits = __float_as_int(rope_r_hi);\n";
    ss << b << "const int rope_r_exp = (rope_r_bits >> 23) - 127;\n";
    ss << b << "const float rope_m = __int_as_float((rope_r_bits & 0x007fffff) | 0x3f800000);\n";
    ss << b << "const float rope_m_lo = rope_r_lo * __int_as_float((127 - rope_r_exp) << 23);\n";
    ss << b << "const float4 rope_lt = rope_log2_table[__float2int_rn((rope_m - 1.0f) * 64.0f)];\n";
    ss << b << "const float rope_d = rope_m - rope_lt.w;\n";
    ss << b << "const float rope_v0 = __fmul_rn(rope_d, rope_lt.z);\n";
    ss << b << "const float rope_v0_lo = (fmaf(-rope_v0, rope_lt.w, rope_d) + rope_m_lo) * rope_lt.z;\n";
    // Renormalize: the series below evaluates its higher-order terms from v_hi alone, which is only
    // accurate if v_lo is within half an ulp of v_hi (m_lo can be large next to a small v).
    ss << b << "const float rope_v_hi = rope_v0 + rope_v0_lo;\n";
    ss << b << "const float rope_v_lo = rope_v0_lo - (rope_v_hi - rope_v0);\n";
    // ln(1 + v) = v - v^2/2 + v^3/3 - ...; v^2/2 in float-float, the rest in float.
    ss << b << "const float rope_v2_hi = __fmul_rn(rope_v_hi, rope_v_hi);\n";
    ss << b << "const float rope_v2_lo = fmaf(rope_v_hi, rope_v_hi, -rope_v2_hi) + 2.0f * rope_v_hi * rope_v_lo;\n";
    ss << b << "const float rope_v3 = rope_v2_hi * rope_v_hi * (0.333333343f - rope_v_hi * (0.25f - rope_v_hi * (0.200000003f - "
                "rope_v_hi * 0.166666672f)));\n";
    ss << b << "const float rope_ln_s = rope_v_hi - 0.5f * rope_v2_hi;\n";
    ss << b << "const float rope_ln_e = (rope_v_hi - rope_ln_s) - 0.5f * rope_v2_hi;\n";
    ss << b << "const float rope_ln_l = rope_ln_e + rope_v_lo - 0.5f * rope_v2_lo + rope_v3;\n";
    ss << b << "const float rope_ln_hi = rope_ln_s + rope_ln_l;\n";
    ss << b << "const float rope_ln_lo = rope_ln_l - (rope_ln_hi - rope_ln_s);\n";
    // log2(1 + v) = ln(1 + v) / ln 2, then + e + log2(c_k).
    ss << b << "const float rope_g_hi = __fmul_rn(rope_ln_hi, " << f(log2e_hi) << ");\n";
    ss << b << "const float rope_g_lo = fmaf(rope_ln_hi, " << f(log2e_hi) << ", -rope_g_hi) + fmaf(rope_ln_hi, " << f(log2e_lo)
       << ", rope_ln_lo * " << f(log2e_hi) << ");\n";
    ss << b << "const float rope_eb = static_cast<float>(rope_r_exp) + rope_lt.x;\n";
    ss << b << "const float rope_eb_e = (static_cast<float>(rope_r_exp) - rope_eb) + rope_lt.x;\n";
    ss << b << "const float rope_l2_s = rope_eb + rope_g_hi;\n";
    ss << b << "const float rope_l2_bb = rope_l2_s - rope_eb;\n";
    ss << b << "const float rope_l2_e = (rope_eb - (rope_l2_s - rope_l2_bb)) + (rope_g_hi - rope_l2_bb);\n";
    ss << b << "const float rope_l2_l = rope_l2_e + rope_eb_e + rope_lt.y + rope_g_lo;\n";
    ss << b << "const float rope_l2_hi = rope_l2_s + rope_l2_l;\n";
    ss << b << "const float rope_l2_lo = rope_l2_l - (rope_l2_hi - rope_l2_s);\n";
    // x = -c_i * log2(ratio), in [-R/(R-2) * log2(ratio), 0].
    ss << b << "const float2 rope_c = rope_ntk_exponent[rope_pair_index];\n";
    ss << b << "const float rope_x_hi = -__fmul_rn(rope_c.x, rope_l2_hi);\n";
    ss << b << "const float rope_x_lo = -(fmaf(rope_c.x, rope_l2_hi, rope_x_hi) + fmaf(rope_c.x, rope_l2_lo, rope_c.y * rope_l2_hi));\n";
    // 2^x = 2^n * 2^(k/64) * e^u, u = (x - n - k/64) * ln 2, |u| <= ln2/128.
    ss << b << "const float rope_xn = rintf(rope_x_hi);\n";
    ss << b << "const float rope_f = rope_x_hi - rope_xn;\n";
    ss << b << "const float rope_fk = rintf(rope_f * 64.0f);\n";
    ss << b << "const float rope_t = rope_f - rope_fk * 0.015625f;\n";
    ss << b << "const float rope_u0 = __fmul_rn(rope_t, " << f(ln2_hi) << ");\n";
    ss << b << "const float rope_u0_lo = fmaf(rope_t, " << f(ln2_hi) << ", -rope_u0) + fmaf(rope_t, " << f(ln2_lo) << ", rope_x_lo * "
       << f(ln2_hi) << ");\n";
    // Renormalize: x_lo (up to half an ulp of |x| <= 16) can be large next to a small t.
    ss << b << "const float rope_u_hi = rope_u0 + rope_u0_lo;\n";
    ss << b << "const float rope_u_lo = rope_u0_lo - (rope_u_hi - rope_u0);\n";
    ss << b << "const float rope_u2_hi = __fmul_rn(rope_u_hi, rope_u_hi);\n";
    ss << b << "const float rope_u2_lo = fmaf(rope_u_hi, rope_u_hi, -rope_u2_hi) + 2.0f * rope_u_hi * rope_u_lo;\n";
    ss << b << "const float rope_u3 = rope_u2_hi * rope_u_hi * (0.166666672f + rope_u_hi * (0.0416666679f + rope_u_hi * "
                "0.00833333377f));\n";
    ss << b << "const float rope_em_s = rope_u_hi + 0.5f * rope_u2_hi;\n";
    ss << b << "const float rope_em_e = (rope_u_hi - rope_em_s) + 0.5f * rope_u2_hi;\n";
    ss << b << "const float rope_em_l = rope_em_e + rope_u_lo + 0.5f * rope_u2_lo + rope_u3;\n";
    ss << b << "const float2 rope_et = rope_exp2_table[__float2int_rn(rope_fk) + 32];\n";
    ss << b << "const float rope_pe_hi = __fmul_rn(rope_et.x, rope_em_s);\n";
    ss << b << "const float rope_pe_lo = fmaf(rope_et.x, rope_em_s, -rope_pe_hi) + fmaf(rope_et.x, rope_em_l, rope_et.y * rope_em_s);\n";
    ss << b << "const float rope_w_s = rope_et.x + rope_pe_hi;\n";
    ss << b << "const float rope_w_e = (rope_et.x - rope_w_s) + rope_pe_hi;\n";
    ss << b << "const float rope_scale = __int_as_float((__float2int_rn(rope_xn) + 127) << 23);\n";
    ss << b << "const float rope_w_hi = rope_w_s * rope_scale;\n";
    ss << b << "const float rope_w_lo = (rope_w_e + rope_et.y + rope_pe_lo) * rope_scale;\n";
    // turns = [base^(-2i/R) / 2pi] * ratio^(-c_i).
    ss << b << "const float rope_tn_hi = __fmul_rn(rope_turns.x, rope_w_hi);\n";
    ss << b << "const float rope_tn_lo = fmaf(rope_turns.x, rope_w_hi, -rope_tn_hi) + fmaf(rope_turns.x, rope_w_lo, rope_turns.y * rope_w_hi);\n";
    ss << b << "rope_turns = make_float2(rope_tn_hi, rope_tn_lo);\n";
    ss << in << "}\n";
}

// Emits rope_s / rope_c for one RoPE pair: position (from seq_coord or position ids), frequency
// for the pair index (scaling kinds included), sincos, attention factor and inverse sign. Expects
// unsigned long long rope_pair_index and rope_rotary_dim in scope. Shared by the per-element
// emitter and the pair-per-thread kernel, so both compute identical angles.
void emitRopeSinCos(std::ostringstream& ss,
                    const PhysicalExpression& expr,
                    uint32_t node_idx,
                    const std::string& seq_coord,
                    const std::string& effective_seq_len_expr,
                    const std::string& indent,
                    const SpecializedBroadcastGroup* group,
                    std::optional<uint64_t> static_sequence_length) {
    const ExprNode& n = expr.nodes.at(node_idx);
        if (n.rope_position_ids_node != UINT32_MAX) {
            std::unordered_set<std::string> position_emitted;
            const std::string position_value = emitScalarValueAtIndex(
                ss,
                expr,
                n.rope_position_ids_node,
                seq_coord,
                "_rope_position_" + std::to_string(node_idx),
                indent + "    ",
                position_emitted,
                group);
            const DataType position_dtype = emittedScalarNodeValueDType(expr.nodes.at(n.rope_position_ids_node));
            ss << indent << "    float rope_position = "
               << castScalarExpr(position_value, position_dtype, DataType::FP32) << ";\n";
        } else {
            ss << indent << "    float rope_position = static_cast<float>(" << seq_coord << ") + "
               << emitScalarFpLiteral(static_cast<double>(n.rope->position_offset)) << ";\n";
        }
        // The angle is evaluated in turns (theta / 2pi) and reduced exactly, so it is accurate to
        // ~1e-7 rad at any position. A plain float product position * freq is off by up to half
        // an ulp of theta (2e-3 rad at position 32768, 8e-3 at 131072, 6e-2 at 2^20), and
        // sincosf of a large theta takes its slow (local-memory) argument-reduction path.
        //   turns per position  g = freq / 2pi, held as two floats g_hi + g_lo (~48 bits)
        //   t = position * g    as t_hi + t_lo, with the rounding error of position * g_hi
        //                       recovered exactly by an FMA
        //   r = (t_hi - rint(t_hi)) + t_lo, where t_hi - rint(t_hi) is exact
        //   sin/cos(2pi r) = sincospif(2r), whose argument reduction is exact and cheap.
        uint64_t rotary_dim = n.rope->rotary_dim;
        if (rotary_dim == 0 && group != nullptr && n.rope->head_dim_axis < group->output_dims.size()) {
            rotary_dim = group->output_dims[n.rope->head_dim_axis];
        }
        const bool known_rotary_dim = rotary_dim >= 2 && rotary_dim % 2 == 0 && rotary_dim <= 4096;
        const bool static_frequencies = n.rope->scaling_kind != RotaryScalingKind::DynamicNTK && known_rotary_dim;
        if (n.rope->scaling_kind == RotaryScalingKind::DynamicNTK && known_rotary_dim && static_sequence_length.has_value()) {
            // The sequence length is an emit-time constant here (the pair kernel has no dynamic
            // effective-length input), so DynamicNTK's scaled base is too: compute it in long double
            // and read the frequencies from a table like the static kinds, at no runtime cost.
            ExprNode scaled = n;
            scaled.rope = ropeWithDynamicNtkResolved(*n.rope, rotary_dim, *static_sequence_length);
            ss << indent << "    static const float2 rope_turns_table[] = " << emitRopeTurnsTable(scaled, rotary_dim, false) << ";\n";
            ss << indent << "    const float2 rope_turns = rope_turns_table[rope_pair_index];\n";
        } else if (n.rope->scaling_kind == RotaryScalingKind::DynamicNTK && known_rotary_dim) {
            emitRopeDynamicNtkTurns(ss, n, rotary_dim, effective_seq_len_expr, indent);
        } else if (static_frequencies) {
            // Every kind but DynamicNTK has frequencies that depend only on the pair index and
            // emit-time constants: compute them in double (Linear's 1/factor folded in) and split.
            if (n.rope->scaling_kind == RotaryScalingKind::LongRope) {
                if (n.rope->long_rope_short_factors.empty() || n.rope->long_rope_long_factors.empty()) {
                    throw runtime_error("LongRoPE code generation requires non-empty short/long factor lists.");
                }
                ss << indent << "    const float rope_seq_len = fmaxf(" << effective_seq_len_expr << " + "
                   << emitScalarFpLiteral(static_cast<double>(std::max<int64_t>(0, n.rope->position_offset))) << ", 1.0f);\n";
                ss << indent << "    static const float2 rope_turns_short[] = " << emitRopeTurnsTable(n, rotary_dim, false) << ";\n";
                ss << indent << "    static const float2 rope_turns_long[] = " << emitRopeTurnsTable(n, rotary_dim, true) << ";\n";
                ss << indent << "    const float2 rope_turns = rope_seq_len > "
                   << emitScalarFpLiteral(static_cast<double>(n.rope->original_max_position_embeddings))
                   << " ? rope_turns_long[rope_pair_index] : rope_turns_short[rope_pair_index];\n";
            } else {
                // static: one copy in device memory, not a per-thread local array.
                ss << indent << "    static const float2 rope_turns_table[] = " << emitRopeTurnsTable(n, rotary_dim, false) << ";\n";
                ss << indent << "    const float2 rope_turns = rope_turns_table[rope_pair_index];\n";
            }
        } else {
            // Runtime float frequency, only when the rotary dim is unknown at emit time. The product
            // and reduction are still exact, but the float frequency itself carries ~1 ulp of error.
            if (n.rope->scaling_kind == RotaryScalingKind::Linear) {
                ss << indent << "    rope_position = rope_position / " << emitScalarFpLiteral(n.rope->scaling_factor) << ";\n";
            }
            ss << indent << "    float rope_base = " << emitScalarFpLiteral(n.rope->base) << ";\n";
            ss << indent << "    float rope_freq = 0.0f;\n";
            if (n.rope->scaling_kind == RotaryScalingKind::DynamicNTK) {
                ss << indent << "    const float rope_seq_len = fmaxf(" << effective_seq_len_expr << " + "
                   << emitScalarFpLiteral(static_cast<double>(std::max<int64_t>(0, n.rope->position_offset))) << ", 1.0f);\n";
                ss << indent << "    const float rope_original_max = "
                   << emitScalarFpLiteral(static_cast<double>(n.rope->original_max_position_embeddings)) << ";\n";
                ss << indent << "    if (rope_seq_len > rope_original_max && rope_rotary_dim > 2ULL) {\n";
                ss << indent << "      const float rope_ntk_ratio = (" << emitScalarFpLiteral(n.rope->scaling_factor)
                   << " * rope_seq_len / rope_original_max) - (" << emitScalarFpLiteral(n.rope->scaling_factor) << " - 1.0f);\n";
                ss << indent
                   << "      rope_base = rope_base * powf(rope_ntk_ratio, static_cast<float>(rope_rotary_dim) / "
                      "static_cast<float>(rope_rotary_dim - 2ULL));\n";
                ss << indent << "    }\n";
                ss << indent
                   << "    rope_freq = powf(rope_base, -2.0f * static_cast<float>(rope_pair_index) / static_cast<float>(rope_rotary_dim));\n";
            } else {
                ss << indent
                   << "    rope_freq = powf(rope_base, -2.0f * static_cast<float>(rope_pair_index) / static_cast<float>(rope_rotary_dim));\n";
            }
            constexpr double INV_TWO_PI = 0.15915494309189533577;
            const float inv_two_pi_hi = static_cast<float>(INV_TWO_PI);
            const float inv_two_pi_lo = static_cast<float>(INV_TWO_PI - static_cast<double>(inv_two_pi_hi));
            ss << indent << "    const float rope_turns_hi = __fmul_rn(rope_freq, " << emitScalarFpLiteral(inv_two_pi_hi) << ");\n";
            ss << indent << "    const float2 rope_turns = make_float2(rope_turns_hi, fmaf(rope_freq, "
               << emitScalarFpLiteral(inv_two_pi_lo) << ", fmaf(rope_freq, " << emitScalarFpLiteral(inv_two_pi_hi)
               << ", -rope_turns_hi)));\n";
        }
        // __fmul_rn: t_hi must stay the rounded product. If nvcc contracted it into the following
        // subtraction, t_lo (its exact rounding error) would be counted twice.
        ss << indent << "    const float rope_t_hi = __fmul_rn(rope_position, rope_turns.x);\n";
        ss << indent << "    const float rope_t_lo = fmaf(rope_position, rope_turns.y, fmaf(rope_position, rope_turns.x, -rope_t_hi));\n";
        ss << indent << "    const float rope_r = (rope_t_hi - rintf(rope_t_hi)) + rope_t_lo;\n";
        ss << indent << "    float rope_s;\n";
        ss << indent << "    float rope_c;\n";
        ss << indent << "    sincospif(2.0f * rope_r, &rope_s, &rope_c);\n";
        if (n.rope->attention_factor != 1.0) {
            ss << indent << "    rope_s *= " << emitScalarFpLiteral(n.rope->attention_factor) << ";\n";
            ss << indent << "    rope_c *= " << emitScalarFpLiteral(n.rope->attention_factor) << ";\n";
        }
        if (n.rope->inverse) {
            ss << indent << "    rope_s = -rope_s;\n";
        }
}

// The flat index of a DROPOUT node at the domain index `idx_expr`: the domain index itself in a flat stage, and in a
// broadcast group for a node of the group's size; otherwise the node's own row-major index, decoded from it.
static std::string emitDropOutIndex(std::ostringstream& ss,
                                    uint32_t node_idx,
                                    const std::string& idx_expr,
                                    const std::string& suffix,
                                    const std::string& indent,
                                    const SpecializedBroadcastGroup* group) {
    if (group == nullptr || node_idx >= group->node_dims.size()) {
        return idx_expr;
    }
    const std::vector<uint64_t>& node_dims = group->node_dims[node_idx];
    if (productDims(node_dims) == productDims(group->output_dims)) {
        return idx_expr;
    }
    const std::string var = "t" + std::to_string(node_idx) + suffix + "_dropout_idx";
    emitBroadcastOffsetForDomain(ss, node_dims, group->output_dims, idx_expr, var, indent, /*use_uint32_index_math=*/false);
    return var;
}

// A DROPOUT node's value (DropOutMask.h): `value` in FP32, kept and scaled, or 0.
static std::string emitDropOutComputeExpr(const ExprNode& n,
                                          const std::string& value,
                                          const std::string& seed,
                                          const std::string& sequence,
                                          const std::string& index,
                                          DataType compute_dtype) {
    if (compute_dtype != DataType::FP32) {
        throw runtime_error("Dropout computes in FP32.");
    }
    const float probability = static_cast<float>(n.scalar_fp);
    if (probability >= 1.0f) {
        return "0.0f";
    }
    return "(thor_dropout_keeps(static_cast<unsigned long long>(" + index + "), static_cast<unsigned long long>(" + seed +
           "), static_cast<unsigned long long>(" + sequence + "), " + emitScalarFpLiteral(static_cast<double>(probability)) +
           ") ? (" + value + ") * " + emitScalarFpLiteral(static_cast<double>(dropOutKeptScale(probability))) + " : 0.0f)";
}

std::string emitResolvedScalarValueExprSuffixed(const PhysicalExpression& expr,
                                                uint32_t node_idx,
                                                DataType target_dtype,
                                                const std::string& suffix) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Node index out of range in suffixed resolved scalar emitter query.");
    }

    double constant_value = 0.0;
    if (tryGetEmitterConstantValue(expr, node_idx, constant_value)) {
        return castScalarExpr(emitScalarFpLiteral(constant_value), DataType::FP32, target_dtype);
    }

    uint32_t source_idx = UINT32_MAX;
    if (tryGetEmitterAliasSource(expr, node_idx, source_idx)) {
        return emitResolvedScalarValueExprSuffixed(expr, source_idx, target_dtype, suffix);
    }

    const DataType source_dtype = emittedScalarNodeValueDType(expr.nodes[node_idx]);
    return castScalarExpr(refWithSuffix(node_idx, suffix), source_dtype, target_dtype);
}

static void emitScalarAliasNodeSuffixed(std::ostringstream& ss,
                                        const PhysicalExpression& expr,
                                        uint32_t node_idx,
                                        uint32_t source_node_idx,
                                        const std::string& suffix,
                                        const std::string& indent) {
    const DataType emitted_dtype = emittedScalarNodeValueDType(expr.nodes[node_idx]);
    const std::string output_type = scalarStorageType(emitted_dtype);
    ss << indent << "const " << output_type << " " << refWithSuffix(node_idx, suffix) << " = "
       << emitResolvedScalarValueExprSuffixed(expr, source_node_idx, emitted_dtype, suffix) << ";\n";
}

// Which values a scalar node definition writes. Own: the kernel's own value t<i>, each input read at idx, or with
// OwnBroadcast at its broadcast offset; strided-view backward and RoPE are written only here. Suffixed: a copy
// t<i><suffix> (a RoPE peer, a packet lane, an index-mapped read), each input read as the caller says.
enum class ScalarNodeValues { Own, OwnBroadcast, Suffixed };

// The scalar lane form's node definition, written once for both kinds of value (emitScalarNode, emitScalarNodeSuffixed).
// Each kind keeps its own error messages.
static void emitScalarNodeDefinition(std::ostringstream& ss,
                                     const PhysicalExpression& expr,
                                     uint32_t node_idx,
                                     ScalarNodeValues values,
                                     const std::string& idx_expr,
                                     const std::string& suffix,
                                     const std::string& indent,
                                     const std::string& flat_chunk_lane_expr,
                                     uint32_t flat_elements_per_thread,
                                     const std::function<std::string(uint32_t)>& input_slot_value,
                                     const SpecializedBroadcastGroup* group) {
    const bool own = values != ScalarNodeValues::Suffixed;
    const ExprNode& n = expr.nodes[node_idx];
    const DataType emitted_dtype = emittedScalarNodeValueDType(n);
    const std::string output_type = scalarStorageType(emitted_dtype);
    const std::string name = refWithSuffix(node_idx, suffix);

    const auto resolved = [&](uint32_t idx, DataType target_dtype) -> std::string {
        return own ? emitResolvedScalarValueExpr(expr, idx, target_dtype)
                   : emitResolvedScalarValueExprSuffixed(expr, idx, target_dtype, suffix);
    };
    const auto emit_alias = [&](uint32_t source_idx) {
        if (own) {
            emitScalarAliasNode(ss, expr, node_idx, source_idx, indent);
        } else {
            emitScalarAliasNodeSuffixed(ss, expr, node_idx, source_idx, suffix, indent);
        }
    };

    double folded_constant = 0.0;
    if (!isInputOp(n.op) &&
        tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
        const std::string literal = emitScalarFpLiteral(folded_constant);
        ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(literal, DataType::FP32, emitted_dtype) << ";\n";
        return;
    }

    switch (n.op) {
        case ExprOp::STRIDED_VIEW_BACKWARD:
            if (!own) {
                throw runtime_error("strided_view_backward is index-aware and is only supported by the scalar flat fused emitter.");
            }
            emitScalarStridedViewBackwardNode(ss, expr, node_idx, indent, group);
            return;

        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            emit_alias(n.lhs);
            return;

        case ExprOp::INPUT: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            std::string input_expr;
            if (values == ScalarNodeValues::OwnBroadcast) {
                input_expr = "in" + std::to_string(n.input_slot) + "[in" + std::to_string(n.input_slot) + "_offset]";
            } else if (input_slot_value) {
                input_expr = input_slot_value(n.input_slot);
            } else {
                input_expr = flat_chunk_lane_expr.empty()
                                 ? ("in" + std::to_string(n.input_slot) + "[" + idx_expr + "]")
                                 : emitChunkLaneReadExpr(
                                       "in" + std::to_string(n.input_slot) + "_chunk",
                                       chunkScalarTypeForBytes(dataTypeStorageBytes(input_tensor_dtype) * flat_elements_per_thread),
                                       input_tensor_dtype,
                                       flat_chunk_lane_expr,
                                       "in" + std::to_string(n.input_slot) + "_chunk_data",
                                       flat_elements_per_thread);
            }
            ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(input_expr, input_tensor_dtype, emitted_dtype)
               << ";\n";
            return;
        }

        case ExprOp::RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            ss << indent << "const " << output_type << " " << name << " = "
               << castScalarExpr("in" + std::to_string(n.input_slot), input_tensor_dtype, emitted_dtype) << ";\n";
            return;
        }

        case ExprOp::TENSOR_RUNTIME_SCALAR: {
            const DataType input_tensor_dtype = requireNodeInputTensorDType(n);
            const std::string input_storage_type = scalarStorageType(input_tensor_dtype);
            const std::string input_expr = "reinterpret_cast<const " + input_storage_type + "*>(in" + std::to_string(n.input_slot) + ")[0]";
            ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(input_expr, input_tensor_dtype, emitted_dtype)
               << ";\n";
            return;
        }

        case ExprOp::SCALAR_FP: {
            const std::string literal = emitScalarFpLiteral(n.scalar_fp);
            ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(literal, DataType::FP32, emitted_dtype) << ";\n";
            return;
        }

        case ExprOp::FILL: {
            const std::string literal = emitScalarFpLiteral(n.scalar_fp);
            ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(literal, DataType::FP32, emitted_dtype) << ";\n";
            return;
        }

        default:
            break;
    }

    if (n.op == ExprOp::ROPE) {
        if (!own) {
            throw runtime_error("Nested RoPE inside a suffixed peer expression is not supported; materialize the inner RoPE first.");
        }
        if (values != ScalarNodeValues::OwnBroadcast) {
            throw runtime_error("RoPE fused emission requires specialized index-aware broadcast launch.");
        }
        if (n.rope->base <= 0.0 || n.rope->scaling_factor <= 0.0) {
            throw runtime_error("Invalid RoPE base/scaling factor during code generation.");
        }
        // c_<axis> are output-axis coordinates; they name the RoPE head/sequence axes only when
        // the RoPE result has the output's rank (leading broadcast dims of size 1 are fine).
        if (group != nullptr && node_idx < group->node_dims.size() && !group->node_dims[node_idx].empty() &&
            group->node_dims[node_idx].size() != group->output_dims.size()) {
            throw runtime_error("RoPE fused emission requires the RoPE result rank to match the fused stage output rank.");
        }
        (void)requireNodeComputeDType(n);
        const std::string current_value = emitResolvedScalarValueExpr(expr, n.lhs, DataType::FP32);
        const std::string dim_coord = ropeAxisCoordVar(n.rope->head_dim_axis);
        std::string seq_coord = ropeAxisCoordVar(n.rope->sequence_axis);
        const std::string head_dim_extent = ropeAxisDimVar(n.rope->head_dim_axis);
        std::string seq_extent = ropeAxisDimVar(n.rope->sequence_axis);
        // A RoPE result broadcast along its sequence axis (sequence dim 1 in a longer output) has one position, 0, and a
        // sequence length of 1: the output's sequence coordinate would rotate each broadcast copy by a different angle.
        // Along the head-dim axis a broadcast RoPE result has no meaning.
        if (group != nullptr && node_idx < group->node_dims.size() && !group->node_dims[node_idx].empty()) {
            const std::vector<uint64_t>& rope_dims = group->node_dims[node_idx];
            const uint32_t seq_axis = n.rope->sequence_axis;
            const uint32_t head_axis = n.rope->head_dim_axis;
            if (seq_axis >= rope_dims.size() || head_axis >= rope_dims.size()) {
                throw runtime_error("RoPE fused emission: the sequence or head-dim axis is outside the RoPE result.");
            }
            if (rope_dims[head_axis] != group->output_dims[head_axis]) {
                throw runtime_error("RoPE fused emission: a RoPE result broadcast along its head-dim axis is not supported.");
            }
            if (rope_dims[seq_axis] != group->output_dims[seq_axis]) {
                if (rope_dims[seq_axis] != 1) {
                    throw runtime_error("RoPE fused emission: the RoPE result's sequence axis does not broadcast to the output.");
                }
                seq_coord = "0ULL";
                seq_extent = "1ULL";
            }
        }
        const std::string effective_seq_len_expr =
            n.rope_effective_sequence_length_node == UINT32_MAX
                ? std::string("static_cast<float>(") + seq_extent + ")"
                : emitResolvedScalarValueExpr(expr, n.rope_effective_sequence_length_node, DataType::FP32);
        const std::string rotary_dim_expr = n.rope->rotary_dim == 0 ? head_dim_extent : emitUnsignedLiteral(n.rope->rotary_dim, true);
        const std::string peer_suffix = "_rope_peer_" + std::to_string(node_idx);

        ss << indent << output_type << " " << name << ";\n";
        ss << indent << "{\n";
        ss << indent << "  const unsigned long long rope_dim_coord = static_cast<unsigned long long>(" << dim_coord << ");\n";
        ss << indent << "  const unsigned long long rope_rotary_dim = static_cast<unsigned long long>(" << rotary_dim_expr << ");\n";
        ss << indent << "  if (rope_dim_coord >= rope_rotary_dim) {\n";
        ss << indent << "    " << name << " = " << castScalarExpr(current_value, DataType::FP32, emitted_dtype) << ";\n";
        ss << indent << "  } else {\n";
        ss << indent << "    const bool rope_interleaved = " << (n.rope->interleaved ? "true" : "false") << ";\n";
        ss << indent << "    const unsigned long long rope_half_dim = rope_rotary_dim / 2ULL;\n";
        ss << indent
           << "    const bool rope_first_lane = rope_interleaved ? ((rope_dim_coord & 1ULL) == 0ULL) : (rope_dim_coord < rope_half_dim);\n";
        ss << indent
           << "    const unsigned long long rope_pair_index = rope_interleaved ? (rope_dim_coord >> 1ULL) : (rope_dim_coord < "
              "rope_half_dim ? rope_dim_coord : rope_dim_coord - rope_half_dim);\n";
        ss << indent << "    const unsigned long long rope_peer_abs_delta = rope_interleaved ? 1ULL : rope_half_dim;\n";
        ss << indent
           << "    const unsigned long long rope_peer_idx = rope_first_lane ? (static_cast<unsigned long long>(idx) + rope_peer_abs_delta) "
              ": (static_cast<unsigned long long>(idx) - rope_peer_abs_delta);\n";

        // The partner lane differs from this lane only in the head-dim coordinate, which is the
        // innermost (stride-1) output axis. Each input's partner element is therefore at that
        // input's own broadcast offset moved by delta * (its innermost stride): the stride is 0
        // for an input broadcast along the head dim and the row pitch of a non-dense view is
        // irrelevant. Reading inputs at the flat output index rope_peer_idx would ignore both.
        const auto peer_input_value = [&](uint32_t input_slot) -> std::string {
            if (group == nullptr) {
                throw runtime_error("RoPE fused emission requires the broadcast group to address partner inputs.");
            }
            const std::optional<size_t> used_i = findUsedInputSlotIndex(group, input_slot);
            if (!used_i.has_value()) {
                throw runtime_error("RoPE partner subgraph references an input outside its broadcast group.");
            }
            const std::string offset = "in" + std::to_string(input_slot) + "_offset";
            const uint64_t inner_stride = specializedBroadcastInnermostInputStride(*group, used_i.value());
            std::string peer_offset = offset;
            if (inner_stride != 0ULL) {
                const std::string step =
                    inner_stride == 1ULL ? std::string("rope_peer_abs_delta") : "rope_peer_abs_delta * " + std::to_string(inner_stride) + "ULL";
                peer_offset = "(rope_first_lane ? (static_cast<unsigned long long>(" + offset + ") + " + step +
                              ") : (static_cast<unsigned long long>(" + offset + ") - " + step + "))";
            }
            return "in" + std::to_string(input_slot) + "[" + peer_offset + "]";
        };

        std::unordered_set<uint32_t> rope_required;
        collectRequiredNodes(expr, n.lhs, rope_required);
        for (uint32_t dep_idx = 0; dep_idx < node_idx; ++dep_idx) {
            if (!rope_required.contains(dep_idx) || !shouldEmitScalarNodeDefinition(expr, dep_idx)) {
                continue;
            }
            emitScalarNodeSuffixed(ss, expr, dep_idx, "rope_peer_idx", peer_suffix, indent + "    ", "", 0, peer_input_value, nullptr);
        }

        emitRopeSinCos(ss, expr, node_idx, seq_coord, effective_seq_len_expr, indent, group);
        const std::string peer_value = emitResolvedScalarValueExprSuffixed(expr, n.lhs, DataType::FP32, peer_suffix);
        ss << indent << "    const float rope_current = " << current_value << ";\n";
        ss << indent << "    const float rope_peer = " << peer_value << ";\n";
        ss << indent
           << "    const float rope_out = rope_first_lane ? (rope_current * rope_c - rope_peer * rope_s) : (rope_peer * rope_s + "
              "rope_current * rope_c);\n";
        ss << indent << "    " << name << " = " << castScalarExpr("rope_out", DataType::FP32, emitted_dtype) << ";\n";
        ss << indent << "  }\n";
        ss << indent << "}\n";
        return;
    }

    const DataType compute_dtype = requireNodeComputeDType(n);

    auto child_value = [&](uint32_t child_idx) -> std::string {
        if (child_idx >= expr.nodes.size()) {
            throw runtime_error(own ? "Child node index out of range in fused stage emitter."
                                    : "Child node index out of range in suffixed fused stage emitter.");
        }
        return resolved(child_idx, compute_dtype);
    };

    if (n.op == ExprOp::STRIDED_VIEW || n.op == ExprOp::TAKE_ALONG_AXIS) {
        std::unordered_set<std::string> emitted;
        const std::string nested_suffix = suffix + (n.op == ExprOp::TAKE_ALONG_AXIS ? "_takenode" : "_svnode") + std::to_string(node_idx);
        // A suffixed read is not given the broadcast group.
        const std::string value =
            emitScalarValueAtIndex(ss, expr, node_idx, idx_expr, nested_suffix, indent, emitted, own ? group : nullptr);
        ss << indent << "const " << output_type << " " << name << " = "
           << castScalarExpr(value, emittedScalarNodeValueDType(n), emitted_dtype) << ";\n";
        return;
    }

    if (n.op == ExprOp::RESHAPE || n.op == ExprOp::UNSQUEEZE || n.op == ExprOp::SQUEEZE) {
        emit_alias(n.lhs);
        return;
    }

    if (n.op == ExprOp::DROPOUT) {
        // In the packet emitters the lanes of a packet are consecutive and the packet starts on a multiple of four, so
        // the lanes of one Philox group share one call once inlined.
        const std::string index =
            emitDropOutIndex(ss, node_idx, idx_expr, suffix, indent, values == ScalarNodeValues::Own ? nullptr : group);
        const std::string compute_expr = emitDropOutComputeExpr(n,
                                                                resolved(n.lhs, compute_dtype),
                                                                resolved(n.rhs, DataType::INT64),
                                                                resolved(n.aux, DataType::INT64),
                                                                index,
                                                                compute_dtype);
        ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(compute_expr, compute_dtype, emitted_dtype)
           << ";\n";
        return;
    }

    if (n.op == ExprOp::WHERE) {
        auto child_value_as = [&](uint32_t child_idx, DataType target_dtype) -> std::string {
            if (child_idx >= expr.nodes.size()) {
                throw runtime_error(own ? "Child node index out of range in where fused stage emitter."
                                        : "Child node index out of range in suffixed where fused stage emitter.");
            }
            return resolved(child_idx, target_dtype);
        };
        const std::string compute_expr = emitWhereComputeExpr(
            child_value_as(n.lhs, DataType::BOOLEAN), child_value_as(n.rhs, compute_dtype), child_value_as(n.aux, compute_dtype));
        ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(compute_expr, compute_dtype, emitted_dtype)
           << ";\n";
        return;
    }

    if (Expression::isBinaryOp(n.op)) {
        switch (n.op) {
            case ExprOp::ADD:
                if (isEmitterConstantZero(expr, n.lhs)) {
                    emit_alias(n.rhs);
                    return;
                }
                if (isEmitterConstantZero(expr, n.rhs)) {
                    emit_alias(n.lhs);
                    return;
                }
                break;
            case ExprOp::SUB:
                if (isEmitterConstantZero(expr, n.rhs)) {
                    emit_alias(n.lhs);
                    return;
                }
                break;
            case ExprOp::MUL:
                if (isEmitterConstantOne(expr, n.lhs)) {
                    emit_alias(n.rhs);
                    return;
                }
                if (isEmitterConstantOne(expr, n.rhs)) {
                    emit_alias(n.lhs);
                    return;
                }
                break;
            case ExprOp::DIV:
                if (isEmitterConstantOne(expr, n.rhs)) {
                    emit_alias(n.lhs);
                    return;
                }
                break;
            default:
                break;
        }
    }

    std::string compute_expr;
    if (Expression::isBinaryOp(n.op)) {
        compute_expr = emitBinaryComputeExpr(n.op, child_value(n.lhs), child_value(n.rhs), compute_dtype);
    } else if (Expression::isUnaryOp(n.op)) {
        compute_expr = emitUnaryComputeExpr(n.op, child_value(n.lhs), compute_dtype);
    } else {
        throw runtime_error(own ? std::string("Unsupported op in fused stage emitter.")
                                : "Unsupported op in suffixed fused stage emitter. " + to_string((int)n.op));
    }

    ss << indent << "const " << output_type << " " << name << " = " << castScalarExpr(compute_expr, compute_dtype, emitted_dtype) << ";\n";
}

void emitScalarNode(std::ostringstream& ss,
                    const PhysicalExpression& expr,
                    uint32_t node_idx,
                    bool broadcast_support,
                    const std::string& indent,
                    const SpecializedBroadcastGroup* group) {
    emitScalarNodeDefinition(ss,
                             expr,
                             node_idx,
                             broadcast_support ? ScalarNodeValues::OwnBroadcast : ScalarNodeValues::Own,
                             "idx",
                             "",
                             indent,
                             "",
                             0,
                             {},
                             group);
}

void emitScalarNodeSuffixed(std::ostringstream& ss,
                            const PhysicalExpression& expr,
                            uint32_t node_idx,
                            const std::string& idx_expr,
                            const std::string& suffix,
                            const std::string& indent,
                            const std::string& flat_chunk_lane_expr,
                            uint32_t flat_elements_per_thread,
                            const std::function<std::string(uint32_t)>& input_slot_value,
                            const SpecializedBroadcastGroup* group) {
    emitScalarNodeDefinition(ss,
                             expr,
                             node_idx,
                             ScalarNodeValues::Suffixed,
                             idx_expr,
                             suffix,
                             indent,
                             flat_chunk_lane_expr,
                             flat_elements_per_thread,
                             input_slot_value,
                             group);
}

}  // namespace ThorImplementation

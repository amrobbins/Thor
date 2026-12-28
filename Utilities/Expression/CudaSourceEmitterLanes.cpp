// The CUDA source emitter's lane forms: vector2 (half2 and __nv_bfloat162), float2, FP8 lane pairing, and the tiled
// logical-transpose consumer's vector side. The emitter's files are listed in CudaSourceEmitterInternal.h.
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/CudaSourceEmitterInternal.h"
#include <optional>
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/DropOutMask.h"
#include "Utilities/Expression/StochasticRound.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <cctype>
#include <functional>
#include <iomanip>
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
std::string vector_compute_conversion(const std::string& storage_dtype_vector,
                                      const std::string& variable,
                                      DataType compute_dtype) {
    if (compute_dtype != DataType::FP16 && compute_dtype != DataType::BF16) {
        throw runtime_error("Unsupported vector compute dtype in vector_compute_conversion: " +
                            TensorDescriptor::getElementTypeName(compute_dtype));
    }

    if (storage_dtype_vector == "half2") {
        if (compute_dtype == DataType::FP16) {
            return variable;
        }
        return "thor::rounding::toBf16x2(__half22float2(" + variable + "))";
    } else if (storage_dtype_vector == "__nv_bfloat162") {
        if (compute_dtype == DataType::BF16) {
            return variable;
        }
        return "thor::rounding::toFp16x2(__bfloat1622float2(" + variable + "))";
    } else if (storage_dtype_vector == "__nv_fp8x2_e4m3" || storage_dtype_vector == "__nv_fp8x2_e5m2") {
        if (compute_dtype == DataType::FP16) {
            return "static_cast<__half2>(" + variable + ")";
        }
        // CUDA FP8 x2 types expose an exact float2 conversion.  Widen through
        // float2 and then round once into BF16 instead of routing through half2,
        // which would reintroduce FP16's narrow exponent range before arithmetic.
        return "thor::rounding::toBf16x2(static_cast<float2>(" + variable + "))";
    }
    throw runtime_error("Unsupported vector storage dtype in vector_compute_conversion: " + storage_dtype_vector);
}

std::string vector_storage_conversion(const std::string& storage_dtype_vector,
                                      const std::string& variable,
                                      DataType compute_dtype) {
    if (compute_dtype != DataType::FP16 && compute_dtype != DataType::BF16) {
        throw runtime_error("Unsupported vector compute dtype in vector_storage_conversion: " +
                            TensorDescriptor::getElementTypeName(compute_dtype));
    }

    if (storage_dtype_vector == "half2") {
        if (compute_dtype == DataType::FP16) {
            return variable;
        }
        return "thor::rounding::toFp16x2(__bfloat1622float2(" + variable + "))";
    } else if (storage_dtype_vector == "__nv_bfloat162") {
        if (compute_dtype == DataType::BF16) {
            return variable;
        }
        return "thor::rounding::toBf16x2(__half22float2(" + variable + "))";
    } else if (storage_dtype_vector == "__nv_fp8x2_e4m3") {
        if (compute_dtype == DataType::BF16) {
            return "thor::rounding::toE4m3x2(__bfloat1622float2(" + variable + "))";
        }
        return "thor::rounding::toE4m3x2(" + variable + ")";
    } else if (storage_dtype_vector == "__nv_fp8x2_e5m2") {
        if (compute_dtype == DataType::BF16) {
            return "thor::rounding::toE5m2x2(__bfloat1622float2(" + variable + "))";
        }
        return "thor::rounding::toE5m2x2(" + variable + ")";
    }
    throw runtime_error("Unsupported vector storage dtype in vector_storage_conversion: " + storage_dtype_vector);
}

std::string emitVector2ScalarLiteral(double x, DataType dtype) {
    const std::string lit = emitScalarFpLiteral(x);

    if (dtype == DataType::FP16 || dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2) {
        return "thor::rounding::toFp16x2(" + lit + ", " + lit + ")";
    } else if (dtype == DataType::BF16) {
        return "thor::rounding::toBf16x2(" + lit + ", " + lit + ")";
    }
    throw runtime_error("Unsupported dtype in emitVector2ScalarLiteral.");
}

static std::string float2_compute_conversion(const std::string& storage_dtype_vector, const std::string& variable) {
    if (storage_dtype_vector == "float2") {
        return variable;
    } else if (storage_dtype_vector == "half2") {
        return "__half22float2(" + variable + ")";
    } else if (storage_dtype_vector == "__nv_bfloat162") {
        return "__bfloat1622float2(" + variable + ")";
    } else if (storage_dtype_vector == "__nv_fp8x2_e4m3" || storage_dtype_vector == "__nv_fp8x2_e5m2") {
        return "static_cast<float2>(" + variable + ")";
    }
    throw runtime_error("Unsupported vector storage dtype in float2_compute_conversion: " + storage_dtype_vector);
}

std::string float2_storage_conversion(const std::string& storage_dtype_vector, const std::string& variable) {
    if (storage_dtype_vector == "float2") {
        return variable;
    } else if (storage_dtype_vector == "half2") {
        return "thor::rounding::toFp16x2(" + variable + ")";
    } else if (storage_dtype_vector == "__nv_bfloat162") {
        return "thor::rounding::toBf16x2(" + variable + ")";
    } else if (storage_dtype_vector == "__nv_fp8x2_e4m3") {
        return "thor::rounding::toE4m3x2(" + variable + ")";
    } else if (storage_dtype_vector == "__nv_fp8x2_e5m2") {
        return "thor::rounding::toE5m2x2(" + variable + ")";
    }
    throw runtime_error("Unsupported vector storage dtype in float2_storage_conversion: " + storage_dtype_vector);
}

std::string emitFloat2ScalarLiteral(double x) {
    const std::string lit = emitScalarFpLiteral(x);
    return "make_float2(" + lit + ", " + lit + ")";
}

static std::string emitFloat2RuntimeScalarValue(const PhysicalExpression& expr, const ExprNode& node) {
    const DataType input_dtype = requireNodeInputTensorDType(node);
    const DataType output_dtype = requireNodeOutputDType(node);

    std::string scalar_source;
    if (expr.inputs.at(node.input_slot).kind == NamedInput::Kind::TensorRuntimeScalar) {
        const std::string input_storage_type = scalarStorageType(input_dtype);
        scalar_source = "reinterpret_cast<const " + input_storage_type + "*>(in" + std::to_string(node.input_slot) + ")[0]";
    } else {
        scalar_source = "in" + std::to_string(node.input_slot);
    }

    std::string scalar_expr = castScalarExpr(scalar_source, input_dtype, output_dtype);
    scalar_expr = castScalarExpr(scalar_expr, output_dtype, DataType::FP32);
    return "make_float2(" + scalar_expr + ", " + scalar_expr + ")";
}

static std::string emitFloat2Binary(const std::string& op, const std::string& a, const std::string& b) {
    return "make_float2(" + a + ".x " + op + " " + b + ".x, " + a + ".y " + op + " " + b + ".y)";
}

static std::string emitFloat2UnaryCall(const std::string& fn, const std::string& x) {
    return "make_float2(" + fn + "(" + x + ".x), " + fn + "(" + x + ".y))";
}

static std::string emitFloat2MinMaxGradMask(ExprOp op, const std::string& a, const std::string& b) {
    std::string x_expr;
    std::string y_expr;
    switch (op) {
        case ExprOp::MIN_GRAD_LEFT:
            x_expr = "((" + a + ".x < " + b + ".x) ? 1.0f : ((" + a + ".x > " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y < " + b + ".y) ? 1.0f : ((" + a + ".y > " + b + ".y) ? 0.0f : 0.5f))";
            break;
        case ExprOp::MIN_GRAD_RIGHT:
            x_expr = "((" + a + ".x > " + b + ".x) ? 1.0f : ((" + a + ".x < " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y > " + b + ".y) ? 1.0f : ((" + a + ".y < " + b + ".y) ? 0.0f : 0.5f))";
            break;
        case ExprOp::MAX_GRAD_LEFT:
            x_expr = "((" + a + ".x > " + b + ".x) ? 1.0f : ((" + a + ".x < " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y > " + b + ".y) ? 1.0f : ((" + a + ".y < " + b + ".y) ? 0.0f : 0.5f))";
            break;
        case ExprOp::MAX_GRAD_RIGHT:
            x_expr = "((" + a + ".x < " + b + ".x) ? 1.0f : ((" + a + ".x > " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y < " + b + ".y) ? 1.0f : ((" + a + ".y > " + b + ".y) ? 0.0f : 0.5f))";
            break;
        default:
            throw runtime_error("Unsupported min/max grad mask op in float2 vector emitter.");
    }
    return "make_float2(" + x_expr + ", " + y_expr + ")";
}

static std::string emitFloatScalarRuntimeScalarValue(const PhysicalExpression& expr, const ExprNode& node) {
    const DataType input_dtype = requireNodeInputTensorDType(node);
    const DataType output_dtype = requireNodeOutputDType(node);

    std::string scalar_source;
    if (expr.inputs.at(node.input_slot).kind == NamedInput::Kind::TensorRuntimeScalar) {
        const std::string input_storage_type = scalarStorageType(input_dtype);
        scalar_source = "reinterpret_cast<const " + input_storage_type + "*>(in" + std::to_string(node.input_slot) + ")[0]";
    } else {
        scalar_source = "in" + std::to_string(node.input_slot);
    }

    std::string scalar_expr = castScalarExpr(scalar_source, input_dtype, output_dtype);
    return castScalarExpr(scalar_expr, output_dtype, DataType::FP32);
}

static DataType defaultVectorizedComputeScalarDTypeForStorage(DataType storage_dtype) {
    const DataType compute_dtype = defaultComputeDType(storage_dtype);
    if (compute_dtype == DataType::FP16 || compute_dtype == DataType::BF16) {
        return compute_dtype;
    }
    throw runtime_error("Unsupported storage dtype in defaultVectorizedComputeScalarDTypeForStorage.");
}

static std::string emitVector2DupScalar(const std::string& expr, DataType scalar_dtype) {
    switch (scalar_dtype) {
        case DataType::FP16:
            return "__halves2half2(" + expr + ", " + expr + ")";
        case DataType::BF16:
            return "__halves2bfloat162(" + expr + ", " + expr + ")";
        default:
            throw runtime_error("Unsupported scalar dtype in emitVector2DupScalar.");
    }
}

std::string emitVector2RuntimeScalarValue(const PhysicalExpression& expr, const ExprNode& node, DataType compute_scalar_dtype) {
    const DataType input_dtype = requireNodeInputTensorDType(node);
    const DataType output_dtype = requireNodeOutputDType(node);
    if (compute_scalar_dtype != DataType::FP16 && compute_scalar_dtype != DataType::BF16) {
        throw runtime_error("Unsupported vector runtime-scalar compute dtype.");
    }

    std::string scalar_source;
    if (expr.inputs.at(node.input_slot).kind == NamedInput::Kind::TensorRuntimeScalar) {
        const std::string input_storage_type = scalarStorageType(input_dtype);
        scalar_source = "reinterpret_cast<const " + input_storage_type + "*>(in" + std::to_string(node.input_slot) + ")[0]";
    } else {
        scalar_source = "in" + std::to_string(node.input_slot);
    }

    std::string scalar_expr = castScalarExpr(scalar_source, input_dtype, output_dtype);
    scalar_expr = castScalarExpr(scalar_expr, output_dtype, compute_scalar_dtype);
    return emitVector2DupScalar(scalar_expr, compute_scalar_dtype);
}

// The raw FP8 pair at base[offset0], base[offset0 + 1]: one 2-byte load when the address is pair
// aligned (element-aligned storage aliases may not be), else the two bytes. The caller converts
// the selected pair once instead of emitting a decode in each branch.
std::string fp8TransposePairRawExpr(DataType fp8_dtype,
                                    const std::string& pair_type,
                                    const std::string& base,
                                    const std::string& offset0) {
    const std::string from_lanes = fp8_dtype == DataType::FP8_E4M3 ? "thor_fp8x2_e4m3_from_lanes" : "thor_fp8x2_e5m2_from_lanes";
    return "(((reinterpret_cast<unsigned long long>(" + base + " + " + offset0 + ") % sizeof(" + pair_type +
           ")) == 0ULL) ? reinterpret_cast<const " + pair_type + "*>(" + base + " + " + offset0 + ")[0] : " + from_lanes + "(" + base +
           "[" + offset0 + "], " + base + "[" + offset0 + " + 1]))";
}

std::string emitVector2BroadcastNativeLoad(const std::string& storage_dtype_vector,
                                           const std::string& base_ptr,
                                           const std::string& scalar_offset0,
                                           DataType compute_dtype) {
    const std::string vec_expr = "reinterpret_cast<const " + storage_dtype_vector + "*>(" + base_ptr + " + " + scalar_offset0 + ")[0]";
    return vector_compute_conversion(storage_dtype_vector, vec_expr, compute_dtype);
}

static std::string emitVector2Add(const std::string& a, const std::string& b) { return "__hadd2(" + a + ", " + b + ")"; }
static std::string emitVector2Sub(const std::string& a, const std::string& b) { return "__hsub2(" + a + ", " + b + ")"; }
static std::string emitVector2Mul(const std::string& a, const std::string& b) { return "__hmul2(" + a + ", " + b + ")"; }
static std::string emitVector2Div(const std::string& a, const std::string& b) { return "__h2div(" + a + ", " + b + ")"; }
static std::string emitVector2Neg(const std::string& x, DataType dtype) { return "__hneg2(" + x + ")"; }
static std::string emitVector2Abs(const std::string& x, DataType dtype) { return "__habs2(" + x + ")"; }
static std::string emitVector2SpecialUnary(const std::string& fn, const std::string& x, DataType dtype) {
    if (dtype == DataType::BF16) {
        return "thor::rounding::toBf16x2(" + fn + "(float(" + x + ".x)), " + fn + "(float(" + x + ".y)))";
    }
    return "thor::rounding::toFp16x2(" + fn + "(float(half(" + x + ".x))), " + fn + "(float(half(" + x + ".y))))";
}

// Each lane in FP32 and rounded once, as the scalar emitters compute these ops at FP16 / BF16 compute: the same
// expression gives the same bits whichever lane form a stage takes. CUDA's half2 functions (h2exp, h2log, h2sqrt, ...)
// are FP32 approximations per lane too (ex2.approx, lg2.approx, sqrt.approx), so this costs a few FP32 instructions
// per element (expf's range reduction, a rounded sqrt), not a slower kind of math.
static std::string emitVector2Exp(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("expf", x, dtype); }
static std::string emitVector2Exp2(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("exp2f", x, dtype); }
static std::string emitVector2Exp10(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("exp10f", x, dtype); }
static std::string emitVector2Ln(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("logf", x, dtype); }
static std::string emitVector2Log2(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("log2f", x, dtype); }
static std::string emitVector2Log10(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("log10f", x, dtype); }
static std::string emitVector2Sqrt(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("sqrtf", x, dtype); }


static std::string emitVector2Ceil(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("ceilf", x, dtype); }
static std::string emitVector2Floor(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("floorf", x, dtype); }
static std::string emitVector2Round(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("roundf", x, dtype); }
static std::string emitVector2Trunc(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("truncf", x, dtype); }
static std::string emitVector2Sin(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("sinf", x, dtype); }
static std::string emitVector2Cos(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("cosf", x, dtype); }
static std::string emitVector2Tan(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("tanf", x, dtype); }
static std::string emitVector2Asin(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("asinf", x, dtype); }
static std::string emitVector2Acos(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("acosf", x, dtype); }
static std::string emitVector2Atan(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("atanf", x, dtype); }
static std::string emitVector2Sinh(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("sinhf", x, dtype); }
static std::string emitVector2Cosh(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("coshf", x, dtype); }
static std::string emitVector2Asinh(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("asinhf", x, dtype); }
static std::string emitVector2Acosh(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("acoshf", x, dtype); }
static std::string emitVector2Atanh(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("atanhf", x, dtype); }
static std::string emitVector2Erf(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("erff", x, dtype); }
static std::string emitVector2Erfc(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("erfcf", x, dtype); }
static std::string emitVector2Erfcx(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("erfcxf", x, dtype); }
static std::string emitVector2Erfinv(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("erfinvf", x, dtype); }
static std::string emitVector2Erfcinv(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("erfcinvf", x, dtype); }
static std::string emitVector2Tgamma(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("tgammaf", x, dtype); }
static std::string emitVector2Lgamma(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("lgammaf", x, dtype); }
static std::string emitVector2Digamma(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("thor::math::digamma", x, dtype); }
static std::string emitVector2Expm1(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("expm1f", x, dtype); }
static std::string emitVector2Log1p(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("log1pf", x, dtype); }
static std::string emitVector2Tanh(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("tanhf", x, dtype); }
static std::string emitVector2Normcdf(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("thor::math::normcdf", x, dtype); }
static std::string emitVector2Sigmoid(const std::string& x, DataType dtype) { return emitVector2SpecialUnary("thor::math::sigmoid", x, dtype); }
static std::string emitVector2Pow(const std::string& a, const std::string& b, DataType dtype) {
    if (dtype == DataType::BF16)
        return "thor::rounding::toBf16x2( powf(" + a + ".x, " + b + ".x), powf(" + a + ".y, " + b + ".y) )";
    else
        return "thor::rounding::toFp16x2( powf(" + a + ".x, " + b + ".x), powf(" + a + ".y, " + b + ".y) )";
}
static std::string emitVector2Min(const std::string& a, const std::string& b) { return "__hmin2(" + a + ", " + b + ")"; }
static std::string emitVector2Max(const std::string& a, const std::string& b) { return "__hmax2(" + a + ", " + b + ")"; }

static std::string emitVector2MinMaxGradMask(ExprOp op, const std::string& a, const std::string& b, DataType dtype) {
    std::string x_expr;
    std::string y_expr;
    switch (op) {
        case ExprOp::MIN_GRAD_LEFT:
            x_expr = "((" + a + ".x < " + b + ".x) ? 1.0f : ((" + a + ".x > " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y < " + b + ".y) ? 1.0f : ((" + a + ".y > " + b + ".y) ? 0.0f : 0.5f))";
            break;
        case ExprOp::MIN_GRAD_RIGHT:
            x_expr = "((" + a + ".x > " + b + ".x) ? 1.0f : ((" + a + ".x < " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y > " + b + ".y) ? 1.0f : ((" + a + ".y < " + b + ".y) ? 0.0f : 0.5f))";
            break;
        case ExprOp::MAX_GRAD_LEFT:
            x_expr = "((" + a + ".x > " + b + ".x) ? 1.0f : ((" + a + ".x < " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y > " + b + ".y) ? 1.0f : ((" + a + ".y < " + b + ".y) ? 0.0f : 0.5f))";
            break;
        case ExprOp::MAX_GRAD_RIGHT:
            x_expr = "((" + a + ".x < " + b + ".x) ? 1.0f : ((" + a + ".x > " + b + ".x) ? 0.0f : 0.5f))";
            y_expr = "((" + a + ".y < " + b + ".y) ? 1.0f : ((" + a + ".y > " + b + ".y) ? 0.0f : 0.5f))";
            break;
        default:
            throw runtime_error("Unsupported min/max grad mask op in vector emitter.");
    }

    if (dtype == DataType::BF16) {
        return "thor::rounding::toBf16x2(" + x_expr + ", " + y_expr + ")";
    }
    return "thor::rounding::toFp16x2(" + x_expr + ", " + y_expr + ")";
}

std::string emitVector2BroadcastPackLoad(const std::string& storage_dtype,
                                         const std::string& variable0,
                                         const std::string& variable1,
                                         DataType compute_dtype) {
    if (storage_dtype == "half") {
        if (compute_dtype == DataType::FP16) {
            return "__halves2half2(" + variable0 + ", " + variable1 + ")";
        }
        return "thor::rounding::toBf16x2(float(" + variable0 + "), float(" + variable1 + "))";
    } else if (storage_dtype == "__nv_bfloat16") {
        if (compute_dtype == DataType::BF16) {
            return "__halves2bfloat162(" + variable0 + ", " + variable1 + ")";
        }
        return "thor::rounding::toFp16x2(float(" + variable0 + "), float(" + variable1 + "))";
    } else if (storage_dtype == "__nv_fp8_e4m3" || storage_dtype == "__nv_fp8_e5m2") {
        if (compute_dtype == DataType::BF16) {
            return "thor::rounding::toBf16x2(float(" + variable0 + "), float(" + variable1 + "))";
        }
        return "__halves2half2(static_cast<half>(" + variable0 + "), static_cast<half>(" + variable1 + "))";
    }

    throw runtime_error("Unsupported scalar storage dtype in emitVector2BroadcastPackLoad: " + storage_dtype);
}

// The vector2 lane form's value of an elementwise op, from its operands' values (the unary ops do not read rhs), or
// nullopt for any other op. The vector2 node emitters share it: each keeps its own inputs, scalars and aliases.
std::optional<std::string> emitVector2ElementwiseExpr(ExprOp op,
                                                      const std::string& lhs,
                                                      const std::string& rhs,
                                                      DataType compute_dtype) {
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::ADD:
            return emitVector2Add(lhs, rhs);
        case ExprOp::SUB:
            return emitVector2Sub(lhs, rhs);
        case ExprOp::MUL:
            return emitVector2Mul(lhs, rhs);
        case ExprOp::DIV:
            return emitVector2Div(lhs, rhs);
        case ExprOp::NEG:
            return emitVector2Neg(lhs, compute_dtype);
        case ExprOp::ABS:
            return emitVector2Abs(lhs, compute_dtype);
        case ExprOp::CEIL:
            return emitVector2Ceil(lhs, compute_dtype);
        case ExprOp::FLOOR:
            return emitVector2Floor(lhs, compute_dtype);
        case ExprOp::ROUND:
            return emitVector2Round(lhs, compute_dtype);
        case ExprOp::TRUNC:
            return emitVector2Trunc(lhs, compute_dtype);
        case ExprOp::SIN:
            return emitVector2Sin(lhs, compute_dtype);
        case ExprOp::COS:
            return emitVector2Cos(lhs, compute_dtype);
        case ExprOp::TAN:
            return emitVector2Tan(lhs, compute_dtype);
        case ExprOp::ASIN:
            return emitVector2Asin(lhs, compute_dtype);
        case ExprOp::ACOS:
            return emitVector2Acos(lhs, compute_dtype);
        case ExprOp::ATAN:
            return emitVector2Atan(lhs, compute_dtype);
        case ExprOp::SINH:
            return emitVector2Sinh(lhs, compute_dtype);
        case ExprOp::COSH:
            return emitVector2Cosh(lhs, compute_dtype);
        case ExprOp::ASINH:
            return emitVector2Asinh(lhs, compute_dtype);
        case ExprOp::ACOSH:
            return emitVector2Acosh(lhs, compute_dtype);
        case ExprOp::ATANH:
            return emitVector2Atanh(lhs, compute_dtype);
        case ExprOp::ERF:
            return emitVector2Erf(lhs, compute_dtype);
        case ExprOp::ERFC:
            return emitVector2Erfc(lhs, compute_dtype);
        case ExprOp::ERFCX:
            return emitVector2Erfcx(lhs, compute_dtype);
        case ExprOp::ERFINV:
            return emitVector2Erfinv(lhs, compute_dtype);
        case ExprOp::ERFCINV:
            return emitVector2Erfcinv(lhs, compute_dtype);
        case ExprOp::TGAMMA:
            return emitVector2Tgamma(lhs, compute_dtype);
        case ExprOp::LGAMMA:
            return emitVector2Lgamma(lhs, compute_dtype);
        case ExprOp::DIGAMMA:
            return emitVector2Digamma(lhs, compute_dtype);
        case ExprOp::EXP:
            return emitVector2Exp(lhs, compute_dtype);
        case ExprOp::EXPM1:
            return emitVector2Expm1(lhs, compute_dtype);
        case ExprOp::EXP2:
            return emitVector2Exp2(lhs, compute_dtype);
        case ExprOp::EXP10:
            return emitVector2Exp10(lhs, compute_dtype);
        case ExprOp::LN:
            return emitVector2Ln(lhs, compute_dtype);
        case ExprOp::LOG1P:
            return emitVector2Log1p(lhs, compute_dtype);
        case ExprOp::LOG2:
            return emitVector2Log2(lhs, compute_dtype);
        case ExprOp::LOG10:
            return emitVector2Log10(lhs, compute_dtype);
        case ExprOp::SQRT:
            return emitVector2Sqrt(lhs, compute_dtype);
        case ExprOp::TANH:
            return emitVector2Tanh(lhs, compute_dtype);
        case ExprOp::NORMCDF:
            return emitVector2Normcdf(lhs, compute_dtype);
        case ExprOp::SIGMOID:
            return emitVector2Sigmoid(lhs, compute_dtype);
        case ExprOp::POW:
            return emitVector2Pow(lhs, rhs, compute_dtype);
        case ExprOp::MIN:
            return emitVector2Min(lhs, rhs);
        case ExprOp::MAX:
            return emitVector2Max(lhs, rhs);
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
            return emitVector2MinMaxGradMask(op, lhs, rhs, compute_dtype);
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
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
            return std::nullopt;
    }
    throwExprOpOutsideEnum(op, "emitVector2ElementwiseExpr");
}

void emitVector2NodeDefinitionsForSuffix(std::ostringstream& ss,
                                         const PhysicalExpression& expr,
                                         DataType compute_dtype,
                                         const std::string& storage_dtype_vector,
                                         const std::string& suffix,
                                         const std::string& indent,
                                         const std::function<std::string(uint32_t)>& input_slot_value,
                                         const std::function<std::string(uint32_t)>& scalar_const_value,
                                         bool input_slot_value_is_compute,
                                         const std::function<bool(uint32_t)>& should_emit_node,
                                         const std::function<void(uint32_t)>& emit_input_node) {
    std::string compute_dtype_vector;
    if (compute_dtype == DataType::BF16) {
        compute_dtype_vector = "__nv_bfloat162";
    } else if (compute_dtype == DataType::FP16) {
        compute_dtype_vector = "half2";
    } else {
        throw runtime_error("emitVector2NodeDefinitionsForSuffix called with non-vectorizable dtype.");
    }

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        if (should_emit_node && !should_emit_node(node_idx)) {
            continue;
        }
        const auto& n = expr.nodes[node_idx];
        // Constant-folded and alias nodes (x * 1, x + 0, ...) resolve as in the scalar emitters
        // (emitResolvedScalarValueExpr): the folded literal, or the source's value.
        double folded_constant = 0.0;
        uint32_t alias_source_idx = UINT32_MAX;
        if (n.op != ExprOp::SCALAR_FP && n.op != ExprOp::FILL && tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
            ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = "
               << emitVector2ScalarLiteral(folded_constant, compute_dtype) << ";\n";
            continue;
        }
        if (tryGetEmitterAliasSource(expr, node_idx, alias_source_idx)) {
            ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = " << refWithSuffix(alias_source_idx, suffix)
               << ";\n";
            continue;
        }
        switch (n.op) {
            case ExprOp::INPUT: {
                if (emit_input_node) {
                    emit_input_node(node_idx);
                    break;
                }
                const std::string variable = input_slot_value(n.input_slot);
                ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = ";
                if (input_slot_value_is_compute) {
                    ss << variable;
                } else {
                    ss << vector_compute_conversion(storage_dtype_vector, variable, compute_dtype);
                }
                ss << ";\n";
                break;
            }
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
                ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = "
                   << emitVector2RuntimeScalarValue(expr, n, compute_dtype) << ";\n";
                break;
            case ExprOp::SCALAR_FP:
                ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = "
                   << (scalar_const_value ? scalar_const_value(node_idx) : emitVector2ScalarLiteral(n.scalar_fp, compute_dtype)) << ";\n";
                break;
            case ExprOp::FILL:
                ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = "
                   << (scalar_const_value ? scalar_const_value(node_idx) : emitVector2ScalarLiteral(n.scalar_fp, compute_dtype)) << ";\n";
                break;
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
            case ExprOp::BROADCAST_TO:
            case ExprOp::CAST:
            case ExprOp::RESHAPE:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
                ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = " << refWithSuffix(n.lhs, suffix)
                   << ";\n";
                break;
            default: {
                const std::optional<std::string> value =
                    emitVector2ElementwiseExpr(n.op, refWithSuffix(n.lhs, suffix), refWithSuffix(n.rhs, suffix), compute_dtype);
                if (!value.has_value()) {
                    throw runtime_error("Unsupported op in vectorized fused emitter: " + to_string((int32_t)n.op));
                }
                ss << indent << compute_dtype_vector << " " << refWithSuffix(node_idx, suffix) << " = " << value.value() << ";\n";
                break;
            }
        }
    }
}

// The ops the vector2 lane form writes: exactly those emitVector2ElementwiseExpr gives a value for. The operand names
// are placeholders; only whether there is a value is read.
static bool isVector2ElementwiseOp(ExprOp op) { return emitVector2ElementwiseExpr(op, "lhs", "rhs", DataType::FP16).has_value(); }

static bool canVectorizeTiledLogicalTransposeConsumerNode(const PhysicalExpression& expr,
                                                          uint32_t node_idx,
                                                          const std::unordered_set<uint32_t>& frontier_indices,
                                                          DataType vector_compute_dtype,
                                                          std::unordered_map<uint32_t, bool>& memo) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Tiled logical-transpose vector eligibility node index out of range.");
    }

    const auto memo_it = memo.find(node_idx);
    if (memo_it != memo.end()) {
        return memo_it->second;
    }

    const ExprNode& n = expr.nodes[node_idx];
    bool result = false;

    double folded_constant = 0.0;
    if (frontier_indices.find(node_idx) != frontier_indices.end()) {
        result = true;
    } else if (!isInputOp(n.op) &&
               tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
        result = true;
    } else {
        switch (n.op) {
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
            case ExprOp::FILL:
                result = true;
                break;

            case ExprOp::RESHAPE:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
                result = n.lhs != UINT32_MAX &&
                         canVectorizeTiledLogicalTransposeConsumerNode(expr, n.lhs, frontier_indices, vector_compute_dtype, memo);
                break;

            case ExprOp::INPUT:
            case ExprOp::TRANSPOSE:
            case ExprOp::STRIDED_VIEW:
            case ExprOp::TAKE_ALONG_AXIS:
            case ExprOp::ROPE:
                result = false;
                break;

            default:
                if (!isVector2ElementwiseOp(n.op) || requireNodeComputeDType(n) != vector_compute_dtype) {
                    result = false;
                } else if (Expression::isBinaryOp(n.op)) {
                    result = n.lhs != UINT32_MAX && n.rhs != UINT32_MAX &&
                             canVectorizeTiledLogicalTransposeConsumerNode(expr, n.lhs, frontier_indices, vector_compute_dtype, memo) &&
                             canVectorizeTiledLogicalTransposeConsumerNode(expr, n.rhs, frontier_indices, vector_compute_dtype, memo);
                } else if (Expression::isUnaryOp(n.op)) {
                    result = n.lhs != UINT32_MAX &&
                             canVectorizeTiledLogicalTransposeConsumerNode(expr, n.lhs, frontier_indices, vector_compute_dtype, memo);
                } else {
                    result = false;
                }
                break;
        }
    }

    memo.emplace(node_idx, result);
    return result;
}

static std::optional<DataType> preferredTiledLogicalTransposeVectorComputeDType(const PhysicalExpression& expr,
                                                                                uint32_t node_idx,
                                                                                const std::unordered_set<uint32_t>& frontier_indices) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Tiled logical-transpose vector dtype node index out of range.");
    }

    const ExprNode& n = expr.nodes[node_idx];
    if (frontier_indices.find(node_idx) != frontier_indices.end()) {
        const DataType frontier_dtype = requireNodeOutputDType(n);
        return defaultVectorizedComputeScalarDTypeForStorage(frontier_dtype);
    }

    double folded_constant = 0.0;
    if (!isInputOp(n.op) &&
        tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
        return std::nullopt;
    }

    if (n.op == ExprOp::TAKE_ALONG_AXIS) {
        return std::nullopt;
    }

    if (Expression::isBinaryOp(n.op) || Expression::isUnaryOp(n.op)) {
        const DataType compute_dtype = requireNodeComputeDType(n);
        if (!isLogicalTransposeVectorComputeDType(compute_dtype)) {
            return std::nullopt;
        }
        return compute_dtype;
    }

    if (n.op == ExprOp::RESHAPE || n.op == ExprOp::UNSQUEEZE || n.op == ExprOp::SQUEEZE) {
        if (n.lhs == UINT32_MAX) {
            return std::nullopt;
        }
        return preferredTiledLogicalTransposeVectorComputeDType(expr, n.lhs, frontier_indices);
    }

    return std::nullopt;
}

std::optional<DataType> tiledLogicalTransposeConsumerVectorComputeDType(const PhysicalExpression& expr,
                                                                        uint32_t output_node_idx,
                                                                        const std::vector<uint32_t>& frontier_indices,
                                                                        uint32_t logical_transpose_pack_scalars) {
    if (logical_transpose_pack_scalars < 2U) {
        return std::nullopt;
    }

    const std::unordered_set<uint32_t> frontier_set(frontier_indices.begin(), frontier_indices.end());
    const std::optional<DataType> maybe_vector_compute_dtype =
        preferredTiledLogicalTransposeVectorComputeDType(expr, output_node_idx, frontier_set);
    if (!maybe_vector_compute_dtype.has_value() || !isLogicalTransposeVectorComputeDType(maybe_vector_compute_dtype.value())) {
        return std::nullopt;
    }

    std::unordered_map<uint32_t, bool> memo;
    if (!canVectorizeTiledLogicalTransposeConsumerNode(expr, output_node_idx, frontier_set, maybe_vector_compute_dtype.value(), memo)) {
        return std::nullopt;
    }

    return maybe_vector_compute_dtype.value();
}

uint32_t CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(const CompiledExecutionStage& stage,
                                                                               const std::vector<SpecializedBroadcastGroup>& groups) {
    const std::optional<std::vector<uint32_t>> maybe_frontiers = tryFindTiledLogicalTransposeConsumerFrontiers(stage, groups);
    if (!maybe_frontiers.has_value() || maybe_frontiers->empty()) {
        return 0U;
    }

    const uint32_t logical_transpose_pack_scalars = CudaSourceEmitter::tiledLogicalTransposeConsumerPackScalars(stage, groups);
    if (logical_transpose_pack_scalars < 2U || groups.empty()) {
        return 0U;
    }

    uint32_t count = 0U;
    const SpecializedBroadcastGroup& group = groups[0];
    for (uint32_t stage_output_idx : group.output_indices) {
        if (stage_output_idx >= stage.outputs.size()) {
            throw runtime_error("Tiled logical-transpose vector debug output index out of range.");
        }
        const CompiledStageOutput& output = stage.outputs[stage_output_idx];
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Tiled logical-transpose vector debug output node index out of range.");
        }
        if (tiledLogicalTransposeConsumerVectorComputeDType(
                stage.expr, output.local_node_idx, maybe_frontiers.value(), logical_transpose_pack_scalars)
                .has_value()) {
            ++count;
        }
    }
    return count;
}

static std::string emitTiledLogicalTransposeConsumerVectorValueUncached(
    std::ostringstream& ss,
    const PhysicalExpression& expr,
    uint32_t node_idx,
    const std::unordered_map<uint32_t, TiledLogicalTransposeFrontierVectorValue>& frontier_values,
    const std::string& indent,
    DataType vector_compute_dtype,
    PerIndexValueScope& scope) {
    if (node_idx >= expr.nodes.size()) {
        throw runtime_error("Tiled logical-transpose vector emitter node index out of range.");
    }

    const ExprNode& n = expr.nodes[node_idx];
    const auto frontier_it = frontier_values.find(node_idx);
    if (frontier_it != frontier_values.end()) {
        if (frontier_it->second.scalar_dtype == vector_compute_dtype) {
            return frontier_it->second.value_expr;
        }

        const std::string var = "tv_cast" + std::to_string(node_idx) + nextIndexMappedSuffix(node_idx, scope.counter);
        const std::string vector_type = logicalTransposeVectorComputeType(vector_compute_dtype);
        const std::string lane0 = castScalarExpr(
            emitLogicalTransposeVector2Lane(frontier_it->second.value_expr, 0U), frontier_it->second.scalar_dtype, vector_compute_dtype);
        const std::string lane1 = castScalarExpr(
            emitLogicalTransposeVector2Lane(frontier_it->second.value_expr, 1U), frontier_it->second.scalar_dtype, vector_compute_dtype);
        ss << indent << "const " << vector_type << " " << var << " = ";
        if (vector_compute_dtype == DataType::FP16) {
            ss << "__halves2half2(" << lane0 << ", " << lane1 << ");\n";
        } else if (vector_compute_dtype == DataType::BF16) {
            ss << "__halves2bfloat162(" << lane0 << ", " << lane1 << ");\n";
        } else {
            throw runtime_error("Unsupported logical transpose vector cast dtype.");
        }
        return var;
    }

    const std::string vector_type = logicalTransposeVectorComputeType(vector_compute_dtype);
    const std::string suffix = nextIndexMappedSuffix(node_idx, scope.counter);
    const std::string var = "tv" + std::to_string(node_idx) + suffix;

    double folded_constant = 0.0;
    if (!isInputOp(n.op) &&
        tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
        ss << indent << "const " << vector_type << " " << var << " = " << emitVector2ScalarLiteral(folded_constant, vector_compute_dtype)
           << ";\n";
        return var;
    }

    switch (n.op) {
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
            ss << indent << "const " << vector_type << " " << var << " = " << emitVector2RuntimeScalarValue(expr, n, vector_compute_dtype)
               << ";\n";
            return var;

        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:
            ss << indent << "const " << vector_type << " " << var << " = " << emitVector2ScalarLiteral(n.scalar_fp, vector_compute_dtype)
               << ";\n";
            return var;

        case ExprOp::RESHAPE:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
            return emitTiledLogicalTransposeConsumerVectorValue(ss, expr, n.lhs, frontier_values, indent, vector_compute_dtype, scope);

        case ExprOp::INPUT:
        case ExprOp::TRANSPOSE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::ROPE:
            throw runtime_error("Unsupported node in vectorized tiled logical-transpose consumer emitter: " +
                                to_string(static_cast<int>(n.op)));

        default:
            break;
    }

    if (!isVector2ElementwiseOp(n.op)) {
        throw runtime_error("Unsupported op in vectorized tiled logical-transpose consumer emitter: " +
                            to_string(static_cast<int>(n.op)));
    }
    auto emit_child = [&](uint32_t child_idx) -> std::string {
        return emitTiledLogicalTransposeConsumerVectorValue(ss, expr, child_idx, frontier_values, indent, vector_compute_dtype, scope);
    };
    // The right operand first, as in emitIndexAwareScalarElementwiseExpr. Unary ops read lhs only.
    std::string rhs;
    if (Expression::isBinaryOp(n.op)) {
        rhs = emit_child(n.rhs);
    }
    const std::string lhs = emit_child(n.lhs);
    const std::string compute_expr = emitVector2ElementwiseExpr(n.op, lhs, rhs, vector_compute_dtype).value();

    ss << indent << "const " << vector_type << " " << var << " = " << compute_expr << ";\n";
    return var;
}

std::string emitTiledLogicalTransposeConsumerVectorValue(
    std::ostringstream& ss,
    const PhysicalExpression& expr,
    uint32_t node_idx,
    const std::unordered_map<uint32_t, TiledLogicalTransposeFrontierVectorValue>& frontier_values,
    const std::string& indent,
    DataType vector_compute_dtype,
    PerIndexValueScope& scope) {
    // Every node of one vector consumer is read at the lane pair's own index.
    if (const std::string* written = scope.find(node_idx, "", {}, indent)) {
        return *written;
    }
    std::string value =
        emitTiledLogicalTransposeConsumerVectorValueUncached(ss, expr, node_idx, frontier_values, indent, vector_compute_dtype, scope);
    scope.remember(node_idx, "", {}, indent, value);
    return value;
}

// The float2 lane form's value of an elementwise op, from its operands' values (the unary ops do not read rhs), or
// nullopt for any other op. emitFloat2NodeDefinitionsForSuffix writes it; isFloat2PathOp reads which ops it has.
std::optional<std::string> emitFloat2ElementwiseExpr(ExprOp op, const std::string& lhs, const std::string& rhs) {
    // Exhaustive over ExprOp (no default): a new op fails the build here until it is handled.
    switch (op) {
        case ExprOp::ADD:
            return emitFloat2Binary("+", lhs, rhs);
        case ExprOp::SUB:
            return emitFloat2Binary("-", lhs, rhs);
        case ExprOp::MUL:
            return emitFloat2Binary("*", lhs, rhs);
        case ExprOp::DIV:
            return emitFloat2Binary("/", lhs, rhs);
        case ExprOp::NEG:
            return "make_float2(-" + lhs + ".x, -" + lhs + ".y)";
        case ExprOp::ABS:
            return emitFloat2UnaryCall("fabsf", lhs);
        case ExprOp::CEIL:
            return emitFloat2UnaryCall("ceilf", lhs);
        case ExprOp::FLOOR:
            return emitFloat2UnaryCall("floorf", lhs);
        case ExprOp::ROUND:
            return emitFloat2UnaryCall("roundf", lhs);
        case ExprOp::TRUNC:
            return emitFloat2UnaryCall("truncf", lhs);
        case ExprOp::SIN:
            return emitFloat2UnaryCall("sinf", lhs);
        case ExprOp::COS:
            return emitFloat2UnaryCall("cosf", lhs);
        case ExprOp::TAN:
            return emitFloat2UnaryCall("tanf", lhs);
        case ExprOp::ASIN:
            return emitFloat2UnaryCall("asinf", lhs);
        case ExprOp::ACOS:
            return emitFloat2UnaryCall("acosf", lhs);
        case ExprOp::ATAN:
            return emitFloat2UnaryCall("atanf", lhs);
        case ExprOp::SINH:
            return emitFloat2UnaryCall("sinhf", lhs);
        case ExprOp::COSH:
            return emitFloat2UnaryCall("coshf", lhs);
        case ExprOp::ASINH:
            return emitFloat2UnaryCall("asinhf", lhs);
        case ExprOp::ACOSH:
            return emitFloat2UnaryCall("acoshf", lhs);
        case ExprOp::ATANH:
            return emitFloat2UnaryCall("atanhf", lhs);
        case ExprOp::ERF:
            return emitFloat2UnaryCall("erff", lhs);
        case ExprOp::ERFC:
            return emitFloat2UnaryCall("erfcf", lhs);
        case ExprOp::ERFCX:
            return emitFloat2UnaryCall("erfcxf", lhs);
        case ExprOp::ERFINV:
            return emitFloat2UnaryCall("erfinvf", lhs);
        case ExprOp::ERFCINV:
            return emitFloat2UnaryCall("erfcinvf", lhs);
        case ExprOp::TGAMMA:
            return emitFloat2UnaryCall("tgammaf", lhs);
        case ExprOp::LGAMMA:
            return emitFloat2UnaryCall("lgammaf", lhs);
        case ExprOp::DIGAMMA:
            return emitFloat2UnaryCall("thor::math::digamma", lhs);
        case ExprOp::EXP:
            return emitFloat2UnaryCall("expf", lhs);
        case ExprOp::EXPM1:
            return emitFloat2UnaryCall("expm1f", lhs);
        case ExprOp::EXP2:
            return emitFloat2UnaryCall("exp2f", lhs);
        case ExprOp::EXP10:
            return "make_float2(exp10f(" + lhs + ".x), exp10f(" + lhs + ".y))";
        case ExprOp::LN:
            return emitFloat2UnaryCall("logf", lhs);
        case ExprOp::LOG1P:
            return emitFloat2UnaryCall("log1pf", lhs);
        case ExprOp::LOG2:
            return emitFloat2UnaryCall("log2f", lhs);
        case ExprOp::LOG10:
            return emitFloat2UnaryCall("log10f", lhs);
        case ExprOp::SQRT:
            return emitFloat2UnaryCall("sqrtf", lhs);
        case ExprOp::TANH:
            return emitFloat2UnaryCall("tanhf", lhs);
        case ExprOp::NORMCDF:
            return emitFloat2UnaryCall("thor::math::normcdf", lhs);
        case ExprOp::SIGMOID:
            return emitFloat2UnaryCall("thor::math::sigmoid", lhs);
        case ExprOp::POW:
            return "make_float2(powf(" + lhs + ".x, " + rhs + ".x), powf(" + lhs + ".y, " + rhs + ".y))";
        case ExprOp::MIN:
            return "make_float2(fminf(" + lhs + ".x, " + rhs + ".x), fminf(" + lhs + ".y, " + rhs + ".y))";
        case ExprOp::MAX:
            return "make_float2(fmaxf(" + lhs + ".x, " + rhs + ".x), fmaxf(" + lhs + ".y, " + rhs + ".y))";
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
            return emitFloat2MinMaxGradMask(op, lhs, rhs);
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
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
            return std::nullopt;
    }
    throwExprOpOutsideEnum(op, "emitFloat2ElementwiseExpr");
}

void emitFloat2NodeDefinitionsForSuffix(std::ostringstream& ss,
                                        const PhysicalExpression& expr,
                                        const std::string& input_storage_dtype_vector,
                                        const std::string& suffix,
                                        const std::string& indent,
                                        const std::function<std::string(uint32_t)>& input_slot_value,
                                        const std::function<std::string(uint32_t)>& scalar_const_value,
                                        bool input_slot_value_is_compute) {
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const auto& n = expr.nodes[node_idx];
        // Constant-folded and alias nodes (x * 1, x + 0, ...) resolve as in the scalar emitters
        // (emitResolvedScalarValueExpr): the folded literal, or the source's value.
        double folded_constant = 0.0;
        uint32_t alias_source_idx = UINT32_MAX;
        if (n.op != ExprOp::SCALAR_FP && n.op != ExprOp::FILL && tryGetEmitterConstantValue(expr, node_idx, folded_constant)) {
            ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = " << emitFloat2ScalarLiteral(folded_constant) << ";\n";
            continue;
        }
        if (tryGetEmitterAliasSource(expr, node_idx, alias_source_idx)) {
            ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = " << refWithSuffix(alias_source_idx, suffix) << ";\n";
            continue;
        }
        switch (n.op) {
            case ExprOp::INPUT: {
                const std::string variable = input_slot_value(n.input_slot);
                ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = "
                   << (input_slot_value_is_compute ? variable : float2_compute_conversion(input_storage_dtype_vector, variable))
                   << ";\n";
                break;
            }
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
                ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = " << emitFloat2RuntimeScalarValue(expr, n) << ";\n";
                break;
            case ExprOp::SCALAR_FP:
                ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = "
                   << (scalar_const_value ? scalar_const_value(node_idx) : emitFloat2ScalarLiteral(n.scalar_fp)) << ";\n";
                break;
            case ExprOp::FILL:
                ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = "
                   << (scalar_const_value ? scalar_const_value(node_idx) : emitFloat2ScalarLiteral(n.scalar_fp)) << ";\n";
                break;
            case ExprOp::RESHAPE:
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
                ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = " << refWithSuffix(n.lhs, suffix) << ";\n";
                break;
            default: {
                const std::optional<std::string> value =
                    emitFloat2ElementwiseExpr(n.op, refWithSuffix(n.lhs, suffix), refWithSuffix(n.rhs, suffix));
                if (!value.has_value()) {
                    throw runtime_error("Unsupported op in float2 fused transpose emitter: " + to_string((int32_t)n.op));
                }
                ss << indent << "float2 " << refWithSuffix(node_idx, suffix) << " = " << value.value() << ";\n";
                break;
            }
        }
    }
}

// packet_scalars: selectFlatForm's elements per thread, one 16-byte packet of the storage dtype.
std::string emitVector2Flat(const PhysicalExecutionStage& stage,
                            DataType storage_dtype,
                            DataType vector_compute_dtype,
                            uint32_t packet_scalars,
                            const std::string& kernel_name,
                            bool use_uint32_index_math) {
    std::ostringstream ss;

    std::string compute_dtype_vector;
    std::string storage_dtype_vector;
    if (packet_scalars == 0U || packet_scalars % 2U != 0U || packet_scalars * dataTypeStorageBytes(storage_dtype) != 16U) {
        throw runtime_error("emitVector2Flat takes one 16-byte packet of its storage dtype per thread.");
    }
    const uint32_t packs_per_thread = packet_scalars / 2U;

    if (!supportsVectorizedComputeDTypeForStorage(storage_dtype, vector_compute_dtype)) {
        throw runtime_error("emitVector2Flat called with unsupported storage/compute dtype combination.");
    }

    if (vector_compute_dtype == DataType::BF16) {
        compute_dtype_vector = "__nv_bfloat162";
    } else if (vector_compute_dtype == DataType::FP16) {
        compute_dtype_vector = "half2";
    } else {
        throw runtime_error("emitVector2Flat called with non-vectorizable compute dtype.");
    }

    if (storage_dtype == DataType::BF16) {
        storage_dtype_vector = "__nv_bfloat162";
        emitCudaFp16Header(ss);
        emitCudaBf16Header(ss);
    } else if (storage_dtype == DataType::FP16) {
        storage_dtype_vector = "half2";
        emitCudaFp16Header(ss);
    } else if (storage_dtype == DataType::FP8_E4M3) {
        storage_dtype_vector = "__nv_fp8x2_e4m3";
        emitCudaFp16Header(ss);
        if (vector_compute_dtype == DataType::BF16) {
            emitCudaBf16Header(ss);
        }
        emitCudaFp8Header(ss);
        emitFp8E4M3SatfiniteHelpers(ss);
    } else if (storage_dtype == DataType::FP8_E5M2) {
        storage_dtype_vector = "__nv_fp8x2_e5m2";
        emitCudaFp16Header(ss);
        if (vector_compute_dtype == DataType::BF16) {
            emitCudaBf16Header(ss);
        }
        emitCudaFp8Header(ss);
        emitFp8E5M2SatfiniteHelpers(ss);
    } else {
        throw runtime_error("emitVector2Flat called with non-vectorizable storage dtype.");
    }

    const std::string index_type = emittedIndexType(use_uint32_index_math);
    const std::vector<DataType> input_dtypes = collectInputSlotDTypes(stage.expr);
    const std::optional<RaggedValuewiseExtentEmissionSpec> ragged_extent =
        findRaggedValuewiseExtentSpec(stage.expr);
    const std::unordered_set<uint32_t> structural_partition_slots =
        raggedValuewiseExtentPartitionInputSlots(stage.expr);
    const std::string storage_scalar_type = scalarStorageType(storage_dtype);

    // CUDA vector builtins are available to NVRTC without <vector_types.h>;
    // CUDA 13.3 bundled headers do not include that legacy top-level header.
    //
    // The kernel ABI is scalar-typed. A runtime tensor can be a storage alias whose
    // base is element aligned but not 16-byte aligned, and a view's final packet can
    // extend past the view into live neighbouring storage; see emitPacketLoadStage.
    emitDeviceMathIncludeIfUsed(stage.expr, ss);
    emitKernelSignature(ss, stage.expr, input_dtypes, std::vector<std::string>(stage.outputs.size(), storage_scalar_type), kernel_name, KernelPointerAliasing::MayAlias, index_type + " numel");

    const PacketAccesses packets =
        buildFlatPacketAccesses(stage.expr, input_dtypes, collectOutputDTypes(stage), structural_partition_slots, packet_scalars);
    const std::vector<PacketTensorAccess>& packet_inputs = packets.inputs;
    const std::vector<PacketTensorAccess>& packet_outputs = packets.outputs;
    const std::vector<std::pair<std::string, uint64_t>>& aligned_pointers = packets.addresses;

    std::string indent = "  ";
    ss << "  const bool packets_aligned = " << emitPacketAlignmentPredicate(aligned_pointers) << ";\n";
    if (ragged_extent.has_value()) {
        const RaggedValuewiseExtentEmissionSpec& extent = ragged_extent.value();
        emitRaggedActiveValues(ss, extent);
        ss << "  const unsigned long long runtime_numel_u64 = active_values * " << extent.elements_per_value << "ULL;\n";
        ss << "  const " << index_type << " active_numel = static_cast<" << index_type
           << ">(runtime_numel_u64 < static_cast<unsigned long long>(numel) ? runtime_numel_u64 : static_cast<unsigned long long>(numel));\n";
        ss << "  const " << index_type << " packet_count = (active_numel + "
           << emitUnsignedLiteral(static_cast<uint64_t>(packet_scalars - 1U), use_uint32_index_math) << ") / "
           << emitUnsignedLiteral(static_cast<uint64_t>(packet_scalars), use_uint32_index_math) << ";\n";
        ss << "  const " << index_type << " grid_stride = static_cast<" << index_type
           << ">(blockDim.x) * static_cast<" << index_type << ">(gridDim.x);\n";
        ss << "  for (" << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math)
           << "; idx < packet_count; idx += grid_stride) {\n";
        indent = "    ";
    } else {
        ss << "  const " << index_type << " active_numel = numel;\n";
        ss << "  const " << index_type << " idx = " << emitFlatThreadIndexExpr(use_uint32_index_math) << ";\n";
    }
    ss << indent << "const " << index_type << " scalar_base = idx * "
       << emitUnsignedLiteral(static_cast<uint64_t>(packet_scalars), use_uint32_index_math) << ";\n";
    if (!ragged_extent.has_value()) {
        ss << indent << "if (scalar_base >= active_numel) return;\n";
    }
    ss << indent << "const bool vector_packet = packets_aligned && scalar_base + "
       << emitUnsignedLiteral(static_cast<uint64_t>(packet_scalars), use_uint32_index_math) << " <= active_numel;\n";
    const auto lane_valid = [&](uint32_t lane) {
        return "scalar_base + " + emitUnsignedLiteral(lane, use_uint32_index_math) + " < active_numel";
    };
    emitPacketLoadStage(ss, indent, packet_inputs, packet_scalars, "vector_packet", lane_valid);
    for (const PacketTensorAccess& in : packet_inputs) {
        ss << indent << "const " << storage_dtype_vector << "* " << in.chunk_var << "_data = reinterpret_cast<const " << storage_dtype_vector
           << "*>(&" << in.chunk_var << ");\n";
    }
    for (const PacketTensorAccess& out : packet_outputs) {
        ss << indent << "float4 " << out.chunk_var << ";\n";
        ss << indent << storage_dtype_vector << "* " << out.chunk_var << "_data = reinterpret_cast<" << storage_dtype_vector << "*>(&"
           << out.chunk_var << ");\n";
    }
    ss << "\n";

    for (uint32_t pack = 0; pack < packs_per_thread; ++pack) {
        const std::string suffix = "_p" + std::to_string(pack);

        // Structural partition inputs are consumed only by the runtime-extent prologue and do not produce a value lane.
        emitVector2NodeDefinitionsForSuffix(
            ss,
            stage.expr,
            vector_compute_dtype,
            storage_dtype_vector,
            suffix,
            "  ",
            [&](uint32_t slot) { return "in" + to_string(slot) + "_chunk_data[" + std::to_string(pack) + "]"; },
            {},
            /*input_slot_value_is_compute=*/false,
            [&](uint32_t node_idx) {
                const ExprNode& n = stage.expr.nodes[node_idx];
                return !(n.op == ExprOp::INPUT && structural_partition_slots.contains(n.input_slot));
            });

        ss << "\n";
        for (uint32_t out_idx = 0; out_idx < stage.outputs.size(); ++out_idx) {
            const CompiledStageOutput& output = stage.outputs[out_idx];
            ss << "  out" << out_idx << "_chunk_data[" << pack
               << "] = " << vector_storage_conversion(storage_dtype_vector, refWithSuffix(output.local_node_idx, suffix), vector_compute_dtype) << ";\n";
        }
        ss << "\n";
    }

    emitPacketStoreStage(ss, indent, packet_outputs, packet_scalars, "vector_packet", lane_valid);
    if (ragged_extent.has_value()) {
        ss << "  }\n";
    }

    ss << "}\n";
    return ss.str();
}

static uint32_t resolveEmitterAliasChain(const PhysicalExpression& expr, uint32_t node_idx) {
    uint32_t source_idx = UINT32_MAX;
    while (tryGetEmitterAliasSource(expr, node_idx, source_idx)) {
        node_idx = source_idx;
    }
    return node_idx;
}

// The tensor input slot a stage output passes through unchanged (alias ops only: x * 1, x + 0,
// reshape, ...) when that input is stored in the output's dtype. The scalar emitters copy the stored
// value for such an output, so paired lanes copy the stored pair as well: decoding and re-encoding is
// not the identity for FP8 (satfinite turns +-Inf into +-max finite and canonicalises NaN). "Stored"
// is the bound tensor's dtype, not the INPUT node's declared value dtype: an input declared FP16 and
// bound to a BF16 tensor must be converted, not copied bit for bit.
std::optional<uint32_t> passthroughInputSlotForOutput(const PhysicalExpression& expr, uint32_t output_node_idx) {
    const ExprNode& source = expr.nodes.at(resolveEmitterAliasChain(expr, output_node_idx));
    if (source.op != ExprOp::INPUT || requireNodeInputTensorDType(source) != requireNodeOutputDType(expr.nodes.at(output_node_idx))) {
        return std::nullopt;
    }
    return source.input_slot;
}

static std::string fp8x2StorageType(DataType dtype) {
    if (dtype == DataType::FP8_E4M3) return "__nv_fp8x2_e4m3";
    if (dtype == DataType::FP8_E5M2) return "__nv_fp8x2_e5m2";
    throw runtime_error("fp8x2StorageType requires an FP8 dtype.");
}

static std::string fp8x2SatfiniteEncoder(DataType dtype) {
    if (dtype == DataType::FP8_E4M3) return "thor::rounding::toE4m3x2";
    if (dtype == DataType::FP8_E5M2) return "thor::rounding::toE5m2x2";
    throw runtime_error("fp8x2SatfiniteEncoder requires an FP8 dtype.");
}

// candidate_slots: FP8 tensor inputs held in a packet chunk (one lane per scalar).
// output_indices: stage outputs written by this kernel (or group).
Fp8LanePairing planFp8LanePairing(const PhysicalExpression& expr,
                                  const std::vector<CompiledStageOutput>& outputs,
                                  const std::vector<uint32_t>& output_indices,
                                  const std::vector<uint32_t>& candidate_slots,
                                  uint32_t lanes) {
    Fp8LanePairing plan{.lane_expr = expr,
                        .decoded_slots = {},
                        .half_decoded_slots = {},
                        .paired_outputs = std::vector<bool>(outputs.size(), false),
                        .paired_value_nodes = std::vector<uint32_t>(outputs.size(), UINT32_MAX)};
    if (lanes < 2 || lanes % 2 != 0) {
        return plan;
    }
    // An output that is an FP8 input passed straight through, stored in the output's own dtype, keeps its byte copy.
    std::unordered_set<uint32_t> passthrough_slots;
    for (uint32_t out_idx : output_indices) {
        if (const std::optional<uint32_t> slot = passthroughInputSlotForOutput(expr, outputs.at(out_idx).local_node_idx)) {
            passthrough_slots.insert(slot.value());
        }
    }
    for (uint32_t slot : candidate_slots) {
        if (!passthrough_slots.contains(slot)) {
            plan.decoded_slots.insert(slot);
        }
    }
    // FP8 -> FP16 is exact and one conversion per pair on sm89+ (cvt.rn.f16x2.e4m3x2): an input whose
    // every consumer computes in FP16 decodes straight to half2 instead of through float2 and back.
    std::unordered_map<uint32_t, bool> all_consumers_fp16;
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        if (Expression::isLeafOp(node.op) || !shouldEmitScalarNodeDefinition(expr, node_idx)) {
            continue;
        }
        for (const uint32_t operand : {node.lhs, node.rhs, node.aux}) {
            if (operand >= expr.nodes.size()) {
                continue;
            }
            const ExprNode& source = expr.nodes[resolveEmitterAliasChain(expr, operand)];
            if (source.op != ExprOp::INPUT || !plan.decoded_slots.contains(source.input_slot)) {
                continue;
            }
            const bool fp16 = node.op != ExprOp::WHERE && node.compute_dtype == DataType::FP16;
            const auto [it, inserted] = all_consumers_fp16.emplace(source.input_slot, fp16);
            if (!inserted) {
                it->second = it->second && fp16;
            }
        }
    }
    for (const auto& [slot, fp16] : all_consumers_fp16) {
        if (fp16) {
            plan.half_decoded_slots.insert(slot);
        }
    }
    for (ExprNode& node : plan.lane_expr.nodes) {
        if (node.op == ExprOp::INPUT && plan.decoded_slots.contains(node.input_slot)) {
            if (plan.half_decoded_slots.contains(node.input_slot)) {
                // The lane reads an already-decoded __half: no FP8 -> FP16 cast on top.
                node.input_tensor_dtype = DataType::FP16;
                node.output_dtype = DataType::FP16;
            } else {
                node.output_dtype = DataType::FP32;
            }
        }
    }
    for (uint32_t out_idx : output_indices) {
        const uint32_t out_node = outputs.at(out_idx).local_node_idx;
        if (!isFp8DType(requireNodeOutputDType(expr.nodes.at(out_node)))) {
            continue;
        }
        const uint32_t source_idx = resolveEmitterAliasChain(plan.lane_expr, out_node);
        double constant_value = 0.0;
        const bool constant = tryGetEmitterConstantValue(plan.lane_expr, source_idx, constant_value);
        const ExprNode& source = plan.lane_expr.nodes.at(source_idx);
        if (constant || !isFp8DType(emittedScalarNodeValueDType(source))) {
            plan.paired_outputs[out_idx] = true;
            plan.paired_value_nodes[out_idx] = out_node;
        } else if (source.op == ExprOp::CAST && source.lhs < plan.lane_expr.nodes.size() &&
                   emittedScalarNodeValueDType(source) == requireNodeOutputDType(expr.nodes.at(out_node))) {
            // An explicit cast to this FP8 type (quantize): encode the cast's input as a pair.
            // satfinite(float(src)) is what the per-lane cast computes for every source type.
            plan.paired_outputs[out_idx] = true;
            plan.paired_value_nodes[out_idx] = source.lhs;
        }
    }
    return plan;
}

static std::string fp8DecodedPairVar(const Fp8LanePairing& plan, uint32_t slot, uint32_t pair) {
    return "in" + std::to_string(slot) + (plan.half_decoded_slots.contains(slot) ? "_h" : "_f") + std::to_string(pair);
}

std::string fp8DecodedLaneExpr(const Fp8LanePairing& plan, uint32_t slot, uint32_t lane) {
    return fp8DecodedPairVar(plan, slot, lane / 2) + ((lane % 2 == 0) ? ".x" : ".y");
}

void emitFp8PairedInputDecode(std::ostringstream& ss,
                              const std::string& indent,
                              const Fp8LanePairing& plan,
                              const std::vector<DataType>& input_dtypes,
                              const std::function<std::string(uint32_t)>& chunk_var_for_slot,
                              uint32_t lanes) {
    std::vector<uint32_t> slots(plan.decoded_slots.begin(), plan.decoded_slots.end());
    std::sort(slots.begin(), slots.end());
    for (uint32_t slot : slots) {
        const std::string pair_type = fp8x2StorageType(input_dtypes.at(slot));
        for (uint32_t pair = 0; pair < lanes / 2; ++pair) {
            const std::string decoded_type = plan.half_decoded_slots.contains(slot) ? "__half2" : "float2";
            ss << indent << "const " << decoded_type << " " << fp8DecodedPairVar(plan, slot, pair) << " = static_cast<" << decoded_type
               << ">(reinterpret_cast<const "
               << pair_type << "*>(&" << chunk_var_for_slot(slot) << ")[" << pair << "]);\n";
        }
    }
}

// Emitted after the odd lane of each pair; the even lane's values are still in scope.
void emitFp8PairedOutputStore(std::ostringstream& ss,
                              const std::string& indent,
                              const Fp8LanePairing& plan,
                              const CompiledStageOutput& output,
                              DataType output_dtype,
                              const std::string& chunk_var,
                              uint32_t odd_lane,
                              const std::string& even_suffix,
                              const std::string& odd_suffix,
                              uint32_t out_idx) {
    (void)output;
    const uint32_t value_node = plan.paired_value_nodes.at(out_idx);
    ss << indent << "reinterpret_cast<" << fp8x2StorageType(output_dtype) << "*>(&" << chunk_var << ")[" << odd_lane / 2
       << "] = " << fp8x2SatfiniteEncoder(output_dtype) << "(make_float2("
       << emitResolvedScalarValueExprSuffixed(plan.lane_expr, value_node, DataType::FP32, even_suffix) << ", "
       << emitResolvedScalarValueExprSuffixed(plan.lane_expr, value_node, DataType::FP32, odd_suffix) << "));\n";
}

}  // namespace ThorImplementation

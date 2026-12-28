// The per-op catalog (plans/Thor_Expression_Review_Plan_2026-12-16.md, G1b). catalogCase() builds a small valid graph
// for every ExprOp through the public API, in an exhaustive switch: a new op does not build until it has a case here,
// and its case is then held to every check below. Each check compares two code paths that must agree on an op but are
// written separately:
// - the operand roles (computeGradientReach) against the operands the op's VJP rule gives a gradient;
// - the deferred-shape backward template's forward link (FusedEquation::requiresForwardExecutionForBackward) against
//   the forward values the concrete backward build asks for;
// - the planner's bound stage inputs against the inputs each stage reads, with the op's operands computed;
// - the planner's fused stages against the CUDA source emitter, which must emit each of them;
// - the shape rules, which must give every node's dims, forward and backward.
// An op only a VJP rule makes is checked in the backward graph of the forward op whose rule makes it.

#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/ExpressionTestHooks.h"
#include "Utilities/Expression/Fp8BlockLowering.h"
#include "Utilities/Expression/FusedEquationParts.h"
#include "Utilities/Expression/RaggedExpression.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ThorImplementation;

namespace {

struct CatalogInput {
    std::string name;
    DataType dtype;
    std::vector<uint64_t> dims;  // empty for a runtime scalar
    bool runtime_scalar = false;
};

// The op's name, for messages.
std::string nameOf(ExprOp op) { return kExprOpInfo.at(static_cast<size_t>(op) - static_cast<size_t>(ExprOp::INPUT)).name; }

// How the catalog reaches an op: in the forward graph it builds, or in that graph's backward (an op only a VJP rule
// makes).
// Lowering: the op is made by the execution planner's lowering of the forward graph (Fp8BlockLowering.h).
enum class MadeBy { Forward, Vjp, Lowering };

struct CatalogCase {
    MadeBy made_by = MadeBy::Forward;
    PhysicalOutputs forward;
    std::vector<CatalogInput> inputs;
    // AutoDiff refuses a backward through the op, by name: a comparison, a rounding or an argmin (a derivative that is
    // zero or undefined everywhere it exists), digamma (no trigamma yet), and an embedding table (row-sparse: Thor's
    // embedding backward, not this build).
    bool backward_refused = false;
};

bool isFloatingDType(DataType dtype) {
    return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16;
}

class CatalogBuilder {
   public:
    explicit CatalogBuilder(bool computed_operands) : computed_operands(computed_operands) {}

    // A tensor input. With computed operands, a floating input reaches the op through a multiply, so the op's operand
    // is a value a fused stage computes rather than a root the planner binds directly.
    Expression in(const std::string& name, std::vector<uint64_t> dims, DataType dtype = DataType::FP32) {
        inputs.push_back({name, dtype, std::move(dims)});
        const Expression x = Expression::input(name, dtype, dtype);
        return computed_operands && isFloatingDType(dtype) ? x * Expression::constantScalar(1.5) : x;
    }
    Expression x() { return in("x", {4, 8}); }
    Expression w() { return in("w", {4, 8}); }
    Expression runtimeScalar(const std::string& name, DataType dtype = DataType::FP32) {
        inputs.push_back({name, dtype, {}, true});
        return Expression::runtimeScalar(name, dtype, dtype);
    }
    Expression tensorRuntimeScalar(const std::string& name, DataType dtype = DataType::FP32) {
        inputs.push_back({name, dtype, {1}, true});
        return Expression::tensorRuntimeScalar(name, dtype, dtype);
    }
    RaggedExpression raggedX() {
        const RaggedTensorDescriptor descriptor(DataType::FP32, {4}, 3, 9, 9, DataType::UINT32);
        inputs.push_back({"x", DataType::FP32, descriptor.getValuesDimensions()});
        inputs.push_back({"offsets", DataType::UINT32, {descriptor.getBatchSize() + 1}});
        const RaggedExpression x = RaggedExpression::input("x", "offsets", descriptor);
        return computed_operands ? x.mapValues([](const Expression& v) { return v * Expression::constantScalar(1.5); }) : x;
    }

    CatalogCase forward(const Expression& y) { return made(MadeBy::Forward, Expression::outputs({{"y", y}})); }
    CatalogCase vjp(const Expression& y) { return made(MadeBy::Vjp, Expression::outputs({{"y", y}})); }
    CatalogCase lowering(const Expression& y) { return made(MadeBy::Lowering, Expression::outputs({{"y", y}})); }
    CatalogCase made(MadeBy made_by, const Outputs& outputs) {
        CatalogCase c;
        c.made_by = made_by;
        c.forward = outputs.physicalOutputs();
        c.inputs = inputs;
        std::vector<DataType> dtypes(c.forward.expr->inputs.size(), DataType::FP32);
        for (const NamedInput& input : c.forward.expr->inputs) {
            for (const CatalogInput& known : inputs) {
                if (known.name == input.name) {
                    dtypes.at(input.slot) = known.dtype;
                }
            }
        }
        resolveOutputsDTypesInPlace(c.forward, dtypes);
        return c;
    }

   private:
    bool computed_operands;
    std::vector<CatalogInput> inputs;
};

CatalogCase backwardRefused(CatalogCase c) {
    c.backward_refused = true;
    return c;
}

CudaKernelExpression scaledCopyKernel() {
    const CudaKernelExpression backward = CudaKernelExpression::builder("catalog_copy_backward")
                                              .source(R"cuda(
extern "C" __global__ void catalog_copy_backward_kernel(const float* dy, float* dx) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dx[i] = 2.0f * dy[i];
}
)cuda")
                                              .entry("catalog_copy_backward_kernel")
                                              .input("dy", DataType::FP32)
                                              .outputLike("dx", DataType::FP32, "dy")
                                              .launchGrid1D(CudaKernelExpression::DimExpr::numel("dy"))
                                              .build();
    CudaKernelExpression::Builder builder = CudaKernelExpression::builder("catalog_copy");
    builder.source(R"cuda(
extern "C" __global__ void catalog_copy_kernel(const float* x, float* y) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = 2.0f * x[i];
}
)cuda")
        .entry("catalog_copy_kernel")
        .input("x", DataType::FP32)
        .outputLike("y", DataType::FP32, "x")
        .launchGrid1D(CudaKernelExpression::DimExpr::numel("x"));
    builder.backward("y", backward, "dy", {{"dx", "x"}});
    return builder.build();
}

// The catalog: a graph holding each op. Exhaustive over ExprOp (no default): a new op fails the build here until it
// has a case.
CatalogCase catalogCase(ExprOp op, bool computed_operands) {
    CatalogBuilder b(computed_operands);
    switch (op) {
        // Leaves.
        case ExprOp::INPUT:
            return b.forward(b.x().exp());
        case ExprOp::RUNTIME_SCALAR:
            return b.forward(b.x() * b.runtimeScalar("s"));
        case ExprOp::TENSOR_RUNTIME_SCALAR:
            return b.forward(b.x() * b.tensorRuntimeScalar("s"));
        case ExprOp::SCALAR_FP:
            return b.forward(b.x() * Expression::constantScalar(2.0));
        case ExprOp::FILL:
            return b.forward(b.x() + Expression::fill(1.0, {4, 8}, DataType::FP32));

        // Pointwise binary.
        case ExprOp::ADD:
            return b.forward(b.x() + b.w());
        case ExprOp::SUB:
            return b.forward(b.x() - b.w());
        case ExprOp::MUL:
            return b.forward(b.x() * b.w());
        case ExprOp::DIV:
            return b.forward(b.x() / b.w());
        case ExprOp::POW:
            return b.forward(b.x().pow(b.w()));
        case ExprOp::MIN:
            return b.forward(b.x().min(b.w()));
        case ExprOp::MAX:
            return b.forward(b.x().max(b.w()));
        case ExprOp::EQUAL:
            return backwardRefused(b.forward(b.x().equal(b.w())));
        case ExprOp::NOT_EQUAL:
            return backwardRefused(b.forward(b.x().notEqual(b.w())));
        case ExprOp::LESS:
            return backwardRefused(b.forward(b.x().lessThan(b.w())));
        case ExprOp::LESS_EQUAL:
            return backwardRefused(b.forward(b.x().lessEqual(b.w())));
        case ExprOp::GREATER:
            return backwardRefused(b.forward(b.x().greaterThan(b.w())));
        case ExprOp::GREATER_EQUAL:
            return backwardRefused(b.forward(b.x().greaterEqual(b.w())));
        case ExprOp::LOGICAL_AND:
            return backwardRefused(b.forward(b.x().logicalAnd(b.w())));
        case ExprOp::LOGICAL_OR:
            return backwardRefused(b.forward(b.x().logicalOr(b.w())));
        case ExprOp::WHERE: {
            const Expression c = b.in("c", {4, 8}, DataType::BOOLEAN);
            return b.forward(Expression::where(c, b.x(), b.w()));
        }
        case ExprOp::DROPOUT: {
            const Expression x = b.x();
            return b.forward(x.dropout(b.tensorRuntimeScalar("seed", DataType::INT64),
                                       b.tensorRuntimeScalar("sequence", DataType::INT64),
                                       0.25));
        }
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2: {
            const Expression x = b.x();
            return b.forward(x.stochasticRound(Expression::stochasticRoundTarget(op), b.runtimeScalar("seed")));
        }
        case ExprOp::SCALE_GRADIENT:
            return b.forward(b.x().scaleGradient(b.runtimeScalar("scale")));
        // A block-scaled FP8 matmul: x W^T reads both copies along their rows, x^T W both down their columns.
        case ExprOp::FP8_QUANTIZE_BLOCKS:
        case ExprOp::FP8_BLOCKS_ALONG_ROWS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_ROWS:
        case ExprOp::FP8_BLOCKS_ALONG_COLUMNS:
        case ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS: {
            const bool along_columns = op == ExprOp::FP8_BLOCKS_ALONG_COLUMNS || op == ExprOp::FP8_BLOCK_SCALES_ALONG_COLUMNS;
            const Expression x = b.x().quantizeFp8Blocks();
            const Expression w = b.w().quantizeFp8Blocks();
            const Expression y = Expression::matmul(x, w, along_columns, !along_columns, std::nullopt, DataType::BF16);
            // The quantization's gradient is straight through; its routes are the planner's and never differentiated.
            return op == ExprOp::FP8_QUANTIZE_BLOCKS ? b.forward(y) : backwardRefused(b.lowering(y));
        }

        // Pointwise unary.
        case ExprOp::LOGICAL_NOT:
            return backwardRefused(b.forward(b.x().logicalNot()));
        case ExprOp::CAST:
            return b.forward(b.x().cast(DataType::FP16));
        case ExprOp::NEG:
            return b.forward(-b.x());
        case ExprOp::ABS:
            return b.forward(b.x().abs());
        case ExprOp::CEIL:
            return backwardRefused(b.forward(b.x().ceil()));
        case ExprOp::FLOOR:
            return backwardRefused(b.forward(b.x().floor()));
        case ExprOp::ROUND:
            return backwardRefused(b.forward(b.x().round()));
        case ExprOp::TRUNC:
            return backwardRefused(b.forward(b.x().trunc()));
        case ExprOp::SIN:
            return b.forward(b.x().sin());
        case ExprOp::COS:
            return b.forward(b.x().cos());
        case ExprOp::TAN:
            return b.forward(b.x().tan());
        case ExprOp::ASIN:
            return b.forward(b.x().asin());
        case ExprOp::ACOS:
            return b.forward(b.x().acos());
        case ExprOp::ATAN:
            return b.forward(b.x().atan());
        case ExprOp::SINH:
            return b.forward(b.x().sinh());
        case ExprOp::COSH:
            return b.forward(b.x().cosh());
        case ExprOp::ASINH:
            return b.forward(b.x().asinh());
        case ExprOp::ACOSH:
            return b.forward(b.x().acosh());
        case ExprOp::ATANH:
            return b.forward(b.x().atanh());
        case ExprOp::ERF:
            return b.forward(b.x().erf());
        case ExprOp::ERFC:
            return b.forward(b.x().erfc());
        case ExprOp::ERFCX:
            return b.forward(b.x().erfcx());
        case ExprOp::ERFINV:
            return b.forward(b.x().erfinv());
        case ExprOp::ERFCINV:
            return b.forward(b.x().erfcinv());
        case ExprOp::TGAMMA:
            return b.forward(b.x().tgamma());
        case ExprOp::LGAMMA:
            return b.forward(b.x().lgamma());
        case ExprOp::DIGAMMA:
            return backwardRefused(b.forward(b.x().digamma()));
        case ExprOp::EXP:
            return b.forward(b.x().exp());
        case ExprOp::EXPM1:
            return b.forward(b.x().expm1());
        case ExprOp::EXP2:
            return b.forward(b.x().exp2());
        case ExprOp::EXP10:
            return b.forward(b.x().exp10());
        case ExprOp::LN:
            return b.forward(b.x().ln());
        case ExprOp::LOG1P:
            return b.forward(b.x().log1p());
        case ExprOp::LOG2:
            return b.forward(b.x().log2());
        case ExprOp::LOG10:
            return b.forward(b.x().log10());
        case ExprOp::SQRT:
            return b.forward(b.x().sqrt());
        case ExprOp::TANH:
            return b.forward(b.x().tanh());
        case ExprOp::NORMCDF:
            return b.forward(b.x().normcdf());
        case ExprOp::SIGMOID:
            return b.forward(b.x().sigmoid());
        case ExprOp::ROPE:
            return b.forward(b.in("x", {1, 2, 4, 8}).rotaryPositionEmbedding());
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
            return b.vjp(b.x().min(b.w()));
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
            return b.vjp(b.x().max(b.w()));

        // Shape and layout.
        case ExprOp::RESHAPE:
            return b.forward(b.x().reshape({8, 4}));
        case ExprOp::STRIDED_VIEW:
            return b.forward(b.x().stridedView({4, 4}, {8, 1}));
        case ExprOp::STRIDED_VIEW_BACKWARD:
            return b.forward(b.in("x", {4, 4}).stridedViewBackward({4, 8}, {4, 4}, {8, 1}));
        case ExprOp::UNSQUEEZE:
            return b.forward(b.x().unsqueeze({0}));
        case ExprOp::SQUEEZE:
            return b.forward(b.in("x", {1, 4, 8}).squeeze({0}));
        case ExprOp::TRANSPOSE:
            return b.forward(b.x().transpose());
        case ExprOp::BROADCAST_TO:
            return b.forward(b.in("x", {1, 8}).broadcastTo({4, 8}));
        case ExprOp::TAKE_ALONG_AXIS: {
            const Expression x = b.x();
            return b.forward(x.takeAlongAxis(b.in("indices", {4, 3}, DataType::UINT32)));
        }
        case ExprOp::TAKE_ALONG_AXIS_BACKWARD: {
            const Expression x = b.x();
            return b.vjp(x.takeAlongAxis(b.in("indices", {4, 3}, DataType::UINT32)));
        }

        // Reductions and scans.
        case ExprOp::REDUCE_SUM:
            return b.forward(b.x().reduce_sum({1}));
        case ExprOp::REDUCE_PROD:
            return b.forward(b.x().reduce_prod({1}));
        case ExprOp::REDUCE_MIN:
        case ExprOp::REDUCE_MIN_BACKWARD:
            return op == ExprOp::REDUCE_MIN ? b.forward(b.x().reduce_min({1})) : b.vjp(b.x().reduce_min({1}));
        case ExprOp::REDUCE_MAX:
        case ExprOp::REDUCE_MAX_BACKWARD:
            return op == ExprOp::REDUCE_MAX ? b.forward(b.x().reduce_max({1})) : b.vjp(b.x().reduce_max({1}));
        case ExprOp::REDUCE_ARGMIN:
            return backwardRefused(b.forward(b.x().argmin({1})));
        case ExprOp::REDUCE_ARGMAX:
            return backwardRefused(b.forward(b.x().argmax({1})));
        case ExprOp::REDUCE_AVG:
            return b.forward(b.x().reduce_mean({1}));
        case ExprOp::REDUCE_NORM1:
            return b.forward(b.x().reduce_norm1({1}));
        case ExprOp::REDUCE_NORM2:
            return b.forward(b.x().reduce_norm2({1}));
        case ExprOp::REDUCE_SUM_SQUARES:
            return b.forward(b.x().reduce_sum_squares({1}));
        case ExprOp::SCAN:
            return b.forward(b.x().scan());
        case ExprOp::SCAN_MIN_BACKWARD:
            return b.vjp(b.x().scan(ScanOp::Min));
        case ExprOp::SCAN_MAX_BACKWARD:
            return b.vjp(b.x().scan(ScanOp::Max));
        case ExprOp::SEGMENTED_SCAN: {
            const Expression x = b.in("x", {12});
            return b.forward(x.segmentedScan(b.in("offsets", {5}, DataType::UINT32)));
        }
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD: {
            const Expression x = b.in("x", {12});
            const ScanOp scan_op = op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD ? ScanOp::Min : ScanOp::Max;
            return b.vjp(x.segmentedScan(b.in("offsets", {5}, DataType::UINT32), scan_op));
        }
        case ExprOp::SEGMENTED_REDUCE_SUM: {
            const Expression x = b.in("x", {12});
            return b.forward(x.segmentedReduceSum(b.in("offsets", {5}, DataType::UINT32)));
        }
        case ExprOp::SEGMENTED_REDUCE_MEAN: {
            const Expression x = b.in("x", {12});
            return b.forward(x.segmentedReduceMean(b.in("offsets", {5}, DataType::UINT32)));
        }
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD: {
            const Expression x = b.in("x", {12});
            const Expression y = x.segmentedReduceMin(b.in("offsets", {5}, DataType::UINT32));
            return op == ExprOp::SEGMENTED_REDUCE_MIN ? b.forward(y) : b.vjp(y);
        }
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD: {
            const Expression x = b.in("x", {12});
            const Expression y = x.segmentedReduceMax(b.in("offsets", {5}, DataType::UINT32));
            return op == ExprOp::SEGMENTED_REDUCE_MAX ? b.forward(y) : b.vjp(y);
        }

        // Ragged.
        case ExprOp::RAGGED_VALUEWISE_EXTENT: {
            const Expression values = b.in("x", {12});
            return b.forward(values.relu().withRaggedRuntimeExtent(
                b.in("partition", {1}, DataType::UINT32), 4, 12, 1, RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT));
        }
        case ExprOp::SEGMENTED_BROADCAST:
            return b.forward(b.raggedX().segment_softmax().getValues());
        case ExprOp::SOFTMAX:
            return b.forward(b.x().softmax());
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
            return b.vjp(b.raggedX().softmax().getValues());

        // Contractions and convolutions.
        case ExprOp::MATMUL: {
            const Expression a = b.in("a", {4, 3});
            return b.forward(Expression::matmul(a, b.in("b", {3, 5})));
        }
        case ExprOp::GEMM: {
            const Expression a = b.in("a", {4, 3});
            const Expression bb = b.in("b", {3, 5});
            return b.forward(Expression::gemm(a, bb, b.in("c", {4, 5}), 1.0, 0.5));
        }
        case ExprOp::CONV2D:
        case ExprOp::CONV2D_BACKWARD_DATA:
        case ExprOp::CONV2D_BACKWARD_FILTER: {
            const Expression x = b.in("x", {1, 3, 3, 2});
            const Expression y = Expression::conv2d(x, b.in("w", {3, 2, 2, 2}), ConvolutionSpatial2d{});
            return op == ExprOp::CONV2D ? b.forward(y) : b.vjp(y);
        }
        case ExprOp::CONV3D:
        case ExprOp::CONV3D_BACKWARD_DATA:
        case ExprOp::CONV3D_BACKWARD_FILTER: {
            const Expression x = b.in("x", {1, 3, 3, 3, 2});
            const Expression y = Expression::conv3d(x, b.in("w", {3, 2, 2, 2, 2}), ConvolutionSpatial3d{});
            return op == ExprOp::CONV3D ? b.forward(y) : b.vjp(y);
        }
        case ExprOp::DIRECT_CONV1D:
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS: {
            const Expression x = b.in("x", {2, 20, 8});
            const Expression w = b.in("w", {8, 4, 1});
            const Expression y = Expression::directConv1d(x, w, b.in("b", {8}), 4, ConvolutionSpatial1d::causal(4), 8);
            return op == ExprOp::DIRECT_CONV1D ? b.forward(y) : b.vjp(y);
        }
        case ExprOp::DIRECT_CONVND:
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS: {
            const Expression x = b.in("x", {1, 5, 5, 8});
            const Expression w = b.in("w", {8, 3, 3, 1});
            const Expression y = Expression::directConv2d(x, w, b.in("b", {8}), ConvolutionSpatial2d{}, 8);
            return op == ExprOp::DIRECT_CONVND ? b.forward(y) : b.vjp(y);
        }

        // Normalizations.
        case ExprOp::RMSNORM:
        case ExprOp::RMSNORM_BACKWARD_X:
        case ExprOp::RMSNORM_BACKWARD_SCALE: {
            const Expression x = b.x();
            const Expression y = Expression::rmsNorm(x, b.in("g", {8}), 8);
            return op == ExprOp::RMSNORM ? b.forward(y) : b.vjp(y);
        }
        case ExprOp::LAYERNORM:
        case ExprOp::LAYERNORM_BACKWARD_X:
        case ExprOp::LAYERNORM_BACKWARD_SCALE:
        case ExprOp::LAYERNORM_BACKWARD_BIAS: {
            const Expression x = b.x();
            const Expression g = b.in("g", {8});
            const Expression y = Expression::layerNorm(x, g, b.in("beta", {8}), 8);
            return op == ExprOp::LAYERNORM ? b.forward(y) : b.vjp(y);
        }

        // Attention and lookups.
        case ExprOp::ATTENTION:
        case ExprOp::ATTENTION_BACKWARD_Q:
        case ExprOp::ATTENTION_BACKWARD_K:
        case ExprOp::ATTENTION_BACKWARD_V:
        case ExprOp::ATTENTION_BACKWARD_BIAS: {
            const Expression q = b.in("q", {1, 2, 4, 8});
            const Expression k = b.in("k", {1, 2, 4, 8});
            const Expression v = b.in("v", {1, 2, 4, 8});
            const Expression y = Expression::scaledDotProductAttention(q, k, v, b.in("bias", {1, 2, 4, 4}));
            return op == ExprOp::ATTENTION ? b.forward(y) : b.vjp(y);
        }
        case ExprOp::EMBEDDING_LOOKUP: {
            const Expression indices = b.in("indices", {4}, DataType::UINT32);
            return backwardRefused(b.forward(Expression::embeddingLookup(indices, b.in("table", {10, 8}))));
        }
        case ExprOp::CUDA_KERNEL_OUTPUT: {
            const Expression x = b.x();
            return b.made(MadeBy::Forward, scaledCopyKernel().apply({{"x", x}}));
        }
        case ExprOp::EINSUM:
        case ExprOp::EINSUM_BACKWARD: {
            const Expression a = b.in("a", {4, 3});
            const Expression y = Expression::einsum("ij,jk->ik", {a, b.in("b", {3, 5})});
            return op == ExprOp::EINSUM ? b.forward(y) : b.vjp(y);
        }

        // Pooling: a maximum over windows that share positions, whose backward reads the places its forward keeps.
        case ExprOp::POOL:
        case ExprOp::POOL_BACKWARD: {
            const Expression y = b.in("x", {2, 9, 8, 4}).maxPool({3, 3}, {2, 2}, {1, 1}, {1, 1});
            return op == ExprOp::POOL ? b.forward(y) : b.vjp(y);
        }

        // Upsampling: a linear one, which is a stage of its own both ways (one that repeats its input is a broadcast).
        case ExprOp::UPSAMPLE:
        case ExprOp::UPSAMPLE_BACKWARD: {
            const Expression y = b.in("x", {2, 3, 4, 4}).upsampleTo({5, 8}, UpsamplingKind::Linear);
            return op == ExprOp::UPSAMPLE ? b.forward(y) : b.vjp(y);
        }
    }
    // Reached by an op with no case above (the switch also warns under -Wswitch).
    throw std::logic_error(std::string(isExprOp(op) ? nameOf(op) : "an op outside the enum") + " has no case in catalogCase.");
}

bool holdsOp(const PhysicalOutputs& outputs, ExprOp op) {
    if (outputs.expr) {
        for (const ExprNode& node : outputs.expr->nodes) {
            if (node.op == op) {
                return true;
            }
        }
    }
    return outputs.isConditional() && (holdsOp(outputs.conditional->predicate, op) || holdsOp(outputs.conditional->then_branch, op) ||
                                       holdsOp(outputs.conditional->else_branch, op));
}

std::vector<std::string> tensorInputNames(const CatalogCase& c) {
    std::vector<std::string> names;
    for (const CatalogInput& input : c.inputs) {
        if (!input.runtime_scalar && std::find(names.begin(), names.end(), input.name) == names.end()) {
            names.push_back(input.name);
        }
    }
    return names;
}

std::unordered_map<std::string, std::vector<uint64_t>> inputDims(const CatalogCase& c) {
    std::unordered_map<std::string, std::vector<uint64_t>> dims;
    for (const CatalogInput& input : c.inputs) {
        if (!input.dims.empty()) {
            dims.emplace(input.name, input.dims);
        }
    }
    return dims;
}

std::unordered_map<std::string, DataType> inputDTypes(const CatalogCase& c) {
    std::unordered_map<std::string, DataType> dtypes;
    for (const CatalogInput& input : c.inputs) {
        dtypes.emplace(input.name, input.dtype);
    }
    return dtypes;
}

BackwardBuildResult buildBackward(const CatalogCase& c, const std::vector<std::string>& wrt) {
    return buildBackwardOutputsWithForwardValueRequirements(c.forward, wrt, std::string("dy"), inputDims(c));
}


std::vector<ExprOp> allOps() {
    std::vector<ExprOp> ops;
    for (const ExprOpInfo& info : kExprOpInfo) {
        ops.push_back(info.op);
    }
    return ops;
}

}  // namespace

TEST(ExprOpCatalog, EveryOpIsInItsCatalogGraph) {
    for (const ExprOp op : allOps()) {
        SCOPED_TRACE(nameOf(op));
        try {
            const CatalogCase c = catalogCase(op, false);
            if (c.made_by == MadeBy::Forward) {
                EXPECT_TRUE(holdsOp(c.forward, op));
            } else if (c.made_by == MadeBy::Lowering) {
                PhysicalOutputs lowered = c.forward;
                lowered.expr = std::make_shared<PhysicalExpression>(*c.forward.expr);
                lowerFp8BlockQuantization(*lowered.expr, lowered.outputs);
                EXPECT_TRUE(holdsOp(lowered, op)) << "the planner's lowering of its catalog graph does not make it";
            } else {
                EXPECT_TRUE(holdsOp(buildBackward(c, {}).outputs, op)) << "the VJP of its catalog graph does not make it";
            }
        } catch (const std::exception& e) {
            ADD_FAILURE() << e.what();
        }
    }
}

namespace {

// The forward graph's output node (the catalog's graphs have one output, "y").
uint32_t forwardOutputNode(const CatalogCase& c) { return c.forward.outputs.front().node_idx; }

const NamedOutput* findOutput(const PhysicalOutputs& outputs, const std::string& name) {
    for (const NamedOutput& output : outputs.outputs) {
        if (output.name == name) {
            return &output;
        }
    }
    return nullptr;
}

// The dims and dtypes of a backward graph's inputs: the forward's inputs as the catalog gave them, the upstream
// gradient as the forward output, and each saved forward value as the forward node it saves (the places a pooling keeps
// beside its output are of poolPlacesDType, in its output's dims).
struct BackwardInputs {
    std::unordered_map<std::string, std::vector<uint64_t>> dims;
    std::unordered_map<std::string, DataType> dtypes;
};

BackwardInputs backwardInputs(const CatalogCase& c, const BackwardBuildResult& build) {
    BackwardInputs inputs{inputDims(c), inputDTypes(c)};
    const std::vector<std::vector<uint64_t>> node_dims = detail::autodiffForwardNodeDimsForTests(c.forward, inputDims(c));
    const ExprNode& y = c.forward.expr->nodes.at(forwardOutputNode(c));
    inputs.dims["dy"] = node_dims.at(forwardOutputNode(c));
    inputs.dtypes["dy"] = y.output_dtype.value_or(DataType::FP32);
    for (const ForwardValueRequirement& requirement : build.forward_value_requirements) {
        inputs.dims[requirement.backward_input_name] = node_dims.at(requirement.forward_node_index);
        const ExprNode& saved = c.forward.expr->nodes.at(requirement.forward_node_index);
        const bool places = requirement.kind == ForwardValueRequirementKind::Preactivation && isPoolOp(saved.op);
        inputs.dtypes[requirement.backward_input_name] = places ? poolPlacesDType(saved) : saved.output_dtype.value_or(DataType::FP32);
    }
    return inputs;
}

PhysicalOutputs resolvedBackward(const BackwardBuildResult& build, const BackwardInputs& inputs) {
    PhysicalOutputs backward = build.outputs;
    std::vector<DataType> dtypes(backward.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : backward.expr->inputs) {
        const auto it = inputs.dtypes.find(input.name);
        if (it != inputs.dtypes.end()) {
            dtypes.at(input.slot) = it->second;
        }
    }
    resolveOutputsDTypesInPlace(backward, dtypes);
    return backward;
}

}  // namespace

TEST(ExprOpCatalog, ShapeRulesGiveEveryNodeItsDimsForwardAndBackward) {
    for (const ExprOp op : allOps()) {
        SCOPED_TRACE(nameOf(op));
        try {
            const CatalogCase c = catalogCase(op, false);
            EXPECT_NO_THROW((void)inferOutputDims(c.forward, inputDims(c))) << "forward";
            if (c.backward_refused) {
                continue;
            }
            const BackwardBuildResult build = buildBackward(c, {});
            EXPECT_NO_THROW((void)inferOutputDims(build.outputs, backwardInputs(c, build).dims)) << "backward";
        } catch (const std::exception& e) {
            ADD_FAILURE() << e.what();
        }
    }
}

TEST(ExprOpCatalog, VjpRulesGiveAGradientExactlyWhereTheRolesLetOneThrough) {
    // computeGradientReach follows the operand roles. The VJP rules are written per op: each gives some operands a
    // gradient. For each input of each catalog graph the two must agree: a gradient that is not a FILL of zeros exactly
    // where the roles let one through. An input whose only use is structural is refused by name when asked for, and an
    // op whose backward is refused refuses it whichever input is asked for.
    for (const ExprOp op : allOps()) {
        SCOPED_TRACE(nameOf(op));
        try {
            const CatalogCase c = catalogCase(op, false);
            if (c.made_by != MadeBy::Forward) {
                continue;
            }
            for (const std::string& name : tensorInputNames(c)) {
                SCOPED_TRACE(name);
                const bool reached = computeGradientReach(*c.forward.expr, {name}).at(forwardOutputNode(c));
                BackwardBuildResult build;
                try {
                    build = buildBackward(c, {name});
                } catch (const std::runtime_error& e) {
                    const std::string message = e.what();
                    if (message.find("Structural metadata") != std::string::npos) {
                        EXPECT_FALSE(reached) << "refused as structural, but the roles let a gradient through";
                    } else {
                        EXPECT_TRUE(c.backward_refused && reached) << message;
                    }
                    continue;
                }
                EXPECT_FALSE(c.backward_refused && reached) << "the catalog says this backward is refused";
                const NamedOutput* grad = findOutput(build.outputs, name + "_grad");
                ASSERT_NE(grad, nullptr);
                const bool contributes = build.outputs.expr->nodes.at(grad->node_idx).op != ExprOp::FILL;
                EXPECT_EQ(contributes, reached) << (reached ? "reached" : "not reached");
            }
        } catch (const std::exception& e) {
            ADD_FAILURE() << e.what();
        }
    }
}

TEST(ExprOpCatalog, DeferredBackwardTemplateLinksToTheForwardExactlyWhenTheConcreteBackwardNeedsIt) {
    // FusedEquation::compileBackward decides requiresForwardExecutionForBackward from the shape-deferred template (and
    // the forward ops whose backward reads saved state); stamping builds the concrete backward, whose forward value
    // requirements are what it actually binds. A backward the template calls unlinked but that needs forward values
    // fails at stamp; one it calls linked that needs none makes a caller run the forward for nothing.
    for (const ExprOp op : allOps()) {
        SCOPED_TRACE(nameOf(op));
        try {
            const CatalogCase c = catalogCase(op, false);
            if (c.backward_refused) {
                continue;
            }
            const std::unordered_map<std::string, std::string> upstream = {{"y", "dy"}};
            const PhysicalOutputs deferred = buildDeferredShapeBackwardOutputsTemplate(c.forward, {}, std::string("dy"));
            const bool stateful = fused_equation_parts::forwardStatefulOpParticipatesInRequestedVjp(c.forward, {}, upstream);
            const bool template_linked = fused_equation_parts::physicalOutputsRequireLinkedForwardExecution(deferred) || stateful;
            const bool concrete_linked = !buildBackward(c, {}).forward_value_requirements.empty() || stateful;
            EXPECT_EQ(template_linked, concrete_linked) << "template " << template_linked << ", concrete " << concrete_linked;
        } catch (const std::exception& e) {
            ADD_FAILURE() << e.what();
        }
    }
}

namespace {

// Every stage's bound inputs are values that exist when it runs (a root input or an earlier stage's output), one per
// input slot of its expression, and each slot is read by an INPUT node of the stage.
void expectStagesBindWhatTheyRead(const detail::EquationCompilerPlanForTests& plan, size_t num_root_inputs) {
    std::unordered_set<uint32_t> available;
    for (uint32_t id = 0; id < num_root_inputs; ++id) {
        available.insert(id);
    }
    // A view of a value (a reshape, a strided view) is an alias of it, not a stage's output: there once its source is.
    auto addAliases = [&]() {
        for (bool added = true; added;) {
            added = false;
            for (const CompiledValueAlias& alias : plan.value_aliases) {
                if (available.contains(alias.source_value_id) && available.insert(alias.value_id).second) {
                    added = true;
                }
            }
        }
    };
    addAliases();
    for (size_t s = 0; s < plan.stages.size(); ++s) {
        const PhysicalExecutionStage& stage = plan.stages[s];
        SCOPED_TRACE("stage " + std::to_string(s) + " (" + executionStageKindName(stage.kind) + ")");
        EXPECT_EQ(stage.input_value_ids.size(), stage.expr.inputs.size());
        for (const uint32_t id : stage.input_value_ids) {
            EXPECT_TRUE(available.contains(id)) << "value " << id << " is bound before anything produces it";
        }
        std::vector<bool> read(stage.expr.inputs.size(), false);
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op == ExprOp::INPUT || node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
                ASSERT_LT(node.input_slot, read.size());
                read[node.input_slot] = true;
            }
        }
        for (size_t slot = 0; slot < read.size(); ++slot) {
            EXPECT_TRUE(read[slot]) << "input " << stage.expr.inputs[slot].name << " is bound but nothing reads it";
        }
        for (const CompiledStageOutput& output : stage.outputs) {
            available.insert(output.value_id);
        }
        addAliases();
    }
    for (const CompiledStageOutput& output : plan.final_outputs) {
        EXPECT_TRUE(available.contains(output.value_id)) << output.name << " is never produced";
    }
}

void expectFusedStagesEmit(const detail::EquationCompilerPlanForTests& plan) {
    for (const PhysicalExecutionStage& stage : plan.stages) {
        if (stage.kind != ExecutionStageKind::FusedKernel) {
            continue;
        }
        const FusedKernelFormSelection selection = CudaSourceEmitter::selectFlatForm(stage);
        if (selection.compiled_at_stamp) {
            continue;  // emitted at stamp with output dims, in a specialized-broadcast form
        }
        EXPECT_NO_THROW((void)CudaSourceEmitter::emitFlat(stage, selection, "k"));
    }
}

}  // namespace

TEST(ExprOpCatalog, PlannedStagesBindWhatTheyReadAndFusedStagesEmit) {
    // With every floating operand computed in a fused stage, so the planner must route each operand of the op's stage
    // from another stage (A3: its hand-written operand lists missed some), forward and backward.
    for (const ExprOp op : allOps()) {
        SCOPED_TRACE(nameOf(op));
        try {
            const CatalogCase c = catalogCase(op, true);
            {
                SCOPED_TRACE("forward");
                const detail::EquationCompilerPlanForTests plan = planForTest(c.forward);
                expectStagesBindWhatTheyRead(plan, c.forward.expr->inputs.size());
                expectFusedStagesEmit(plan);
            }
            if (c.backward_refused) {
                continue;
            }
            SCOPED_TRACE("backward");
            const BackwardBuildResult build = buildBackward(c, {});
            const PhysicalOutputs backward = resolvedBackward(build, backwardInputs(c, build));
            const detail::EquationCompilerPlanForTests plan = planForTest(backward);
            expectStagesBindWhatTheyRead(plan, backward.expr->inputs.size());
            expectFusedStagesEmit(plan);
        } catch (const std::exception& e) {
            ADD_FAILURE() << e.what();
        }
    }
}

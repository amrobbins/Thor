// POOL and POOL_BACKWARD (Expression::maxPool, Expression::averagePool): the ops' dims, dtypes and JSON form, how they
// plan, and the stage running forward and backward against a double-precision reference. A maximum whose windows share
// positions keeps each maximum's place in its training forward, which its backward reads. An average whose windows tile
// its input, or are the whole of it, is a mean and its gradient a broadcast (GeneralFormLowering.h). The kernels alone are
// test/Utilities/TensorOperations/DeepLearning/PoolingKernelsTest.cpp.
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExprTraversal.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/GeneralFormLowering.h"
#include "Utilities/Expression/PoolingStage.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

bool hasCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Tensor toGpu(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    EXPECT_EQ(cpu.getTotalNumElements(), values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        switch (dtype) {
            case DataType::FP16:
                cpu.getMemPtr<__half>()[i] = __float2half(values[i]);
                break;
            case DataType::BF16:
                cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
                break;
            default:
                cpu.getMemPtr<float>()[i] = values[i];
                break;
        }
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> fromGpu(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<float> values(cpu.getTotalNumElements());
    for (size_t i = 0; i < values.size(); ++i) {
        switch (gpu.getDataType()) {
            case DataType::FP16:
                values[i] = __half2float(cpu.getMemPtr<__half>()[i]);
                break;
            case DataType::BF16:
                values[i] = __bfloat162float(cpu.getMemPtr<__nv_bfloat16>()[i]);
                break;
            default:
                values[i] = cpu.getMemPtr<float>()[i];
                break;
        }
    }
    return values;
}

// Sixty-fourths in [-1, 1]: exact in every dtype the tests use, with equal maxima in many windows.
std::vector<float> randomValues(size_t count, std::mt19937& rng, int levels = 64) {
    std::uniform_int_distribution<int> dist(-levels, levels);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(dist(rng)) / static_cast<float>(levels);
    return values;
}

uint64_t countOf(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (const uint64_t d : dims) count *= d;
    return count;
}

size_t countNamed(const std::vector<std::string>& names, const std::string& name) {
    return static_cast<size_t>(std::count(names.begin(), names.end(), name));
}

std::vector<PhysicalExecutionStage::Kind> plannedKinds(const Expression& y) {
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), DataType::FP32));
    std::vector<PhysicalExecutionStage::Kind> kinds;
    for (const PhysicalExecutionStage& stage : planStagesForTest(outputs)) {
        kinds.push_back(stage.kind);
    }
    return kinds;
}

// A pooling: its input's dims [N, spatial..., C] and its windows, one entry a spatial axis.
struct Pool {
    std::string name;
    bool average;
    std::vector<uint64_t> input, window, stride, before, after;

    [[nodiscard]] Expression of(const Expression& x) const {
        return average ? x.averagePool(window, stride, before, after) : x.maxPool(window, stride, before, after);
    }
    [[nodiscard]] bool overlaps() const {
        for (size_t a = 0; a < window.size(); ++a) {
            if (stride[a] < window[a]) return true;
        }
        return false;
    }
    // An average whose windows tile the input, or have the whole of an axis: a mean over each.
    [[nodiscard]] bool tiles() const {
        const std::vector<uint64_t> out = outputDims();
        for (size_t a = 0; a < window.size(); ++a) {
            const bool whole = out[a + 1] == 1 && window[a] - before[a] >= input[a + 1];
            if (!whole && (before[a] != 0 || stride[a] != window[a] || out[a + 1] * window[a] != input[a + 1])) return false;
        }
        return average && countOf(window) > 1;  // windows of one position are a copy, the kernels'
    }
    [[nodiscard]] std::string forwardStage() const { return tiles() ? "Reduction" : "Pooling"; }
    [[nodiscard]] std::string backwardStage() const { return tiles() ? "FusedKernel" : "Pooling"; }
    [[nodiscard]] std::vector<uint64_t> outputDims() const {
        std::vector<uint64_t> out = input;
        for (size_t a = 0; a < window.size(); ++a)
            out[a + 1] = (input[a + 1] + before[a] + after[a] - window[a]) / stride[a] + 1;
        return out;
    }
};

const std::vector<Pool>& pools() {
    static const std::vector<Pool> all = {
        {"max 3x3 /2 pad 1 (overlapping)", false, {2, 9, 8, 16}, {3, 3}, {2, 2}, {1, 1}, {1, 1}},
        {"max 2x2 /2 (apart)", false, {2, 8, 6, 16}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"max 3x3 /1 pad 1, 5 channels", false, {3, 6, 5, 5}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"max 2x2 /3 (gaps)", false, {2, 8, 7, 8}, {2, 2}, {3, 3}, {0, 0}, {0, 0}},
        {"max 3x3 /2, padded after only", false, {2, 8, 8, 16}, {3, 3}, {2, 2}, {0, 0}, {1, 1}},
        {"avg 2x2 /2 (apart)", true, {2, 8, 6, 16}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"avg 3x3 /1 pad 1 (overlapping)", true, {2, 6, 5, 16}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"avg 7x7 global", true, {2, 7, 7, 32}, {7, 7}, {7, 7}, {0, 0}, {0, 0}},
        {"avg 7x7 global at stride 1, 5 channels", true, {3, 7, 7, 5}, {7, 7}, {1, 1}, {0, 0}, {0, 0}},
        {"avg of the whole 5x4, padded", true, {2, 5, 4, 8}, {7, 6}, {1, 1}, {1, 1}, {1, 1}},
        {"avg 6x6 of 6x6, padded before (a position left out)", true, {2, 6, 6, 8}, {6, 6}, {6, 6}, {1, 1}, {0, 0}},
        {"avg 2x2 /2, a row left over", true, {2, 7, 6, 8}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"avg 1x3 /1,3 (one axis)", true, {2, 5, 9, 8}, {1, 3}, {1, 3}, {0, 0}, {0, 0}},
        {"avg 1x1 (a copy)", true, {2, 5, 4, 8}, {1, 1}, {1, 1}, {0, 0}, {0, 0}},
        {"avg 2 /2, rank 1", true, {2, 18, 16}, {2}, {2}, {0}, {0}},
        {"avg 1x2x2 /1,2,2, rank 3", true, {2, 3, 4, 6, 8}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {0, 0, 0}},
        {"avg 2x2x2 /2, rank 3", true, {2, 4, 6, 6, 8}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0}},
        {"max 3 /2 pad 1, rank 1", false, {2, 17, 16}, {3}, {2}, {1}, {1}},
        {"max 2 /2, rank 1", false, {2, 18, 16}, {2}, {2}, {0}, {0}},
        {"avg 4 /2 pad 1 before, 2 after, rank 1", true, {2, 13, 8}, {4}, {2}, {1}, {2}},
        {"max 3x3x3 /2 pad 1, rank 3", false, {2, 5, 7, 6, 8}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
        {"max 2x2x2 /2, rank 3", false, {2, 4, 6, 6, 8}, {2, 2, 2}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0}},
        {"avg 3x3x3 /1 pad 1, rank 3", true, {2, 4, 5, 5, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
        {"max 16x17 /1 (272 positions: places in words)", false, {1, 20, 21, 16}, {16, 17}, {1, 1}, {0, 0}, {0, 0}},
    };
    return all;
}

// y of x, and dx of dy with a tied maximum's gradient going to the first in row order, in double precision.
struct Reference {
    std::vector<double> y, dx;
};
Reference referenceOf(const Pool& pool, const std::vector<float>& x, const std::vector<float>& dy) {
    const size_t rank = pool.window.size();
    const std::vector<uint64_t> out_dims = pool.outputDims();
    // Three spatial axes, the ones the pooling does not have 1 long.
    int64_t in[3] = {1, 1, 1}, out[3] = {1, 1, 1}, window[3] = {1, 1, 1}, stride[3] = {1, 1, 1}, pad[3] = {0, 0, 0};
    for (size_t a = 0; a < rank; ++a) {
        const size_t to = 3 - rank + a;
        in[to] = static_cast<int64_t>(pool.input[a + 1]);
        out[to] = static_cast<int64_t>(out_dims[a + 1]);
        window[to] = static_cast<int64_t>(pool.window[a]);
        stride[to] = static_cast<int64_t>(pool.stride[a]);
        pad[to] = static_cast<int64_t>(pool.before[a]);
    }
    const int64_t N = static_cast<int64_t>(pool.input.front()), C = static_cast<int64_t>(pool.input.back());
    Reference reference;
    reference.y.resize(countOf(out_dims));
    reference.dx.assign(x.size(), 0.0);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t o0 = 0; o0 < out[0]; ++o0) {
            for (int64_t o1 = 0; o1 < out[1]; ++o1) {
                for (int64_t o2 = 0; o2 < out[2]; ++o2) {
                    for (int64_t c = 0; c < C; ++c) {
                        std::vector<int64_t> inside;
                        for (int64_t p0 = 0; p0 < window[0]; ++p0) {
                            for (int64_t p1 = 0; p1 < window[1]; ++p1) {
                                for (int64_t p2 = 0; p2 < window[2]; ++p2) {
                                    const int64_t a0 = o0 * stride[0] - pad[0] + p0, a1 = o1 * stride[1] - pad[1] + p1, a2 = o2 * stride[2] - pad[2] + p2;
                                    if (a0 < 0 || a1 < 0 || a2 < 0 || a0 >= in[0] || a1 >= in[1] || a2 >= in[2]) continue;
                                    inside.push_back((((n * in[0] + a0) * in[1] + a1) * in[2] + a2) * C + c);
                                }
                            }
                        }
                        const int64_t o = (((n * out[0] + o0) * out[1] + o1) * out[2] + o2) * C + c;
                        if (pool.average) {
                            double sum = 0.0;
                            for (const int64_t i : inside) sum += x[i];
                            reference.y[o] = sum / static_cast<double>(inside.size());
                            for (const int64_t i : inside) reference.dx[i] += dy[o] / static_cast<double>(inside.size());
                        } else {
                            int64_t best = inside.front();
                            for (const int64_t i : inside) {
                                if (x[i] > x[best]) best = i;
                            }
                            reference.y[o] = x[best];
                            reference.dx[best] += dy[o];
                        }
                    }
                }
            }
        }
    }
    return reference;
}

// Within one of the type's last place of each value (a gradient is a sum of sixty-fourths, an average a quotient).
void expectNear(const std::vector<float>& got, const std::vector<double>& want, DataType dtype, const std::string& what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    const double tolerance = dtype == DataType::FP32 ? 1.0e-5 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0;
    uint64_t failures = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!(std::fabs(got[i] - want[i]) <= tolerance * std::fabs(want[i]) + 1.0e-6)) {
            if (failures++ < 4) ADD_FAILURE() << what << " at " << i << ": " << got[i] << " for " << want[i];
        }
    }
    EXPECT_EQ(failures, 0U) << what;
}

const Expression xInput(DataType dtype = DataType::FP32) { return Expression::input("x", dtype, dtype); }

}  // namespace

TEST(PoolingExpression, PlansAsItsOwnStage) {
    using Kind = PhysicalExecutionStage::Kind;
    EXPECT_TRUE(isExpressionCompilerStageBoundaryOp(ExprOp::POOL));
    EXPECT_TRUE(isExpressionCompilerStageBoundaryOp(ExprOp::POOL_BACKWARD));
    const Expression x = xInput();
    EXPECT_EQ(plannedKinds(x.maxPool({3, 3}, {2, 2}, {1, 1}, {1, 1})), std::vector<Kind>{Kind::Pooling});
    EXPECT_EQ(plannedKinds(x.averagePool({2}, {2})), std::vector<Kind>{Kind::Pooling});
    // What makes its input and what reads its output are stages of their own around it.
    EXPECT_EQ(plannedKinds((x * Expression(2.0)).maxPool({2, 2}, {2, 2}) + Expression(1.0)),
              (std::vector<Kind>{Kind::FusedKernel, Kind::Pooling, Kind::FusedKernel}));

    // Its gradient flows through its input; what locates a backward's maxima takes none and is no part of its dtype.
    EXPECT_EQ(exprOperandRole(ExprOp::POOL, LogicalDependencyKind::Lhs), ExprOperandRole::Value);
    EXPECT_EQ(exprOperandRole(ExprOp::POOL_BACKWARD, LogicalDependencyKind::Lhs), ExprOperandRole::Value);
    EXPECT_EQ(exprOperandRole(ExprOp::POOL_BACKWARD, LogicalDependencyKind::Alpha), ExprOperandRole::Index);
    EXPECT_FALSE(isDifferentiableOperandRole(ExprOperandRole::Index));
}

TEST(PoolingExpression, AnAverageOverWindowsThatTileItsInputIsPlannedAsAMeanAndItsGradientAsABroadcast) {
    using Kind = PhysicalExecutionStage::Kind;
    size_t tiling = 0;
    for (const Pool& pool : pools()) {
        SCOPED_TRACE(pool.name);
        const bool mean = pool.tiles();
        tiling += mean;
        for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
            PhysicalOutputs outputs = Expression::outputs({{"y", pool.of(xInput(dtype))}}).physicalOutputs();
            EXPECT_EQ(lowerToGeneralFormsForTest(outputs, {{"x", pool.input}}), mean);
            EXPECT_EQ(inferOutputDims(outputs, {{"x", pool.input}}).at(0), pool.outputDims());
            const PhysicalOutputs resolved = resolvedForPlanningTest(outputs);
            EXPECT_EQ(resolved.expr->nodes.at(resolved.outputs.at(0).node_idx).output_dtype, dtype);  // not a reduction's FP32
            const std::vector<PhysicalExecutionStage> forward = planStagesForTest(outputs);
            ASSERT_EQ(forward.size(), 1U);
            EXPECT_EQ(forward[0].kind, mean ? Kind::Reduction : Kind::Pooling);
        }
        const std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"x", pool.input}};
        const BackwardBuildResult backward = buildBackwardOutputsWithForwardValueRequirements(
            Expression::outputs({{"y", pool.of(xInput())}}).physicalOutputs(), {"x"}, std::string("dy"), dims);
        EXPECT_EQ(backward.forward_value_requirements.empty(), pool.average || !pool.overlaps());  // x is an input
        const std::vector<PhysicalExecutionStage> gradient = planStagesForTest(backward.outputs);
        ASSERT_EQ(gradient.size(), 1U);
        EXPECT_EQ(gradient[0].kind, mean ? Kind::FusedKernel : Kind::Pooling);
    }
    EXPECT_EQ(tiling, 8U);

    // One whose input is a view that is not dense stays a pooling: a reshape reads dense storage.
    PhysicalOutputs viewed = Expression::outputs({{"y", xInput().averagePool({2, 2}, {2, 2})}}).physicalOutputs();
    EXPECT_FALSE(lowerToGeneralFormsForTest(viewed, {{"x", {2, 8, 6, 16}}}, /*operands_are_dense=*/false));
}

TEST(PoolingExpression, HasTheDimsOfTheWindowsThatFit) {
    for (const Pool& pool : pools()) {
        SCOPED_TRACE(pool.name);
        const PhysicalOutputs outputs = Expression::outputs({{"y", pool.of(xInput())}}).physicalOutputs();
        const std::vector<std::vector<uint64_t>> dims = inferOutputDims(outputs, {{"x", pool.input}});
        ASSERT_EQ(dims.size(), 1U);
        EXPECT_EQ(dims[0], pool.outputDims());
    }
    const auto dimsOf = [](const Expression& y, const std::vector<uint64_t>& input) {
        return inferOutputDims(Expression::outputs({{"y", y}}).physicalOutputs(), {{"x", input}}).at(0);
    };
    // ResNet's stem, and a padding after that only adds an output.
    EXPECT_EQ(dimsOf(xInput().maxPool({3, 3}, {2, 2}, {1, 1}, {1, 1}), {32, 112, 112, 64}), (std::vector<uint64_t>{32, 56, 56, 64}));
    EXPECT_EQ(dimsOf(xInput().maxPool({2, 2}, {2, 2}), {4, 7, 7, 8}), (std::vector<uint64_t>{4, 3, 3, 8}));
    EXPECT_EQ(dimsOf(xInput().maxPool({2, 2}, {2, 2}, {0, 0}, {1, 1}), {4, 7, 7, 8}), (std::vector<uint64_t>{4, 4, 4, 8}));
    // An input of another rank than the windows', a window larger than its padded input, and a window of padding only.
    EXPECT_THROW((void)dimsOf(xInput().maxPool({2, 2}, {2, 2}), {4, 8, 8}), std::runtime_error);
    EXPECT_THROW((void)dimsOf(xInput().maxPool({2, 2}, {2, 2}), {4, 8, 8, 8, 8}), std::runtime_error);
    EXPECT_THROW((void)dimsOf(xInput().maxPool({9, 9}, {1, 1}), {4, 8, 8, 8}), std::runtime_error);
    EXPECT_THROW((void)dimsOf(xInput().maxPool({2, 2}, {2, 2}, {0, 0}, {3, 3}), {4, 8, 8, 8}), std::runtime_error);
}

TEST(PoolingExpression, RefusesWindowsThatAreNotWellFormed) {
    const Expression x = xInput();
    EXPECT_THROW((void)x.maxPool({}, {}), std::invalid_argument);
    EXPECT_THROW((void)x.maxPool({2, 2, 2, 2}, {2, 2, 2, 2}), std::invalid_argument);
    EXPECT_THROW((void)x.maxPool({2, 2}, {2}), std::invalid_argument);
    EXPECT_THROW((void)x.maxPool({2, 2}, {2, 2}, {0}, {0, 0}), std::invalid_argument);
    EXPECT_THROW((void)x.averagePool({2, 0}, {2, 2}), std::invalid_argument);
    EXPECT_THROW((void)x.averagePool({2, 2}, {0, 2}), std::invalid_argument);
    // A padding before as long as its window: a window of padding only.
    EXPECT_THROW((void)x.maxPool({2, 2}, {2, 2}, {2, 0}), std::invalid_argument);
    EXPECT_NO_THROW((void)x.maxPool({2, 2}, {2, 2}, {1, 1}));
}

TEST(PoolingExpression, RoundTripsThroughJsonAndItsWindowsArePartOfItsCanonicalForm) {
    const Expression x = xInput();
    const Expression y = x.maxPool({3, 3}, {2, 2}, {1, 1}, {1, 0});
    for (const Expression& each : {y, x.averagePool({2}, {2}), x.maxPool({3, 3, 3}, {1, 2, 2}, {1, 1, 1}, {1, 1, 1})}) {
        const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"y", each}}));
        const ExpressionDefinition loaded = ExpressionDefinition::deserialize(definition.architectureJson());
        EXPECT_EQ(loaded.architectureJson(), definition.architectureJson());
        EXPECT_EQ(canonicalize(loaded.outputs), canonicalize(definition.outputs));
    }
    const auto canonical = [](const Expression& each) { return canonicalize(Expression::outputs({{"y", each}}).physicalOutputs()); };
    EXPECT_EQ(canonical(x.maxPool({3, 3}, {2, 2}, {1, 1}, {1, 0})), canonical(y));
    EXPECT_NE(canonical(x.averagePool({3, 3}, {2, 2}, {1, 1}, {1, 0})), canonical(y));
    EXPECT_NE(canonical(x.maxPool({3, 2}, {2, 2}, {1, 1}, {1, 0})), canonical(y));
    EXPECT_NE(canonical(x.maxPool({3, 3}, {2, 1}, {1, 1}, {1, 0})), canonical(y));
    EXPECT_NE(canonical(x.maxPool({3, 3}, {2, 2}, {0, 1}, {1, 0})), canonical(y));
    EXPECT_NE(canonical(x.maxPool({3, 3}, {2, 2}, {1, 1}, {1, 1})), canonical(y));
}

TEST(PoolingExpression, OnlyAMaximumOverOverlappingWindowsKeepsPlaces) {
    const auto node = [](const Expression& y) {
        const PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();
        return outputs.expr->nodes.at(outputs.outputs.at(0).node_idx);
    };
    const Expression x = xInput();
    EXPECT_TRUE(poolKeepsPlaces(node(x.maxPool({3, 3}, {2, 2}, {1, 1}, {1, 1}))));
    EXPECT_TRUE(poolKeepsPlaces(node(x.maxPool({2, 3}, {2, 2}))));
    EXPECT_FALSE(poolKeepsPlaces(node(x.maxPool({2, 2}, {2, 2}))));
    EXPECT_FALSE(poolKeepsPlaces(node(x.maxPool({2, 2}, {3, 3}))));
    EXPECT_FALSE(poolKeepsPlaces(node(x.averagePool({3, 3}, {1, 1}, {1, 1}, {1, 1}))));
    // A byte a place up to 255 positions in a window, a word past that.
    EXPECT_EQ(poolPlacesDType(node(x.maxPool({15, 17}, {1, 1}))), DataType::UINT8);
    EXPECT_EQ(poolPlacesDType(node(x.maxPool({16, 16}, {1, 1}))), DataType::UINT32);
    EXPECT_EQ(poolPlacesDType(node(x.maxPool({7, 7, 7}, {1, 1, 1}))), DataType::UINT32);
    // A caller does not say so: the forward is compiled to keep them when its backward asks.
    EXPECT_FALSE(node(x.maxPool({3, 3}, {2, 2})).pool_keeps_places);
    EXPECT_EQ(node(x.maxPool({3, 3}, {2, 2})).pool_places_node, UINT32_MAX);
}

TEST(PoolingExpression, ForwardAndBackwardMatchTheReference) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    std::mt19937 rng(20261225);
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        for (const Pool& pool : pools()) {
            SCOPED_TRACE(pool.name + " " + TensorDescriptor::getElementTypeName(dtype));
            const std::vector<uint64_t> output_dims = pool.outputDims();
            const std::vector<float> x = randomValues(countOf(pool.input), rng, 8), dy = randomValues(countOf(output_dims), rng);
            const Reference reference = referenceOf(pool, x, dy);
            FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", pool.of(xInput(dtype))}}).physicalOutputs(), 0);
            const std::unordered_map<std::string, Tensor> forward_inputs = {{"x", toGpu(dtype, pool.input, x, stream)}};

            // The plain forward: one stage, which keeps nothing.
            StampedExecutionPlan inference = forward.stamp(forward_inputs, stream);
            EXPECT_EQ(inference.stageKindNames(), std::vector<std::string>{pool.forwardStage()});
            EXPECT_TRUE(inference.retainedForwardPreactivationValues().empty());
            inference.run();
            stream.synchronize();
            const Tensor y = inference.output("y");
            EXPECT_EQ(y.getDimensions(), output_dims);
            EXPECT_EQ(y.getDataType(), dtype);
            const std::vector<float> y_inference = fromGpu(y, stream);
            expectNear(y_inference, reference.y, dtype, "y");

            // The backward: linked to its forward exactly where that keeps the places for it.
            const bool keeps = !pool.average && pool.overlaps();
            FusedEquation backward = forward.compileBackward({"x"}, "dy");
            EXPECT_EQ(backward.requiresForwardExecutionForBackward(), keeps);
            std::unordered_map<std::string, Tensor> inputs = forward_inputs;
            inputs.emplace("dy", toGpu(dtype, output_dims, dy, stream));
            std::optional<StampedExecutionPlan> training;
            std::optional<StampedExecutionPlan> plan;
            if (keeps) {
                EXPECT_THROW((void)backward.stamp(inputs, stream), std::runtime_error);
                std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(inputs, stream);
                training.emplace(std::move(pair.first));
                plan.emplace(std::move(pair.second));
                EXPECT_EQ(training->stageKindNames(), std::vector<std::string>{"Pooling"});
                EXPECT_TRUE(training->retainedForwardValues().empty());
                // The places: in y's dims, a tensor that is not y; bytes, or words where a window has more than 255 positions.
                ASSERT_EQ(training->retainedForwardPreactivationValues().size(), 1U);
                const Tensor kept = training->retainedForwardPreactivationValues().begin()->second;
                EXPECT_EQ(kept.getDataType(), countOf(pool.window) <= 255 ? DataType::UINT8 : DataType::UINT32);
                EXPECT_EQ(kept.getDimensions(), output_dims);
                training->run();
                stream.synchronize();
                // y: the plain forward's, value for value.
                EXPECT_EQ(fromGpu(training->output("y"), stream), y_inference);
            } else {
                plan.emplace(backward.stamp(inputs, stream));
            }
            EXPECT_EQ(plan->stageKindNames(), std::vector<std::string>{pool.backwardStage()});
            plan->run();
            stream.synchronize();
            const Tensor dx = plan->output("x_grad");
            EXPECT_EQ(dx.getDimensions(), pool.input);
            EXPECT_EQ(dx.getDataType(), dtype);
            expectNear(fromGpu(dx, stream), reference.dx, dtype, "dx");

            if (keeps) {
                // Another batch through the same pair: the places follow the new x.
                const std::vector<float> x2 = randomValues(countOf(pool.input), rng, 8);
                inputs.at("x").copyFromAsync(toGpu(dtype, pool.input, x2, stream), stream);
                training->run();
                plan->run();
                stream.synchronize();
                const Reference again = referenceOf(pool, x2, dy);
                expectNear(fromGpu(training->output("y"), stream), again.y, dtype, "y of the next batch");
                expectNear(fromGpu(plan->output("x_grad"), stream), again.dx, dtype, "dx of the next batch");
            }
        }
    }
}

TEST(PoolingExpression, AComputedInputAndAResultThatIsReadOnMatchTheReference) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    std::mt19937 rng(77);
    // y = 2 pool(1.5 x): the pooling's input is a fused stage's value and its result another's operand. The gradient is
    // 1.5 poolBackward(2 dy), the maxima located in 1.5 x.
    for (const Pool& pool : {pools()[0], pools()[1], pools()[5], pools()[6]}) {
        SCOPED_TRACE(pool.name);
        const std::vector<uint64_t> output_dims = pool.outputDims();
        const std::vector<float> x = randomValues(countOf(pool.input), rng, 8), dy = randomValues(countOf(output_dims), rng);
        std::vector<float> dy2 = dy;
        for (float& value : dy2) value *= 2.0F;
        Reference reference = referenceOf(pool, x, dy2);
        for (double& value : reference.y) value *= 1.5 * 2.0;  // pooling a scaled input scales its result: both kinds
        for (double& value : reference.dx) value *= 1.5;
        // The reference pooled x with gradient 2 dy: its y is pool(x), so scale by 1.5 and by 2.
        const Expression y = pool.of(xInput() * Expression(1.5)) * Expression(2.0);
        FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x"}, "dy");
        std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(DataType::FP32, pool.input, x, stream)},
                                                          {"dy", toGpu(DataType::FP32, output_dims, dy, stream)}};
        const bool keeps = !pool.average && pool.overlaps();
        EXPECT_EQ(backward.requiresForwardExecutionForBackward(), keeps);
        std::optional<StampedExecutionPlan> training, plan;
        if (keeps) {
            std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(inputs, stream);
            training.emplace(std::move(pair.first));
            plan.emplace(std::move(pair.second));
            ASSERT_EQ(training->retainedForwardPreactivationValues().size(), 1U);
        } else {
            training.emplace(forward.stamp({{"x", inputs.at("x")}}, stream));
            plan.emplace(backward.stamp(inputs, stream));
        }
        EXPECT_EQ(countNamed(training->stageKindNames(), "Pooling"), pool.tiles() ? 0U : 1U);
        EXPECT_EQ(countNamed(plan->stageKindNames(), "Pooling"), pool.tiles() ? 0U : 1U);
        training->run();
        plan->run();
        stream.synchronize();
        expectNear(fromGpu(training->output("y"), stream), reference.y, DataType::FP32, "y");
        expectNear(fromGpu(plan->output("x_grad"), stream), reference.dx, DataType::FP32, "dx");
    }
}

TEST(PoolingExpression, ItsResultTakesTheDTypeItIsGiven) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    std::mt19937 rng(5);
    const Pool& pool = pools()[0];
    const std::vector<float> x = randomValues(countOf(pool.input), rng, 8);
    const Reference reference = referenceOf(pool, x, std::vector<float>(countOf(pool.outputDims()), 0.0F));
    for (const auto& [in_dtype, out_dtype] : std::vector<std::pair<DataType, DataType>>{
             {DataType::BF16, DataType::FP32}, {DataType::FP32, DataType::BF16}, {DataType::FP16, DataType::BF16}}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(in_dtype) + " to " + TensorDescriptor::getElementTypeName(out_dtype));
        FusedEquation forward =
            FusedEquation::compile(Expression::outputs({{"y", pool.of(xInput(in_dtype)).withOutputDType(out_dtype)}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = forward.stamp({{"x", toGpu(in_dtype, pool.input, x, stream)}}, stream);
        EXPECT_EQ(plan.stageKindNames(), std::vector<std::string>{"Pooling"});
        plan.run();
        stream.synchronize();
        EXPECT_EQ(plan.output("y").getDataType(), out_dtype);
        expectNear(fromGpu(plan.output("y"), stream), reference.y, out_dtype, "y");
    }
    // Types its kernels do not hold are refused when the stage is compiled.
    EXPECT_THROW((void)FusedEquation::compile(Expression::outputs({{"y", pool.of(xInput(DataType::INT32))}}).physicalOutputs(), 0)
                     .stamp({{"x", Tensor(gpuPlacement, TensorDescriptor(DataType::INT32, pool.input))}}, stream),
                 std::runtime_error);
}

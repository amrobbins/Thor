#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/NewtonSchulzOrthogonalization.h"

#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

const ExprNode& outputNode(const PhysicalOutputs& outputs) {
    if (!outputs.expr) {
        throw std::runtime_error("test output graph is null");
    }
    if (outputs.outputs.size() != 1) {
        throw std::runtime_error("test expected exactly one output");
    }
    return outputs.expr->nodes.at(outputs.outputs[0].node_idx);
}

#define REQUIRE_CUDA_DEVICE()                                                                     \
    do {                                                                                          \
        int cuda_device_count_for_test = 0;                                                       \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test); \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {             \
            GTEST_SKIP() << "CUDA device is required for Expression numerical execution tests.";  \
        }                                                                                         \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t tensorNumel(const Tensor& tensor) {
    uint64_t n = 1;
    for (uint64_t d : tensor.getDimensions()) {
        n *= d;
    }
    return n;
}

Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    if (tensorNumel(cpu) != values.size()) {
        throw std::runtime_error("makeGpuTensor value count mismatch.");
    }

    auto* ptr = static_cast<float*>(cpu.getMemPtr());
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

Tensor makeGpuUint32Tensor(const std::vector<uint64_t>& dims, const std::vector<uint32_t>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::UINT32, dims));
    if (tensorNumel(cpu) != values.size()) {
        throw std::runtime_error("makeGpuUint32Tensor value count mismatch.");
    }

    auto* ptr = static_cast<uint32_t*>(cpu.getMemPtr());
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::UINT32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

Tensor makeGpuUint64Tensor(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::UINT64, dims));
    if (tensorNumel(cpu) != values.size()) {
        throw std::runtime_error("makeGpuUint64Tensor value count mismatch.");
    }

    auto* ptr = static_cast<uint64_t*>(cpu.getMemPtr());
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::UINT64, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> copyToCpuValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();

    std::vector<float> values(tensorNumel(cpu));
    const auto* ptr = static_cast<const float*>(cpu.getMemPtr());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = ptr[i];
    }
    return values;
}

void expectNear(const std::vector<float>& actual, const std::vector<float>& expected, float atol = 1.0e-5f) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], atol) << "index " << i;
    }
}

template <typename Fn>
std::vector<float> mapFloatValues(const std::vector<float>& values, Fn&& fn) {
    std::vector<float> expected;
    expected.reserve(values.size());
    for (float value : values) {
        expected.push_back(static_cast<float>(fn(static_cast<double>(value))));
    }
    return expected;
}

Tensor runExpressionOutput(const Outputs& expression_outputs,
                           const std::unordered_map<std::string, Tensor>& inputs,
                           const std::string& output_name,
                           Stream& stream) {
    FusedEquation eq = FusedEquation::compile(expression_outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = eq.stamp(inputs, stream);
    plan.run();
    return plan.output(output_name);
}

std::unordered_map<std::string, std::vector<float>> runBackwardValues(const Outputs& forward_outputs,
                                                                      const std::unordered_map<std::string, Tensor>& inputs,
                                                                      const std::vector<std::string>& wrt_names,
                                                                      const std::string& upstream_input_name,
                                                                      Stream& stream) {
    FusedEquation forward = FusedEquation::compile(forward_outputs.physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward(wrt_names, upstream_input_name);

    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(inputs, stream);
    forward_plan.run();
    backward_plan.run();

    std::unordered_map<std::string, std::vector<float>> gradients;
    for (const std::string& wrt_name : wrt_names) {
        const std::string grad_name = wrt_name + "_grad";
        gradients.emplace(grad_name, copyToCpuValues(backward_plan.output(grad_name), stream));
    }
    return gradients;
}

template <typename DerivativeFn>
std::vector<float> expectedElementwiseGradient(const std::vector<float>& values,
                                               const std::vector<float>& upstream,
                                               DerivativeFn&& derivative_fn) {
    if (values.size() != upstream.size()) {
        throw std::runtime_error("expectedElementwiseGradient value count mismatch.");
    }

    std::vector<float> expected;
    expected.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        expected.push_back(static_cast<float>(static_cast<double>(upstream[i]) * derivative_fn(static_cast<double>(values[i]))));
    }
    return expected;
}

std::vector<float> scaleDerivatives(const std::vector<float>& derivative_values, const std::vector<float>& upstream) {
    if (derivative_values.size() != upstream.size()) {
        throw std::runtime_error("scaleDerivatives value count mismatch.");
    }

    std::vector<float> expected;
    expected.reserve(derivative_values.size());
    for (size_t i = 0; i < derivative_values.size(); ++i) {
        expected.push_back(derivative_values[i] * upstream[i]);
    }
    return expected;
}

void expectUnaryBackwardValues(const std::string& case_name,
                               const std::vector<float>& values,
                               const std::vector<float>& upstream,
                               const std::function<Expression(const Expression&)>& expression_fn,
                               const std::vector<float>& expected_grad,
                               float atol,
                               Stream& stream) {
    SCOPED_TRACE(case_name);
    Tensor x = makeGpuTensor({static_cast<uint64_t>(values.size())}, values, stream);
    Tensor dy = makeGpuTensor({static_cast<uint64_t>(upstream.size())}, upstream, stream);

    auto forward_outputs = Expression::outputs({{"y", expression_fn(Expression::input("x"))}});
    auto gradients = runBackwardValues(forward_outputs, {{"x", x}, {"dy", dy}}, {"x"}, "dy", stream);

    expectNear(gradients.at("x_grad"), expected_grad, atol);
}

}  // namespace

TEST(ExpressionConvenienceOps, ReluLowersToMaxWithZero) {
    auto x = Expression::input("x");

    auto outputs = Expression::outputs({{"y", x.relu()}}).physicalOutputs();

    const ExprNode& maxNode = outputNode(outputs);
    ASSERT_EQ(maxNode.op, ExprOp::MAX);
    ASSERT_NE(maxNode.lhs, UINT32_MAX);
    ASSERT_NE(maxNode.rhs, UINT32_MAX);
    EXPECT_EQ(outputs.expr->nodes.at(maxNode.lhs).op, ExprOp::INPUT);

    const ExprNode& zeroNode = outputs.expr->nodes.at(maxNode.rhs);
    ASSERT_EQ(zeroNode.op, ExprOp::SCALAR_FP);
    EXPECT_DOUBLE_EQ(zeroNode.scalar_fp, 0.0);
}

TEST(ExpressionConvenienceOps, ReluBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::vector<float> values = {-2.0f, -0.5f, 0.25f, 3.0f};
    const std::vector<float> upstream = {1.5f, -2.0f, 0.75f, -0.25f};
    const std::vector<float> expected = {0.0f, 0.0f, 0.75f, -0.25f};

    expectUnaryBackwardValues(
        "relu", values, upstream, [](const Expression& x) { return x.relu(); }, expected, 1.0e-6f, stream);
}

// A training min / max keeps its winners: the backward reads the forward reduction's indices (no second reduction of
// the input) and writes the gradient in one pass. The forward's values are the value reduction's; the lowest index
// takes a tie's gradient.
TEST(ExpressionConvenienceOps, ReduceMaxBackwardReadsTheForwardsWinners) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {1.0f, 5.0f, 5.0f, -2.0f,   // a tie: index 1 wins
                                       -3.0f, -1.0f, -7.0f, -1.5f,
                                       0.5f, 0.25f, 0.125f, 4.0f};
    Tensor x = makeGpuTensor({3, 4}, values, stream);
    Tensor dy = makeGpuTensor({3}, {2.0f, -3.0f, 0.5f}, stream);
    const Outputs forward_outputs = Expression::outputs({{"y", Expression::input("x").reduce_max({1}, {1})}});

    const std::vector<float> standalone = copyToCpuValues(runExpressionOutput(forward_outputs, {{"x", x}}, "y", stream), stream);
    expectNear(standalone, {5.0f, -1.0f, 4.0f}, 0.0f);

    FusedEquation forward = FusedEquation::compile(forward_outputs.physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");
    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
    EXPECT_EQ(backward_plan.reduceMinMaxBackwardRoutes(), (std::vector<std::pair<bool, bool>>{{true, true}}));
    forward_plan.run();
    backward_plan.run();
    expectNear(copyToCpuValues(forward_plan.output("y"), stream), standalone, 0.0f);
    expectNear(copyToCpuValues(backward_plan.output("x_grad"), stream),
               {0.0f, 2.0f, 0.0f, 0.0f, 0.0f, -3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f},
               0.0f);

    // A second batch through the same plans: the winners follow the input.
    Tensor next = makeGpuTensor({3, 4}, {9.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f}, stream);
    x.copyFromAsync(next, stream);
    forward_plan.run();
    backward_plan.run();
    expectNear(copyToCpuValues(forward_plan.output("y"), stream), {9.0f, 8.0f, 0.0f}, 0.0f);
    expectNear(copyToCpuValues(backward_plan.output("x_grad"), stream),
               {2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -3.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f},
               0.0f);
}

// The min of a computed value over the leading axis, and a reduction over two separate axes (linked, but zeroed then
// scattered: its reduced axes are not one run).
TEST(ExpressionConvenienceOps, ReduceMinBackwardOfAComputedValueAndTwoAxisRuns) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    {
        Tensor x = makeGpuTensor({2, 3}, {1.0f, -4.0f, 2.0f, -1.0f, 3.0f, 2.0f}, stream);
        Tensor dy = makeGpuTensor({3}, {1.0f, 10.0f, 100.0f}, stream);
        const Outputs forward_outputs =
            Expression::outputs({{"y", (Expression::input("x") * Expression::constantScalar(2.0)).reduce_min({0}, {0})}});
        FusedEquation forward = FusedEquation::compile(forward_outputs.physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x"}, "dy");
        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
        const std::vector<std::pair<bool, bool>> routes = backward_plan.reduceMinMaxBackwardRoutes();
        ASSERT_EQ(routes.size(), 1u);
        EXPECT_TRUE(routes[0].first) << "the backward should read the winners of the forward's reduction of 2x";
        EXPECT_TRUE(routes[0].second);
        forward_plan.run();
        backward_plan.run();
        expectNear(copyToCpuValues(forward_plan.output("y"), stream), {-2.0f, -8.0f, 4.0f}, 0.0f);
        // Column winners: row 1, row 0, row 0 (a tie at 4: the lowest index); the gradient passes through the factor 2.
        expectNear(copyToCpuValues(backward_plan.output("x_grad"), stream), {0.0f, 20.0f, 200.0f, 2.0f, 0.0f, 0.0f}, 0.0f);
    }
    {
        std::vector<float> values(2 * 3 * 2);
        for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>((i * 5) % 12);  // 0 5 10 3 8 1 6 11 4 9 2 7
        Tensor x = makeGpuTensor({2, 3, 2}, values, stream);
        Tensor dy = makeGpuTensor({3}, {1.0f, 2.0f, 3.0f}, stream);
        const Outputs forward_outputs = Expression::outputs({{"y", Expression::input("x").reduce_max({0, 2}, {0, 2})}});
        FusedEquation forward = FusedEquation::compile(forward_outputs.physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x"}, "dy");
        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
        EXPECT_EQ(backward_plan.reduceMinMaxBackwardRoutes(), (std::vector<std::pair<bool, bool>>{{true, false}}));
        forward_plan.run();
        backward_plan.run();
        // x[a][b][c] = values[a * 6 + b * 2 + c]; per b over (a, c): b0 {0, 5, 6, 11}, b1 {10, 3, 4, 9}, b2 {8, 1, 2, 7}.
        expectNear(copyToCpuValues(forward_plan.output("y"), stream), {11.0f, 10.0f, 8.0f}, 0.0f);
        std::vector<float> expected(12, 0.0f);
        expected[7] = 1.0f;
        expected[2] = 2.0f;
        expected[4] = 3.0f;
        expectNear(copyToCpuValues(backward_plan.output("x_grad"), stream), expected, 0.0f);
    }
}

TEST(ExpressionConvenienceOps, ClampWithScalarBoundsLowersToMaxThenMin) {
    auto x = Expression::input("x");

    auto outputs = Expression::outputs({{"y", x.clamp(-1.0, 2.0)}}).physicalOutputs();

    const ExprNode& minNode = outputNode(outputs);
    ASSERT_EQ(minNode.op, ExprOp::MIN);
    ASSERT_NE(minNode.lhs, UINT32_MAX);
    ASSERT_NE(minNode.rhs, UINT32_MAX);

    const ExprNode& maxNode = outputs.expr->nodes.at(minNode.lhs);
    ASSERT_EQ(maxNode.op, ExprOp::MAX);
    ASSERT_NE(maxNode.lhs, UINT32_MAX);
    ASSERT_NE(maxNode.rhs, UINT32_MAX);
    EXPECT_EQ(outputs.expr->nodes.at(maxNode.lhs).op, ExprOp::INPUT);

    const ExprNode& lowerBoundNode = outputs.expr->nodes.at(maxNode.rhs);
    ASSERT_EQ(lowerBoundNode.op, ExprOp::SCALAR_FP);
    EXPECT_DOUBLE_EQ(lowerBoundNode.scalar_fp, -1.0);

    const ExprNode& upperBoundNode = outputs.expr->nodes.at(minNode.rhs);
    ASSERT_EQ(upperBoundNode.op, ExprOp::SCALAR_FP);
    EXPECT_DOUBLE_EQ(upperBoundNode.scalar_fp, 2.0);

    resolveOutputsDTypesInPlace(outputs, {DataType::FP32});
    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionConvenienceOps, ClampWithExpressionBoundsLowersToMaxThenMin) {
    auto x = Expression::input("x");
    auto lower = Expression::input("lower");
    auto upper = Expression::input("upper");

    auto outputs = Expression::outputs({{"y", Expression::clamp(x, lower, upper)}}).physicalOutputs();

    const ExprNode& minNode = outputNode(outputs);
    ASSERT_EQ(minNode.op, ExprOp::MIN);
    const ExprNode& maxNode = outputs.expr->nodes.at(minNode.lhs);
    EXPECT_EQ(maxNode.op, ExprOp::MAX);
    EXPECT_EQ(outputs.expr->nodes.at(maxNode.lhs).op, ExprOp::INPUT);
    EXPECT_EQ(outputs.expr->nodes.at(maxNode.rhs).op, ExprOp::INPUT);
    EXPECT_EQ(outputs.expr->nodes.at(minNode.rhs).op, ExprOp::INPUT);
}

TEST(ExpressionConvenienceOps, ClampRejectsReversedScalarBounds) {
    auto x = Expression::input("x");
    EXPECT_THROW((void)x.clamp(2.0, -1.0), std::invalid_argument);
    EXPECT_THROW((void)Expression::clamp(x, 2.0, -1.0), std::invalid_argument);
}

TEST(ExpressionConvenienceOps, DotProductLowersToMultiplyThenReduceSum) {
    auto a = Expression::input("a");
    auto b = Expression::input("b");

    auto outputs = Expression::outputs({{"dot", Expression::dotProduct(a, b)}}).physicalOutputs();

    const ExprNode& reduceNode = outputNode(outputs);
    ASSERT_EQ(reduceNode.op, ExprOp::REDUCE_SUM);
    EXPECT_TRUE(reduceNode.reduction_axes.empty());
    ASSERT_EQ(reduceNode.squeeze_axes, std::vector<uint64_t>{UINT64_MAX});
    ASSERT_NE(reduceNode.lhs, UINT32_MAX);

    const ExprNode& mulNode = outputs.expr->nodes.at(reduceNode.lhs);
    EXPECT_EQ(mulNode.op, ExprOp::MUL);

    resolveOutputsDTypesInPlace(outputs, {DataType::FP32, DataType::FP32});
    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 2);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
    EXPECT_EQ(stages[1].kind, PhysicalExecutionStage::Kind::Reduction);
}

TEST(ExpressionConvenienceOps, OuterProductLowersToUnsqueezeThenMatmul) {
    auto a = Expression::input("a");
    auto b = Expression::input("b");

    auto outputs = Expression::outputs({{"outer", a.outerProduct(b)}}).physicalOutputs();

    const ExprNode& matmulNode = outputNode(outputs);
    ASSERT_EQ(matmulNode.op, ExprOp::MATMUL);
    ASSERT_NE(matmulNode.lhs, UINT32_MAX);
    ASSERT_NE(matmulNode.rhs, UINT32_MAX);

    const ExprNode& lhsUnsqueeze = outputs.expr->nodes.at(matmulNode.lhs);
    const ExprNode& rhsUnsqueeze = outputs.expr->nodes.at(matmulNode.rhs);
    ASSERT_EQ(lhsUnsqueeze.op, ExprOp::UNSQUEEZE);
    ASSERT_EQ(rhsUnsqueeze.op, ExprOp::UNSQUEEZE);
    EXPECT_EQ(lhsUnsqueeze.unsqueeze_axes, std::vector<uint64_t>{1});
    EXPECT_EQ(rhsUnsqueeze.unsqueeze_axes, std::vector<uint64_t>{0});
    EXPECT_FALSE(matmulNode.transpose_lhs);
    EXPECT_FALSE(matmulNode.transpose_rhs);
}

TEST(ExpressionConvenienceOps, ClampWithScalarBoundsProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({2, 3}, {-3.0f, -1.0f, 0.0f, 1.5f, 2.0f, 5.0f}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").clamp(-1.0, 2.0)}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), {-1.0f, -1.0f, 0.0f, 1.5f, 2.0f, 2.0f});
}

TEST(ExpressionConvenienceOps, ClampWithExpressionBoundsBroadcastsAndProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({2, 3}, {-3.0f, 0.5f, 4.0f, -0.5f, 2.0f, 8.0f}, stream);
    Tensor lower = makeGpuTensor({1, 3}, {-1.0f, 0.0f, 2.0f}, stream);
    Tensor upper = makeGpuTensor({1, 3}, {0.0f, 1.0f, 5.0f}, stream);

    auto expression_outputs = Expression::outputs({
        {"y", Expression::clamp(Expression::input("x"), Expression::input("lower"), Expression::input("upper"))},
    });
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}, {"lower", lower}, {"upper", upper}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), {-1.0f, 0.5f, 4.0f, -0.5f, 1.0f, 5.0f});
}

TEST(ExpressionConvenienceOps, ClampWithExpressionBoundsBroadcastsBackwardGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({2, 3}, {-2.0f, -0.5f, 3.0f, -0.25f, 2.5f, 0.5f}, stream);
    Tensor lower = makeGpuTensor({1, 3}, {-1.0f, -1.0f, -1.0f}, stream);
    Tensor upper = makeGpuTensor({1, 3}, {1.0f, 1.0f, 1.0f}, stream);
    Tensor dy = makeGpuTensor({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);

    auto forward_outputs = Expression::outputs({{
        "y",
        Expression::clamp(Expression::input("x"), Expression::input("lower"), Expression::input("upper")),
    }});
    auto gradients = runBackwardValues(
        forward_outputs, {{"x", x}, {"lower", lower}, {"upper", upper}, {"dy", dy}}, {"x", "lower", "upper"}, "dy", stream);

    expectNear(gradients.at("x_grad"), {0.0f, 2.0f, 0.0f, 4.0f, 0.0f, 6.0f});
    expectNear(gradients.at("lower_grad"), {1.0f, 0.0f, 0.0f});
    expectNear(gradients.at("upper_grad"), {0.0f, 5.0f, 3.0f});
}

TEST(ExpressionConvenienceOps, TakeAlongAxisLowersAsIndexAwareBinaryOp) {
    auto values = Expression::input("values");
    auto indices = Expression::input("indices");

    auto outputs = Expression::outputs({{"y", values.takeAlongAxis(indices, 1)}}).physicalOutputs();

    const ExprNode& takeNode = outputNode(outputs);
    ASSERT_EQ(takeNode.op, ExprOp::TAKE_ALONG_AXIS);
    EXPECT_EQ(takeNode.reduction_axes, (std::vector<uint64_t>{1}));
    ASSERT_NE(takeNode.lhs, UINT32_MAX);
    ASSERT_NE(takeNode.rhs, UINT32_MAX);
    EXPECT_EQ(outputs.expr->nodes.at(takeNode.lhs).op, ExprOp::INPUT);
    EXPECT_EQ(outputs.expr->nodes.at(takeNode.rhs).op, ExprOp::INPUT);

    resolveOutputsDTypesInPlace(outputs, {DataType::FP32, DataType::UINT32});
    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionConvenienceOps, TakeAlongAxisRejectsNonIntegralIndices) {
    auto values = Expression::input("values");
    auto indices = Expression::input("indices");
    auto outputs = Expression::outputs({{"y", values.takeAlongAxis(indices)}}).physicalOutputs();

    EXPECT_THROW(resolveOutputsDTypesInPlace(outputs, {DataType::FP32, DataType::FP32}), std::runtime_error);
}

TEST(ExpressionConvenienceOps, TakeAlongAxisGathersAlongLastAxis) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuTensor({2, 4}, {10.0f, 11.0f, 12.0f, 13.0f, 20.0f, 21.0f, 22.0f, 23.0f}, stream);
    Tensor indices = makeGpuUint32Tensor({2, 3}, {3, 0, 2, 1, 1, 0}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("values").takeAlongAxis(Expression::input("indices"))}});
    Tensor y = runExpressionOutput(expression_outputs, {{"values", values}, {"indices", indices}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), {13.0f, 10.0f, 12.0f, 21.0f, 21.0f, 20.0f});
}

TEST(ExpressionConvenienceOps, TakeAlongAxisOutOfRangeIndicesProduceZero) {
    // An index at or past the gathered axis length reads nothing and produces 0, as an
    // out-of-vocabulary embedding row does. The fused consumer (x * 2 + 1) sees that 0.
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuTensor({2, 4}, {10.0f, 11.0f, 12.0f, 13.0f, 20.0f, 21.0f, 22.0f, 23.0f}, stream);
    Tensor indices = makeGpuUint32Tensor({2, 3}, {3, 4, 0, 0xFFFFFFFFu, 1, 7}, stream);

    auto gathered = Expression::input("values").takeAlongAxis(Expression::input("indices"));
    auto expression_outputs = Expression::outputs({{"y", gathered}, {"z", gathered * 2.0f + 1.0f}});
    Tensor y = runExpressionOutput(expression_outputs, {{"values", values}, {"indices", indices}}, "y", stream);
    Tensor z = runExpressionOutput(expression_outputs, {{"values", values}, {"indices", indices}}, "z", stream);

    expectNear(copyToCpuValues(y, stream), {13.0f, 0.0f, 10.0f, 0.0f, 21.0f, 0.0f});
    expectNear(copyToCpuValues(z, stream), {27.0f, 1.0f, 21.0f, 1.0f, 43.0f, 1.0f});
}

TEST(ExpressionConvenienceOps, TakeAlongAxisUint64IndicesAreBoundsCheckedAtFullWidth) {
    // 2^32 + 1 must not wrap to the in-range index 1 when the kernel uses 32-bit index math.
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuTensor({2, 4}, {10.0f, 11.0f, 12.0f, 13.0f, 20.0f, 21.0f, 22.0f, 23.0f}, stream);
    Tensor indices = makeGpuUint64Tensor({2, 3}, {(1ULL << 32) + 1ULL, 1ULL, 3ULL, 1ULL << 63, 0ULL, 4ULL}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("values").takeAlongAxis(Expression::input("indices"))}});
    Tensor y = runExpressionOutput(expression_outputs, {{"values", values}, {"indices", indices}}, "y", stream);

    expectNear(copyToCpuValues(y, stream), {0.0f, 11.0f, 13.0f, 0.0f, 20.0f, 0.0f});
}

TEST(ExpressionConvenienceOps, TakeAlongAxisGathersAlongLeadingAxis) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor values = makeGpuTensor({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);
    Tensor indices = makeGpuUint32Tensor({2, 2}, {2, 0, 0, 1}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("values").takeAlongAxis(Expression::input("indices"), 0)}});
    Tensor y = runExpressionOutput(expression_outputs, {{"values", values}, {"indices", indices}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 2}));
    expectNear(copyToCpuValues(y, stream), {5.0f, 2.0f, 1.0f, 4.0f});
}

TEST(ExpressionConvenienceOps, DotProductProducesExpectedScalarValue) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({4}, {1.0f, 2.0f, -3.0f, 0.5f}, stream);
    Tensor b = makeGpuTensor({4}, {4.0f, -5.0f, 6.0f, 8.0f}, stream);

    auto expression_outputs = Expression::outputs({{"dot", Expression::dotProduct(Expression::input("a"), Expression::input("b"))}});
    Tensor dot = runExpressionOutput(expression_outputs, {{"a", a}, {"b", b}}, "dot", stream);

    EXPECT_EQ(dot.getDimensions(), (std::vector<uint64_t>{1}));
    expectNear(copyToCpuValues(dot, stream), {-20.0f});
}

TEST(ExpressionConvenienceOps, DotProductBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({4}, {1.0f, 2.0f, -3.0f, 0.5f}, stream);
    Tensor b = makeGpuTensor({4}, {4.0f, -5.0f, 6.0f, 8.0f}, stream);
    Tensor dy = makeGpuTensor({1}, {2.5f}, stream);

    auto forward_outputs = Expression::outputs({{"dot", Expression::dotProduct(Expression::input("a"), Expression::input("b"))}});
    auto gradients = runBackwardValues(forward_outputs, {{"a", a}, {"b", b}, {"dy", dy}}, {"a", "b"}, "dy", stream);

    expectNear(gradients.at("a_grad"), {10.0f, -12.5f, 15.0f, 20.0f});
    expectNear(gradients.at("b_grad"), {2.5f, 5.0f, -7.5f, 1.25f});
}

TEST(ExpressionConvenienceOps, OuterProductProducesExpectedMatrixValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({3}, {1.0f, -3.0f, 0.5f}, stream);
    Tensor b = makeGpuTensor({2}, {4.0f, -2.0f}, stream);

    auto expression_outputs = Expression::outputs({{"outer", Expression::input("a").outerProduct(Expression::input("b"))}});
    Tensor outer = runExpressionOutput(expression_outputs, {{"a", a}, {"b", b}}, "outer", stream);

    EXPECT_EQ(outer.getDimensions(), (std::vector<uint64_t>{3, 2}));
    expectNear(copyToCpuValues(outer, stream), {4.0f, -2.0f, -12.0f, 6.0f, 2.0f, -1.0f});
}

TEST(ExpressionConvenienceOps, OuterProductBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({3}, {1.0f, -3.0f, 0.5f}, stream);
    Tensor b = makeGpuTensor({2}, {4.0f, -2.0f}, stream);
    Tensor dy = makeGpuTensor({3, 2}, {1.0f, 2.0f, -3.0f, 4.0f, 5.0f, -6.0f}, stream);

    auto forward_outputs = Expression::outputs({{"outer", Expression::input("a").outerProduct(Expression::input("b"))}});
    auto gradients = runBackwardValues(forward_outputs, {{"a", a}, {"b", b}, {"dy", dy}}, {"a", "b"}, "dy", stream);

    expectNear(gradients.at("a_grad"), {0.0f, -20.0f, 32.0f});
    expectNear(gradients.at("b_grad"), {12.5f, -13.0f});
}

TEST(ExpressionConvenienceOps, OuterProductGradientsAreWrittenByTheirMatmuls) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor a = makeGpuTensor({3}, {1.0f, -3.0f, 0.5f}, stream);
    Tensor b = makeGpuTensor({2}, {4.0f, -2.0f}, stream);
    Tensor dy = makeGpuTensor({3, 2}, {1.0f, 2.0f, -3.0f, 4.0f, 5.0f, -6.0f}, stream);

    FusedEquation forward = FusedEquation::compile(
        Expression::outputs({{"outer", Expression::input("a").outerProduct(Expression::input("b"))}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"a", "b"}, "dy");
    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair({{"a", a}, {"b", b}, {"dy", dy}}, stream);

    // Each gradient is its matmul's [3, 1] or [1, 2] result squeezed, which moves no bytes: the matmul writes it.
    EXPECT_EQ(backward_plan.stageKindNames(), (std::vector<std::string>{"Matmul", "Matmul"}));
    forward_plan.run();
    backward_plan.run();
    EXPECT_EQ(backward_plan.output("a_grad").getDimensions(), (std::vector<uint64_t>{3}));
    EXPECT_EQ(backward_plan.output("b_grad").getDimensions(), (std::vector<uint64_t>{2}));
    expectNear(copyToCpuValues(backward_plan.output("a_grad"), stream), {0.0f, -20.0f, 32.0f});
    expectNear(copyToCpuValues(backward_plan.output("b_grad"), stream), {12.5f, -13.0f});
}

TEST(ExpressionConvenienceOps, SqueezeAndUnsqueezeOutputsAreTheirOperandsStorage) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({2, 1, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);
    const std::vector<float> doubled_values{2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f};
    const Expression doubled = Expression::input("x") * Expression::constantScalar(2.0);

    const std::vector<std::pair<Expression, std::vector<uint64_t>>> cases = {
        {doubled.squeeze({1}), {2, 3}},
        {doubled.unsqueeze({0}), {1, 2, 1, 3}},
        {doubled.unsqueeze({3}).squeeze({1}), {2, 3, 1}},
    };
    for (const auto& [y, dims] : cases) {
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);

        // The kernel that doubles x writes y: the squeeze or unsqueeze is no stage of its own and no copy.
        StampedExecutionPlan plan = equation.stamp({{"x", x}}, stream);
        EXPECT_EQ(plan.stageKindNames(), (std::vector<std::string>{"FusedKernel"}));
        plan.run();
        EXPECT_EQ(plan.output("y").getDimensions(), dims);
        expectNear(copyToCpuValues(plan.output("y"), stream), doubled_values, 0.0f);

        // So it writes a caller's tensor too.
        Tensor out(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
        StampedExecutionPlan into_caller = equation.stamp({{"x", x}}, stream, {}, {{"y", out}});
        EXPECT_EQ(into_caller.stageKindNames(), (std::vector<std::string>{"FusedKernel"}));
        into_caller.run();
        EXPECT_EQ(into_caller.output("y").getMemPtr<void>(), out.getMemPtr<void>());
        expectNear(copyToCpuValues(out, stream), doubled_values, 0.0f);

        // The convenience run writes the caller's tensor as well.
        Tensor run_out(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
        equation.run({{"x", x}}, run_out, stream);
        expectNear(copyToCpuValues(run_out, stream), doubled_values, 0.0f);
    }
}

TEST(ExpressionConvenienceOps, SqueezeOutputOfAStridedViewIsTheViewWithoutItsUnitAxis) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor storage = makeGpuTensor({2, 6}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);

    // Every other column of x, with an extent-one axis between the rows and the columns, then that axis squeezed away.
    const Expression view = Expression::input("x").stridedView({2, 1, 3}, {6, 1, 2}, 0);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", view.squeeze({1})}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    plan.run();

    // A view is never handed out: the caller gets its elements in a dense tensor of its own.
    const Tensor y = plan.output("y");
    EXPECT_TRUE(y.isDenseContiguous());
    EXPECT_NE(y.getTensorId(), storage.getTensorId());
    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), {0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f}, 0.0f);

    // And the unsqueeze of that view, back to [2, 1, 3].
    FusedEquation unsqueezed = FusedEquation::compile(
        Expression::outputs({{"y", view.squeeze({1}).unsqueeze({1})}}).physicalOutputs(), 0);
    StampedExecutionPlan unsqueezed_plan = unsqueezed.stamp({{"x", storage}}, stream);
    unsqueezed_plan.run();
    EXPECT_EQ(unsqueezed_plan.output("y").getDimensions(), (std::vector<uint64_t>{2, 1, 3}));
    expectNear(copyToCpuValues(unsqueezed_plan.output("y"), stream), {0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f}, 0.0f);
}

TEST(ExpressionConvenienceOps, TransposeThatMovesNoBytesIsNoStage) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor column = makeGpuTensor({4, 1}, {1.0f, 2.0f, 3.0f, 4.0f}, stream);
    Tensor matrix = makeGpuTensor({4, 3}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);

    // [4, 1] -> [1, 4] keeps every byte where it is: the kernel computing the sum writes the transposed output.
    const Expression summed = Expression::input("x") + Expression::constantScalar(1.0);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", summed.transpose()}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", column}}, stream);
    EXPECT_EQ(plan.stageKindNames(), (std::vector<std::string>{"FusedKernel"}));
    plan.run();
    EXPECT_EQ(plan.output("y").getDimensions(), (std::vector<uint64_t>{1, 4}));
    expectNear(copyToCpuValues(plan.output("y"), stream), {2.0f, 3.0f, 4.0f, 5.0f}, 0.0f);

    Tensor out(gpuPlacement, TensorDescriptor(DataType::FP32, {1, 4}));
    equation.run({{"x", column}}, out, stream);
    expectNear(copyToCpuValues(out, stream), {2.0f, 3.0f, 4.0f, 5.0f}, 0.0f);

    // A square matrix's transpose has its operand's dims, and moves bytes all the same.
    Tensor square = makeGpuTensor({2, 2}, {0.0f, 1.0f, 2.0f, 3.0f}, stream);
    StampedExecutionPlan square_plan = equation.stamp({{"x", square}}, stream);
    square_plan.run();
    EXPECT_EQ(square_plan.output("y").getDimensions(), (std::vector<uint64_t>{2, 2}));
    expectNear(copyToCpuValues(square_plan.output("y"), stream), {1.0f, 3.0f, 2.0f, 4.0f}, 0.0f);

    // The same equation on a [4, 3] input moves bytes, and transposes them.
    StampedExecutionPlan wide_plan = equation.stamp({{"x", matrix}}, stream);
    wide_plan.run();
    EXPECT_EQ(wide_plan.output("y").getDimensions(), (std::vector<uint64_t>{3, 4}));
    expectNear(copyToCpuValues(wide_plan.output("y"), stream),
               {1.0f, 4.0f, 7.0f, 10.0f, 2.0f, 5.0f, 8.0f, 11.0f, 3.0f, 6.0f, 9.0f, 12.0f},
               0.0f);

    // A transpose of a column of a wider tensor (a view that is not dense) is read through the view.
    const Expression first_column = Expression::input("x").stridedView({4, 1}, {3, 1}, 0);
    FusedEquation view_equation =
        FusedEquation::compile(Expression::outputs({{"y", first_column.transpose()}}).physicalOutputs(), 0);
    StampedExecutionPlan view_plan = view_equation.stamp({{"x", matrix}}, stream);
    view_plan.run();
    EXPECT_EQ(view_plan.output("y").getDimensions(), (std::vector<uint64_t>{1, 4}));
    expectNear(copyToCpuValues(view_plan.output("y"), stream), {0.0f, 3.0f, 6.0f, 9.0f}, 0.0f);
}

TEST(ExpressionBooleanComparisonOps, ComparisonsLowerToBinaryExpressionNodes) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::EQUAL, x.equal(y)},
        {ExprOp::NOT_EQUAL, x.notEqual(y)},
        {ExprOp::LESS, x.lessThan(y)},
        {ExprOp::LESS_EQUAL, x.lessEqual(y)},
        {ExprOp::GREATER, x.greaterThan(y)},
        {ExprOp::GREATER_EQUAL, x.greaterEqual(y)},
        {ExprOp::EQUAL, x == y},
        {ExprOp::NOT_EQUAL, x != y},
        {ExprOp::LESS, x < y},
        {ExprOp::LESS_EQUAL, x <= y},
        {ExprOp::GREATER, x > y},
        {ExprOp::GREATER_EQUAL, x >= y},
    };

    for (const auto& [expectedOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& node = outputNode(outputs);
        EXPECT_EQ(node.op, expectedOp);
        ASSERT_NE(node.lhs, UINT32_MAX);
        ASSERT_NE(node.rhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(node.lhs).op, ExprOp::INPUT);
        EXPECT_EQ(outputs.expr->nodes.at(node.rhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionBooleanComparisonOps, BooleanOutputsDefaultToBooleanAndCanBeOverridden) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    auto bool_outputs = Expression::outputs({{"mask", x.greaterEqual(y)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(bool_outputs, {DataType::FP32, DataType::FP32});
    const ExprNode& bool_node = outputNode(bool_outputs);
    ASSERT_TRUE(bool_node.output_dtype.has_value());
    EXPECT_EQ(bool_node.output_dtype.value(), DataType::BOOLEAN);
    ASSERT_TRUE(bool_node.compute_dtype.has_value());
    EXPECT_EQ(bool_node.compute_dtype.value(), DataType::FP32);

    auto fp32_outputs = Expression::outputs({{"mask", x.greaterEqual(y).withOutputDType(DataType::FP32)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(fp32_outputs, {DataType::FP32, DataType::FP32});
    const ExprNode& fp32_node = outputNode(fp32_outputs);
    ASSERT_TRUE(fp32_node.output_dtype.has_value());
    EXPECT_EQ(fp32_node.output_dtype.value(), DataType::FP32);
    ASSERT_TRUE(fp32_node.compute_dtype.has_value());
    EXPECT_EQ(fp32_node.compute_dtype.value(), DataType::FP32);

    auto integer_outputs = Expression::outputs({{"mask", x.equal(y)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(integer_outputs, {DataType::UINT32, DataType::UINT32});
    const ExprNode& integer_node = outputNode(integer_outputs);
    ASSERT_TRUE(integer_node.output_dtype.has_value());
    EXPECT_EQ(integer_node.output_dtype.value(), DataType::BOOLEAN);
    ASSERT_TRUE(integer_node.compute_dtype.has_value());
    EXPECT_EQ(integer_node.compute_dtype.value(), DataType::FP32);
}

TEST(ExpressionBooleanComparisonOps, LogicalOpsComposeBooleanMasksInSingleFusedStage) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");
    auto mask = x.greaterEqual(y).logicalAnd(x.notEqual(y)).logicalOr(!x.lessThan(y));

    auto outputs = Expression::outputs({{"mask", mask}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32, DataType::FP32});

    const ExprNode& root = outputNode(outputs);
    ASSERT_EQ(root.op, ExprOp::LOGICAL_OR);
    ASSERT_TRUE(root.output_dtype.has_value());
    EXPECT_EQ(root.output_dtype.value(), DataType::BOOLEAN);
    ASSERT_TRUE(root.compute_dtype.has_value());
    EXPECT_EQ(root.compute_dtype.value(), DataType::BOOLEAN);

    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionBooleanComparisonOps, LogicalNotTransposePushThroughNormalizesTransposePair) {
    auto x = Expression::input("x");
    auto mask = x.greaterThan(Expression::constantScalar(0.0));
    auto normalized = mask.transpose().logicalNot().transpose();

    auto outputs = Expression::outputs({{"mask", normalized}}).physicalOutputs();
    const ExprNode& root = outputNode(outputs);
    ASSERT_EQ(root.op, ExprOp::LOGICAL_NOT);
    ASSERT_NE(root.lhs, UINT32_MAX);
    EXPECT_EQ(outputs.expr->nodes.at(root.lhs).op, ExprOp::GREATER);
}

// (x^T + b)^T is x + b^T: the transpose moved onto b takes a rank-1 b as a row (transpose_vector_as_row), since b
// broadcast as a row of x^T. The user's own transposes keep refusing rank 1.
TEST(ExpressionTransposePushThrough, OperandTransposeTakesAVectorAsARow) {
    auto x = Expression::input("x");
    auto b = Expression::input("b");
    auto outputs = Expression::outputs({{"o", (x.transpose() + b).transpose()}}).physicalOutputs();
    const ExprNode& root = outputNode(outputs);
    ASSERT_EQ(root.op, ExprOp::ADD);
    EXPECT_EQ(outputs.expr->nodes.at(root.lhs).op, ExprOp::INPUT);
    const ExprNode& moved = outputs.expr->nodes.at(root.rhs);
    ASSERT_EQ(moved.op, ExprOp::TRANSPOSE);
    EXPECT_TRUE(moved.transpose_vector_as_row);

    EXPECT_EQ(inferTransposeOutputDims({5}, true), (std::vector<uint64_t>{5, 1}));
    EXPECT_EQ(inferTransposeOutputDims({3, 5}, true), (std::vector<uint64_t>{5, 3}));
    EXPECT_THROW((void)inferTransposeOutputDims({5}), std::runtime_error);
}

// The rewrite reaches a transpose under an elementwise chain: exp(x^T + y)^T is exp(x + y^T).
TEST(ExpressionTransposePushThrough, ReachesATransposeUnderAnElementwiseChain) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");
    auto outputs = Expression::outputs({{"o", (x.transpose() + y).exp().transpose()}}).physicalOutputs();
    const ExprNode& root = outputNode(outputs);
    ASSERT_EQ(root.op, ExprOp::EXP);
    const ExprNode& sum = outputs.expr->nodes.at(root.lhs);
    ASSERT_EQ(sum.op, ExprOp::ADD);
    EXPECT_EQ(outputs.expr->nodes.at(sum.lhs).op, ExprOp::INPUT);
    EXPECT_EQ(outputs.expr->nodes.at(sum.rhs).op, ExprOp::TRANSPOSE);

    // A transpose that cancels nothing stays where it is.
    auto plain = Expression::outputs({{"o", (x + y).exp().transpose()}}).physicalOutputs();
    EXPECT_EQ(outputNode(plain).op, ExprOp::TRANSPOSE);
}

TEST(ExpressionBooleanComparisonOps, AutodiffRejectsNondifferentiableBooleanOps) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");

    const std::vector<Expression> cases = {
        x.equal(y).withOutputDType(DataType::FP32),
        x.notEqual(y).withOutputDType(DataType::FP32),
        x.lessThan(y).withOutputDType(DataType::FP32),
        x.lessEqual(y).withOutputDType(DataType::FP32),
        x.greaterThan(y).withOutputDType(DataType::FP32),
        x.greaterEqual(y).withOutputDType(DataType::FP32),
        x.greaterEqual(y).logicalAnd(x.notEqual(y)).withOutputDType(DataType::FP32),
        x.greaterEqual(y).logicalOr(x.notEqual(y)).withOutputDType(DataType::FP32),
        x.greaterEqual(y).logicalNot().withOutputDType(DataType::FP32),
    };

    for (const auto& expr : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        EXPECT_THROW((void)buildSelfContainedBackwardOutputs(outputs, {"x"}), std::runtime_error);
    }
}

TEST(ExpressionBooleanComparisonOps, ComparisonProducesExpectedValuesWhenCastedToFp32) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({2, 4}, {-2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f}, stream);
    Tensor y = makeGpuTensor({2, 4}, {-2.0f, 0.0f, 0.0f, 1.0f, 0.5f, 2.0f, 4.0f, 3.0f}, stream);

    auto expression_outputs =
        Expression::outputs({{"mask", Expression::input("x").greaterEqual(Expression::input("y")).withOutputDType(DataType::FP32)}});
    Tensor mask = runExpressionOutput(expression_outputs, {{"x", x}, {"y", y}}, "mask", stream);

    EXPECT_EQ(mask.getDimensions(), (std::vector<uint64_t>{2, 4}));
    expectNear(copyToCpuValues(mask, stream), {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f});
}

TEST(ExpressionBooleanComparisonOps, LogicalCompositionProducesExpectedValuesWhenCastedToFp32) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({6}, {-1.0f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f}, stream);
    Tensor label = makeGpuTensor({6}, {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f}, stream);

    auto prediction = Expression::input("x").greaterEqual(Expression::constantScalar(0.5));
    auto truth = Expression::input("label").notEqual(Expression::constantScalar(0.0));
    auto expression_outputs = Expression::outputs({
        {"not_prediction", prediction.logicalNot().cast(DataType::FP32)},
        {"both", prediction.logicalAnd(truth).cast(DataType::FP32)},
        {"either", prediction.logicalOr(truth).cast(DataType::FP32)},
        {"prediction_and_not_truth", prediction.logicalAnd(truth.logicalNot()).cast(DataType::FP32)},
    });

    FusedEquation eq = FusedEquation::compile(expression_outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = eq.stamp({{"x", x}, {"label", label}}, stream);
    plan.run();

    EXPECT_EQ(plan.output("not_prediction").getDimensions(), (std::vector<uint64_t>{6}));
    EXPECT_EQ(plan.output("both").getDimensions(), (std::vector<uint64_t>{6}));
    EXPECT_EQ(plan.output("either").getDimensions(), (std::vector<uint64_t>{6}));
    EXPECT_EQ(plan.output("prediction_and_not_truth").getDimensions(), (std::vector<uint64_t>{6}));

    expectNear(copyToCpuValues(plan.output("not_prediction"), stream), {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f});
    expectNear(copyToCpuValues(plan.output("both"), stream), {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f});
    expectNear(copyToCpuValues(plan.output("either"), stream), {0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f});
    expectNear(copyToCpuValues(plan.output("prediction_and_not_truth"), stream), {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f});
}

TEST(ExpressionWhereSelectOps, WhereAndSelectLowerToTernaryExpressionNodes) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");
    auto condition = x.greaterThan(Expression::constantScalar(0.0));

    auto where_outputs = Expression::outputs({{"z", Expression::where(condition, x, y)}}).physicalOutputs();
    const ExprNode& where_node = outputNode(where_outputs);
    EXPECT_EQ(where_node.op, ExprOp::WHERE);
    ASSERT_NE(where_node.lhs, UINT32_MAX);
    ASSERT_NE(where_node.rhs, UINT32_MAX);
    ASSERT_NE(where_node.aux, UINT32_MAX);
    EXPECT_EQ(where_outputs.expr->nodes.at(where_node.lhs).op, ExprOp::GREATER);
    EXPECT_EQ(where_outputs.expr->nodes.at(where_node.rhs).op, ExprOp::INPUT);
    EXPECT_EQ(where_outputs.expr->nodes.at(where_node.aux).op, ExprOp::INPUT);

    auto select_outputs = Expression::outputs({{"z", condition.select(x, y)}}).physicalOutputs();
    const ExprNode& select_node = outputNode(select_outputs);
    EXPECT_EQ(select_node.op, ExprOp::WHERE);
    ASSERT_NE(select_node.lhs, UINT32_MAX);
    ASSERT_NE(select_node.rhs, UINT32_MAX);
    ASSERT_NE(select_node.aux, UINT32_MAX);
}

TEST(ExpressionWhereSelectOps, DefaultsToBranchDTypeAndRequiresBooleanCondition) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");
    auto condition = x.greaterEqual(y);

    auto outputs = Expression::outputs({{"z", Expression::where(condition, x, y)}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32, DataType::FP32});
    const ExprNode& node = outputNode(outputs);
    ASSERT_TRUE(node.output_dtype.has_value());
    EXPECT_EQ(node.output_dtype.value(), DataType::FP32);
    ASSERT_TRUE(node.compute_dtype.has_value());
    EXPECT_EQ(node.compute_dtype.value(), DataType::FP32);

    auto bool_outputs = Expression::outputs({{"z", Expression::where(condition, condition, condition.logicalNot())}}).physicalOutputs();
    resolveOutputsDTypesInPlace(bool_outputs, {DataType::FP32, DataType::FP32});
    const ExprNode& bool_node = outputNode(bool_outputs);
    ASSERT_TRUE(bool_node.output_dtype.has_value());
    EXPECT_EQ(bool_node.output_dtype.value(), DataType::BOOLEAN);
    ASSERT_TRUE(bool_node.compute_dtype.has_value());
    EXPECT_EQ(bool_node.compute_dtype.value(), DataType::BOOLEAN);

    auto invalid_outputs = Expression::outputs({{"z", Expression::where(x, x, y)}}).physicalOutputs();
    EXPECT_THROW(resolveOutputsDTypesInPlace(invalid_outputs, {DataType::FP32, DataType::FP32}), std::runtime_error);
}

TEST(ExpressionWhereSelectOps, ComposesWithBooleanMasksInSingleFusedStage) {
    auto x = Expression::input("x");
    auto y = Expression::input("y");
    auto condition = x.greaterThan(Expression::constantScalar(0.0)).logicalAnd(y.lessThan(Expression::constantScalar(10.0)));
    auto z = Expression::where(condition, x * y, x - y);

    auto outputs = Expression::outputs({{"z", z}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32, DataType::FP32});

    const ExprNode& root = outputNode(outputs);
    ASSERT_EQ(root.op, ExprOp::WHERE);
    ASSERT_TRUE(root.output_dtype.has_value());
    EXPECT_EQ(root.output_dtype.value(), DataType::FP32);
    ASSERT_TRUE(root.compute_dtype.has_value());
    EXPECT_EQ(root.compute_dtype.value(), DataType::FP32);

    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionWhereSelectOps, WhereProducesExpectedBroadcastedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({2, 3}, {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f}, stream);
    Tensor fallback = makeGpuTensor({1, 3}, {10.0f, 20.0f, 30.0f}, stream);

    auto expression_outputs = Expression::outputs({{"z",
                                                    Expression::where(Expression::input("x").greaterThan(Expression::constantScalar(0.0)),
                                                                      Expression::input("x"),
                                                                      Expression::input("fallback"))}});
    Tensor out = runExpressionOutput(expression_outputs, {{"x", x}, {"fallback", fallback}}, "z", stream);

    EXPECT_EQ(out.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(out, stream), {10.0f, 20.0f, 30.0f, 1.0f, 2.0f, 3.0f});
}

TEST(ExpressionWhereSelectOps, WhereBackwardMasksBranchGradientsAndIgnoresConditionGradient) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({6}, {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f}, stream);
    Tensor dy = makeGpuTensor({6}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);

    auto x_expr = Expression::input("x");
    auto forward_outputs = Expression::outputs(
        {{"z",
          Expression::where(
              x_expr.greaterThan(Expression::constantScalar(0.0)), x_expr * x_expr, x_expr * Expression::constantScalar(3.0))}});
    auto gradients = runBackwardValues(forward_outputs, {{"x", x}, {"dy", dy}}, {"x"}, "dy", stream);

    expectNear(gradients.at("x_grad"), {3.0f, 6.0f, 9.0f, 8.0f, 20.0f, 36.0f});
}

TEST(ExpressionGraphConditionalOps, ConditionalOutputsExposeContractAndRejectMismatchedBranchNames) {
    auto x = Expression::input("x");
    auto predicate = Expression::input("predicate_value").greaterThan(Expression::constantScalar(0.0));

    Outputs then_outputs = Expression::outputs({{"y", x + Expression::constantScalar(1.0)}});
    Outputs else_outputs = Expression::outputs({{"y", x - Expression::constantScalar(1.0)}});
    Outputs conditional = Outputs::conditional(predicate, then_outputs, else_outputs);

    EXPECT_TRUE(conditional.isConditional());
    PhysicalOutputs physical = conditional.physicalOutputs();
    ASSERT_TRUE(physical.isConditional());
    ASSERT_NE(physical.conditional, nullptr);
    ASSERT_EQ(physical.outputs.size(), 1);
    EXPECT_EQ(physical.outputs[0].name, "y");

    Outputs mismatched_else = Expression::outputs({{"z", x - Expression::constantScalar(1.0)}});
    EXPECT_THROW((void)Outputs::conditional(predicate, then_outputs, mismatched_else), std::runtime_error);
}

TEST(ExpressionOutputMaterialization, DefaultContractIsOmittedFromSerializationAndRoundTrips) {
    Outputs outputs = Expression::outputs({{"y", Expression::input("x") + Expression::constantScalar(1.0)}});
    PhysicalOutputs physical = outputs.physicalOutputs();

    ASSERT_EQ(physical.outputs.size(), 1u);
    EXPECT_TRUE(physical.outputs[0].materialization.isDefault());

    const std::string default_canonical = canonicalize(physical);
    const std::string default_hash = expressionHash(physical);

    physical.outputs[0].materialization = OutputMaterializationContract{};
    EXPECT_EQ(canonicalize(physical), default_canonical);
    EXPECT_EQ(expressionHash(physical), default_hash);

    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Outputs::fromPhysicalOutputs(physical));
    nlohmann::json payload = definition.architectureJson();
    ASSERT_EQ(payload.at("outputs").size(), 1u);
    EXPECT_FALSE(payload.at("outputs").at(0).contains("materialization"));

    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    ASSERT_EQ(loaded.outputs.outputs.size(), 1u);
    EXPECT_TRUE(loaded.outputs.outputs[0].materialization.isDefault());
    EXPECT_EQ(loaded.content_hash, default_hash);
    EXPECT_EQ(loaded.architectureJson(), payload);
}

// Every field the writer always writes is required: a missing one is a runtime_error, not a silent default.
TEST(ExpressionSerialization, AFieldTheWriterAlwaysWritesIsRequired) {
    const ExpressionDefinition definition =
        ExpressionDefinition::fromOutputs(Expression::outputs({{"y", Expression::input("x") + Expression::constantScalar(1.0)}}));
    const nlohmann::json payload = definition.architectureJson();
    (void)ExpressionDefinition::deserialize(payload);

    for (const char* field : {"content_hash", "expected_input_names", "expected_output_names"}) {
        nlohmann::json missing = payload;
        missing.erase(field);
        EXPECT_THROW((void)ExpressionDefinition::deserialize(missing), std::runtime_error) << field;
    }
    for (const char* field : {"lhs", "softmax_mode", "attention", "rope", "scan_op", "output_dtype"}) {
        nlohmann::json missing = payload;
        missing.at("nodes").at(0).erase(field);
        EXPECT_THROW((void)ExpressionDefinition::deserialize(missing), std::runtime_error) << field;
    }
    // A graph built in this process has no stored hash; fromGeneratedJson computes it.
    nlohmann::json generated = payload;
    generated.erase("content_hash");
    EXPECT_EQ(ExpressionDefinition::fromGeneratedJson(generated).content_hash, definition.content_hash);
}

TEST(ExpressionOutputMaterialization, NonDefaultContractChangesCanonicalIdentityAndRoundTrips) {
    PhysicalOutputs base = Expression::outputs({{"y", Expression::input("x")}}).physicalOutputs();
    ASSERT_EQ(base.outputs.size(), 1u);
    const std::string base_hash = expressionHash(base);

    PhysicalOutputs storage_dtype_only = base;
    storage_dtype_only.outputs[0].materialization.storage_dtype = DataType::FP32;
    EXPECT_NE(expressionHash(storage_dtype_only), base_hash);

    PhysicalOutputs distinct_storage_only = base;
    distinct_storage_only.outputs[0].materialization.require_distinct_storage = true;
    EXPECT_NE(expressionHash(distinct_storage_only), base_hash);
    EXPECT_NE(expressionHash(distinct_storage_only), expressionHash(storage_dtype_only));

    PhysicalOutputs physical = base;
    physical.outputs[0].materialization.storage_dtype = DataType::BF16;
    physical.outputs[0].materialization.require_distinct_storage = true;

    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Outputs::fromPhysicalOutputs(physical));
    nlohmann::json payload = definition.architectureJson();
    ASSERT_TRUE(payload.at("outputs").at(0).contains("materialization"));
    EXPECT_EQ(payload.at("outputs").at(0).at("materialization").at("storage_dtype").get<DataType>(), DataType::BF16);
    EXPECT_TRUE(payload.at("outputs").at(0).at("materialization").at("require_distinct_storage").get<bool>());

    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    ASSERT_EQ(loaded.outputs.outputs.size(), 1u);
    ASSERT_TRUE(loaded.outputs.outputs[0].materialization.storage_dtype.has_value());
    EXPECT_EQ(loaded.outputs.outputs[0].materialization.storage_dtype.value(), DataType::BF16);
    EXPECT_TRUE(loaded.outputs.outputs[0].materialization.require_distinct_storage);
    EXPECT_EQ(loaded.content_hash, definition.content_hash);
    EXPECT_EQ(loaded.architectureJson(), payload);
}

TEST(ExpressionOutputMaterialization, ConditionalOutputsPreserveMatchingBranchContractsAndRejectMismatch) {
    auto x = Expression::input("x");
    auto predicate = Expression::input("predicate_value").greaterThan(Expression::constantScalar(0.0));

    OutputMaterializationContract contract;
    contract.storage_dtype = DataType::FP32;
    contract.require_distinct_storage = true;

    PhysicalOutputs then_physical = Expression::outputs({{"y", x + Expression::constantScalar(1.0)}}).physicalOutputs();
    then_physical.outputs[0].materialization = contract;
    Outputs then_outputs = Outputs::fromPhysicalOutputs(std::move(then_physical));

    PhysicalOutputs else_physical = Expression::outputs({{"y", x - Expression::constantScalar(1.0)}}).physicalOutputs();
    else_physical.outputs[0].materialization = contract;
    Outputs else_outputs = Outputs::fromPhysicalOutputs(std::move(else_physical));

    Outputs conditional = Outputs::conditional(predicate, then_outputs, else_outputs);
    PhysicalOutputs conditional_physical = conditional.physicalOutputs();
    ASSERT_TRUE(conditional_physical.isConditional());
    ASSERT_EQ(conditional_physical.outputs.size(), 1u);
    EXPECT_EQ(conditional_physical.outputs[0].materialization, contract);
    EXPECT_EQ(conditional_physical.conditional->then_branch.outputs[0].materialization, contract);
    EXPECT_EQ(conditional_physical.conditional->else_branch.outputs[0].materialization, contract);

    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(conditional);
    nlohmann::json payload = definition.architectureJson();
    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    ASSERT_TRUE(loaded.outputs.isConditional());
    EXPECT_EQ(loaded.outputs.outputs[0].materialization, contract);
    EXPECT_EQ(loaded.outputs.conditional->then_branch.outputs[0].materialization, contract);
    EXPECT_EQ(loaded.outputs.conditional->else_branch.outputs[0].materialization, contract);
    EXPECT_EQ(loaded.architectureJson(), payload);

    PhysicalOutputs mismatched_else_physical = else_outputs.physicalOutputs();
    mismatched_else_physical.outputs[0].materialization.require_distinct_storage = false;
    Outputs mismatched_else = Outputs::fromPhysicalOutputs(std::move(mismatched_else_physical));
    EXPECT_THROW((void)Outputs::conditional(predicate, then_outputs, mismatched_else), std::runtime_error);
}

TEST(ExpressionGraphConditionalOps, IfElifElseBuildsOrderedNestedElseChainAndRoundTrips) {
    auto x = Expression::input("x");
    auto selector = Expression::input("selector");

    Outputs then_outputs = Expression::outputs({{"y", x + Expression::constantScalar(10.0)}});
    Outputs first_elif_outputs = Expression::outputs({{"y", x + Expression::constantScalar(20.0)}});
    Outputs second_elif_outputs = Expression::outputs({{"y", x + Expression::constantScalar(30.0)}});
    Outputs else_outputs = Expression::outputs({{"y", x + Expression::constantScalar(40.0)}});

    Outputs chained = Outputs::ifElifElse(
        selector.greaterThan(Expression::constantScalar(2.0)),
        then_outputs,
        {{selector.greaterThan(Expression::constantScalar(1.0)), first_elif_outputs},
         {selector.greaterThan(Expression::constantScalar(0.0)), second_elif_outputs}},
        else_outputs);

    PhysicalOutputs physical = chained.physicalOutputs();
    ASSERT_TRUE(physical.isConditional());
    ASSERT_TRUE(physical.conditional->else_branch.isConditional());
    ASSERT_TRUE(physical.conditional->else_branch.conditional->else_branch.isConditional());
    EXPECT_FALSE(physical.conditional->else_branch.conditional->else_branch.conditional->else_branch.isConditional());

    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(chained);
    nlohmann::json payload = definition.architectureJson();
    ASSERT_TRUE(payload.at("conditional").at("else_branch").contains("conditional"));
    ASSERT_TRUE(payload.at("conditional").at("else_branch").at("conditional").at("else_branch").contains("conditional"));

    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    EXPECT_EQ(loaded.architectureJson(), payload);
    EXPECT_EQ(loaded.content_hash, definition.content_hash);

    EXPECT_THROW(
        (void)Outputs::ifElifElse(
            selector.greaterThan(Expression::constantScalar(2.0)), then_outputs, {}, else_outputs),
        std::runtime_error);

    Outputs mismatched = Expression::outputs({{"z", x}});
    EXPECT_THROW(
        (void)Outputs::ifElifElse(
            selector.greaterThan(Expression::constantScalar(2.0)),
            then_outputs,
            {{selector.greaterThan(Expression::constantScalar(1.0)), mismatched}},
            else_outputs),
        std::runtime_error);
}

TEST(ExpressionGraphConditionalOps, IfElifElseExecutesFirstMatchingBranch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto selector = Expression::input("selector", DataType::FP32, DataType::FP32);
    Outputs chained = Outputs::ifElifElse(
        selector.greaterThan(Expression::constantScalar(2.0)),
        Expression::outputs({{"y", x * Expression::constantScalar(10.0)}}),
        {{selector.greaterThan(Expression::constantScalar(1.0)),
          Expression::outputs({{"y", x * Expression::constantScalar(20.0)}})},
         {selector.greaterThan(Expression::constantScalar(0.0)),
          Expression::outputs({{"y", x * Expression::constantScalar(30.0)}})}},
        Expression::outputs({{"y", x * Expression::constantScalar(40.0)}}));

    FusedEquation equation = FusedEquation::compile(chained.physicalOutputs(), 0);
    Tensor x_tensor = makeGpuTensor({2}, {2.0f, 3.0f}, stream);

    const auto run_selector = [&](float selector_value, const std::vector<float>& expected) {
        Tensor selector_tensor = makeGpuTensor({1}, {selector_value}, stream);
        StampedExecutionPlan plan = equation.stamp({{"x", x_tensor}, {"selector", selector_tensor}}, stream);
        plan.run();
        expectNear(copyToCpuValues(plan.output("y"), stream), expected);
    };

    run_selector(3.0f, {20.0f, 30.0f});
    run_selector(2.0f, {40.0f, 60.0f});
    run_selector(1.0f, {60.0f, 90.0f});
    run_selector(-1.0f, {80.0f, 120.0f});

    FusedEquation backward = equation.compileBackward({"x"}, "dy");
    Tensor dy = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    const auto run_backward_selector = [&](float selector_value, const std::vector<float>& expected) {
        Tensor selector_tensor = makeGpuTensor({1}, {selector_value}, stream);
        auto [forward_plan, backward_plan] =
            backward.stampForwardBackwardPair({{"x", x_tensor}, {"selector", selector_tensor}, {"dy", dy}}, stream);
        forward_plan.run();
        backward_plan.run();
        expectNear(copyToCpuValues(backward_plan.output("x_grad"), stream), expected);
    };

    run_backward_selector(3.0f, {10.0f, 20.0f});
    run_backward_selector(2.0f, {20.0f, 40.0f});
    run_backward_selector(1.0f, {30.0f, 60.0f});
    run_backward_selector(-1.0f, {40.0f, 80.0f});
}

TEST(ExpressionGraphConditionalOps, ExpressionDefinitionRoundTripsConditionalAndCompileBackwardBuildsDeferredTemplate) {
    auto x = Expression::input("x");
    auto predicate = Expression::input("predicate_value").greaterThan(Expression::constantScalar(0.0));
    Outputs conditional = Outputs::conditional(predicate,
                                               Expression::outputs({{"y", x + Expression::constantScalar(1.0)}}),
                                               Expression::outputs({{"y", x - Expression::constantScalar(1.0)}}));

    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(conditional);
    nlohmann::json payload = definition.architectureJson();
    ASSERT_TRUE(payload.contains("conditional"));
    EXPECT_EQ(payload.at("nodes").size(), 0u);
    EXPECT_EQ(payload.at("outputs").at(0).at("node").get<uint32_t>(), 0u);

    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    EXPECT_TRUE(loaded.outputs.isConditional());
    EXPECT_EQ(loaded.content_hash, definition.content_hash);
    EXPECT_EQ(loaded.architectureJson(), payload);

    FusedEquation equation = FusedEquation::compile(loaded.outputs, 0);
    FusedEquation backward = equation.compileBackward({"x"}, "dy");
    EXPECT_EQ(backward.getOutputNames(), std::vector<std::string>{"x_grad"});
}

TEST(ExpressionGraphConditionalOps, CompileBackwardSpecializesAndRunsSelectedConditionalBranch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward_outputs = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x * x}}),
        Expression::outputs({{"y", x * Expression::constantScalar(3.0)}}));

    FusedEquation forward = FusedEquation::compile(forward_outputs.physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");

    Tensor x_tensor = makeGpuTensor({4}, {-2.0f, -1.0f, 2.0f, 4.0f}, stream);
    Tensor dy = makeGpuTensor({4}, {1.0f, 2.0f, 3.0f, 4.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    const auto shapes = backward.getOutputShapes(
        {{"x", x_tensor}, {"predicate_value", positive}, {"dy", dy}});
    ASSERT_EQ(shapes.size(), 1u);
    EXPECT_EQ(shapes.at("x_grad"), std::vector<uint64_t>({4}));
    const auto dtypes = backward.getOutputDataTypes(
        {{"x", x_tensor}, {"predicate_value", positive}, {"dy", dy}});
    ASSERT_EQ(dtypes.size(), 1u);
    EXPECT_EQ(dtypes.at("x_grad"), DataType::FP32);

    auto [then_forward, then_plan] =
        backward.stampForwardBackwardPair({{"x", x_tensor}, {"predicate_value", positive}, {"dy", dy}}, stream);
    then_forward.run();
    then_plan.run();
    expectNear(copyToCpuValues(then_plan.output("x_grad"), stream), {-4.0f, -4.0f, 12.0f, 32.0f});

    auto [else_forward, else_plan] =
        backward.stampForwardBackwardPair({{"x", x_tensor}, {"predicate_value", negative}, {"dy", dy}}, stream);
    else_forward.run();
    else_plan.run();
    expectNear(copyToCpuValues(else_plan.output("x_grad"), stream), {3.0f, 6.0f, 9.0f, 12.0f});

    // Reuse the same deferred backward equation with a different runtime shape.
    Tensor x_wide = makeGpuTensor({2}, {6.0f, -3.0f}, stream);
    Tensor dy_wide = makeGpuTensor({2}, {2.0f, 5.0f}, stream);
    auto [reshaped_forward, reshaped_plan] =
        backward.stampForwardBackwardPair({{"x", x_wide}, {"predicate_value", positive}, {"dy", dy_wide}}, stream);
    reshaped_forward.run();
    reshaped_plan.run();
    expectNear(copyToCpuValues(reshaped_plan.output("x_grad"), stream), {24.0f, -30.0f});
}

TEST(ExpressionGraphConditionalOps, CompileBackwardSupportsNestedConditionals) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto outer_predicate = Expression::input("outer_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    auto inner_predicate = Expression::input("inner_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    Outputs inner = Outputs::conditional(
        inner_predicate,
        Expression::outputs({{"y", x * Expression::constantScalar(2.0)}}),
        Expression::outputs({{"y", x * Expression::constantScalar(3.0)}}));
    Outputs forward_outputs = Outputs::conditional(
        outer_predicate,
        inner,
        Expression::outputs({{"y", x * Expression::constantScalar(4.0)}}));

    FusedEquation backward =
        FusedEquation::compile(forward_outputs.physicalOutputs(), 0).compileBackward({"x"}, "dy");

    Tensor x_tensor = makeGpuTensor({2}, {5.0f, 7.0f}, stream);
    Tensor dy = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    auto [inner_then_forward, inner_then] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"outer_predicate", positive}, {"inner_predicate", positive}, {"dy", dy}}, stream);
    inner_then_forward.run();
    inner_then.run();
    expectNear(copyToCpuValues(inner_then.output("x_grad"), stream), {2.0f, 4.0f});

    auto [inner_else_forward, inner_else] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"outer_predicate", positive}, {"inner_predicate", negative}, {"dy", dy}}, stream);
    inner_else_forward.run();
    inner_else.run();
    expectNear(copyToCpuValues(inner_else.output("x_grad"), stream), {3.0f, 6.0f});

    auto [outer_else_forward, outer_else] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"outer_predicate", negative}, {"inner_predicate", positive}, {"dy", dy}}, stream);
    outer_else_forward.run();
    outer_else.run();
    expectNear(copyToCpuValues(outer_else.output("x_grad"), stream), {4.0f, 8.0f});
}

TEST(ExpressionGraphConditionalOps, SavedForwardRequirementsAreBranchQualifiedAndUnique) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x.exp()}}),
        Expression::outputs({{"y", x.tanh()}}));

    const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims = {
        {"x", {4}},
        {"predicate_value", {1}},
    };
    BackwardBuildResult backward = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(), {"x"}, std::optional<std::string>("dy"), forward_input_dims);

    ASSERT_EQ(backward.forward_value_requirements.size(), 3u);
    EXPECT_EQ(backward.forward_value_requirements[0].kind, ForwardValueRequirementKind::ConditionalPredicate);
    EXPECT_TRUE(backward.forward_value_requirements[0].conditional_branch_path.empty());
    EXPECT_NE(backward.forward_value_requirements[0].backward_input_name.find("conditional_predicate_root"),
              std::string::npos);

    EXPECT_EQ(backward.forward_value_requirements[1].kind, ForwardValueRequirementKind::NodeOutput);
    EXPECT_EQ(backward.forward_value_requirements[1].conditional_branch_path, std::vector<uint8_t>({0}));
    EXPECT_EQ(backward.forward_value_requirements[2].kind, ForwardValueRequirementKind::NodeOutput);
    EXPECT_EQ(backward.forward_value_requirements[2].conditional_branch_path, std::vector<uint8_t>({1}));
    EXPECT_NE(backward.forward_value_requirements[1].backward_input_name,
              backward.forward_value_requirements[2].backward_input_name);
    EXPECT_NE(backward.forward_value_requirements[1].backward_input_name.find("then_"), std::string::npos);
    EXPECT_NE(backward.forward_value_requirements[2].backward_input_name.find("else_"), std::string::npos);
}

TEST(ExpressionGraphConditionalOps, ForwardLinkedBackwardConsumesSelectedBranchRetainedValueWithoutReplay) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward_outputs = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x.exp()}}),
        Expression::outputs({{"y", x.tanh()}}));

    FusedEquation backward =
        FusedEquation::compile(forward_outputs.physicalOutputs(), 0).compileBackward({"x"}, "dy");

    Tensor x_tensor = makeGpuTensor({4}, {-1.0f, -0.25f, 0.5f, 1.25f}, stream);
    Tensor dy = makeGpuTensor({4}, {0.5f, -2.0f, 1.5f, 3.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    auto run_branch = [&](const Tensor& predicate, bool then_branch) {
        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
            {{"x", x_tensor}, {"predicate_value", predicate}, {"dy", dy}}, stream);
        forward_plan.run();
        backward_plan.run();

        std::vector<float> expected(4);
        const std::vector<float> xv{-1.0f, -0.25f, 0.5f, 1.25f};
        const std::vector<float> dyv{0.5f, -2.0f, 1.5f, 3.0f};
        for (size_t i = 0; i < expected.size(); ++i) {
            if (then_branch) {
                expected[i] = dyv[i] * std::exp(xv[i]);
            } else {
                const float t = std::tanh(xv[i]);
                expected[i] = dyv[i] * (1.0f - t * t);
            }
        }
        expectNear(copyToCpuValues(backward_plan.output("x_grad"), stream), expected, 2e-5f);
    };

    run_branch(positive, true);
    run_branch(negative, false);
}

TEST(ExpressionGraphConditionalOps, NestedConditionalRetainedForwardPathsRemainBranchLocal) {
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto outer_predicate = Expression::input("outer_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    auto inner_predicate = Expression::input("inner_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    Outputs inner = Outputs::conditional(
        inner_predicate,
        Expression::outputs({{"y", x.exp()}}),
        Expression::outputs({{"y", x.tanh()}}));
    Outputs forward = Outputs::conditional(
        outer_predicate,
        inner,
        Expression::outputs({{"y", x.exp()}}));

    const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims = {
        {"x", {3}},
        {"outer_predicate", {1}},
        {"inner_predicate", {1}},
    };
    BackwardBuildResult backward = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(), {"x"}, std::optional<std::string>("dy"), forward_input_dims);

    ASSERT_EQ(backward.forward_value_requirements.size(), 5u);
    std::vector<std::pair<ForwardValueRequirementKind, std::vector<uint8_t>>> requirements;
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements) {
        requirements.emplace_back(requirement.kind, requirement.conditional_branch_path);
    }
    EXPECT_EQ(requirements,
              (std::vector<std::pair<ForwardValueRequirementKind, std::vector<uint8_t>>>{
                  {ForwardValueRequirementKind::ConditionalPredicate, {}},
                  {ForwardValueRequirementKind::ConditionalPredicate, {0}},
                  {ForwardValueRequirementKind::NodeOutput, {0, 0}},
                  {ForwardValueRequirementKind::NodeOutput, {0, 1}},
                  {ForwardValueRequirementKind::NodeOutput, {1}},
              }));
}

TEST(ExpressionGraphConditionalOps, ForwardLinkedBackwardConsumesNestedBranchRetainedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto outer_predicate = Expression::input("outer_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    auto inner_predicate = Expression::input("inner_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    Outputs inner = Outputs::conditional(
        inner_predicate,
        Expression::outputs({{"y", x.exp()}}),
        Expression::outputs({{"y", x.tanh()}}));
    Outputs forward = Outputs::conditional(
        outer_predicate,
        inner,
        Expression::outputs({{"y", x.exp()}}));

    FusedEquation backward = FusedEquation::compile(forward.physicalOutputs(), 0).compileBackward({"x"}, "dy");

    Tensor x_tensor = makeGpuTensor({3}, {-0.75f, 0.25f, 1.0f}, stream);
    Tensor dy = makeGpuTensor({3}, {2.0f, -1.5f, 0.5f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    auto run_branch = [&](const Tensor& outer_value, const Tensor& inner_value, bool tanh_branch) {
        auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
            {{"x", x_tensor}, {"outer_predicate", outer_value}, {"inner_predicate", inner_value}, {"dy", dy}},
            stream);
        forward_plan.run();
        backward_plan.run();

        const std::vector<float> xv{-0.75f, 0.25f, 1.0f};
        const std::vector<float> dyv{2.0f, -1.5f, 0.5f};
        std::vector<float> expected(3);
        for (size_t i = 0; i < expected.size(); ++i) {
            if (tanh_branch) {
                const float t = std::tanh(xv[i]);
                expected[i] = dyv[i] * (1.0f - t * t);
            } else {
                expected[i] = dyv[i] * std::exp(xv[i]);
            }
        }
        expectNear(copyToCpuValues(backward_plan.output("x_grad"), stream), expected, 2e-5f);
    };

    run_branch(positive, positive, false);
    run_branch(positive, negative, true);
    run_branch(negative, positive, false);
}

TEST(ExpressionGraphConditionalOps, ForwardLinkedBackwardConditionalRmsNormLinksBranchLocalForwardState) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr float epsilon = 1.0e-5f;
    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto scale = Expression::input("scale", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Expression rms = Expression::rmsNorm(x, scale, 4, epsilon, DataType::FP32, DataType::FP32);
    Outputs forward = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", rms}}),
        Expression::outputs({{"y", x.exp()}}));

    FusedEquation backward = FusedEquation::compile(forward.physicalOutputs(), 0).compileBackward({"x"}, "dy");

    const std::vector<float> xv{-1.0f, 0.5f, 1.5f, -0.25f, 0.75f, -1.25f, 0.25f, 2.0f};
    const std::vector<float> sv{0.5f, 1.25f, -0.75f, 2.0f};
    const std::vector<float> dyv{1.0f, -0.5f, 2.0f, 0.25f, -1.0f, 0.75f, 0.5f, -1.5f};
    Tensor x_tensor = makeGpuTensor({2, 4}, xv, stream);
    Tensor scale_tensor = makeGpuTensor({4}, sv, stream);
    Tensor dy = makeGpuTensor({2, 4}, dyv, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    auto [rms_forward, rms_backward] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"scale", scale_tensor}, {"predicate_value", positive}, {"dy", dy}}, stream);
    rms_forward.run();
    rms_backward.run();

    std::vector<float> expected_rms_dx(xv.size());
    for (size_t row = 0; row < 2; ++row) {
        float mean_square = 0.0f;
        float dot = 0.0f;
        for (size_t col = 0; col < 4; ++col) {
            const size_t i = row * 4 + col;
            mean_square += xv[i] * xv[i];
            dot += dyv[i] * sv[col] * xv[i];
        }
        mean_square *= 0.25f;
        const float inv_rms = 1.0f / std::sqrt(mean_square + epsilon);
        const float correction = dot * inv_rms * inv_rms * inv_rms * 0.25f;
        for (size_t col = 0; col < 4; ++col) {
            const size_t i = row * 4 + col;
            expected_rms_dx[i] = dyv[i] * sv[col] * inv_rms - xv[i] * correction;
        }
    }
    expectNear(copyToCpuValues(rms_backward.output("x_grad"), stream), expected_rms_dx, 5e-4f);

    auto [exp_forward, exp_backward] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"scale", scale_tensor}, {"predicate_value", negative}, {"dy", dy}}, stream);
    exp_forward.run();
    exp_backward.run();
    std::vector<float> expected_exp_dx(xv.size());
    for (size_t i = 0; i < xv.size(); ++i) {
        expected_exp_dx[i] = dyv[i] * std::exp(xv[i]);
    }
    expectNear(copyToCpuValues(exp_backward.output("x_grad"), stream), expected_exp_dx, 2e-5f);
}

TEST(ExpressionGraphConditionalOps, ForwardLinkedBackwardConditionalRetainedValuesSupportAccumulation) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x.exp()}}),
        Expression::outputs({{"y", x.tanh()}}));

    FusedEquation backward =
        FusedEquation::compile(forward.physicalOutputs(), 0).compileBackward({"x"}, "dy", true);

    Tensor x_tensor = makeGpuTensor({2}, {-0.5f, 0.75f}, stream);
    Tensor dy = makeGpuTensor({2}, {2.0f, -1.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor initial_grad = makeGpuTensor({2}, {10.0f, 20.0f}, stream);

    auto [forward_plan, backward_plan] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"predicate_value", positive}, {"dy", dy}},
        stream,
        {},
        {{"x_grad", initial_grad}});
    forward_plan.run();
    backward_plan.run();

    expectNear(copyToCpuValues(initial_grad, stream),
               {10.0f + 2.0f * std::exp(-0.5f), 20.0f - std::exp(0.75f)},
               2e-5f);
}

TEST(ExpressionGraphConditionalOps, CompileBackwardSupportsConditionalGradientAccumulation) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto z = Expression::input("z", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward_outputs = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x * Expression::constantScalar(2.0)}}),
        Expression::outputs({{"y", z * Expression::constantScalar(3.0)}}));

    FusedEquation backward =
        FusedEquation::compile(forward_outputs.physicalOutputs(), 0).compileBackward({"x"}, "dy", true);

    Tensor x_tensor = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor z_tensor = makeGpuTensor({2}, {5.0f, 6.0f}, stream);
    Tensor dy = makeGpuTensor({2}, {3.0f, 4.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    Tensor active_grad = makeGpuTensor({2}, {10.0f, 20.0f}, stream);
    auto [active_forward, active_plan] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"z", z_tensor}, {"predicate_value", positive}, {"dy", dy}},
        stream,
        {},
        {{"x_grad", active_grad}});
    active_forward.run();
    active_plan.run();
    expectNear(copyToCpuValues(active_grad, stream), {16.0f, 28.0f});

    Tensor inactive_grad = makeGpuTensor({2}, {10.0f, 20.0f}, stream);
    auto [inactive_forward, inactive_plan] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"z", z_tensor}, {"predicate_value", negative}, {"dy", dy}},
        stream,
        {},
        {{"x_grad", inactive_grad}});
    inactive_forward.run();
    inactive_plan.run();
    expectNear(copyToCpuValues(inactive_grad, stream), {10.0f, 20.0f});
}

TEST(ExpressionGraphConditionalOps, CompileBackwardSupportsNamedSeedsForMultipleConditionalOutputs) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward_outputs = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({
            {"a", x * Expression::constantScalar(2.0)},
            {"b", x * Expression::constantScalar(5.0)},
        }),
        Expression::outputs({
            {"a", x * Expression::constantScalar(3.0)},
            {"b", x * Expression::constantScalar(7.0)},
        }));

    FusedEquation backward =
        FusedEquation::compile(forward_outputs.physicalOutputs(), 0)
            .compileBackward({"x"}, std::unordered_map<std::string, std::string>{{"a", "da"}, {"b", "db"}});

    Tensor x_tensor = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor da = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor db = makeGpuTensor({2}, {3.0f, 4.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    auto [then_forward, then_plan] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"predicate_value", positive}, {"da", da}, {"db", db}}, stream);
    then_forward.run();
    then_plan.run();
    expectNear(copyToCpuValues(then_plan.output("x_grad"), stream), {17.0f, 24.0f});

    auto [else_forward, else_plan] = backward.stampForwardBackwardPair(
        {{"x", x_tensor}, {"predicate_value", negative}, {"da", da}, {"db", db}}, stream);
    else_forward.run();
    else_plan.run();
    expectNear(copyToCpuValues(else_plan.output("x_grad"), stream), {24.0f, 34.0f});
}

TEST(ExpressionGraphConditionalOps, ConditionalBackwardPublishesGradientStorageDtypeAcrossMissingInputBranches) {
    auto x = Expression::input("x", DataType::BF16, DataType::BF16);
    auto z = Expression::input("z", DataType::BF16, DataType::BF16);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x * Expression::constantScalar(2.0)}}),
        Expression::outputs({{"y", z * Expression::constantScalar(3.0)}}));

    const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims = {
        {"x", {3}},
        {"z", {3}},
        {"predicate_value", {1}},
    };
    BackwardBuildResult backward_build = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(),
        {"x", "z"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::BF16}},
        forward_input_dims);
    ASSERT_FALSE(backward_build.forward_value_requirements.empty());
    PhysicalOutputs& backward = backward_build.outputs;

    ASSERT_TRUE(backward.isConditional());
    ASSERT_NE(backward.conditional, nullptr);
    ASSERT_EQ(backward.outputs.size(), 2u);
    ASSERT_EQ(backward.conditional->then_branch.outputs.size(), 2u);
    ASSERT_EQ(backward.conditional->else_branch.outputs.size(), 2u);

    for (size_t i = 0; i < backward.outputs.size(); ++i) {
        ASSERT_TRUE(backward.outputs[i].materialization.storage_dtype.has_value());
        EXPECT_EQ(backward.outputs[i].materialization.storage_dtype.value(), DataType::BF16);
        EXPECT_EQ(backward.conditional->then_branch.outputs[i].materialization.storage_dtype,
                  backward.outputs[i].materialization.storage_dtype);
        EXPECT_EQ(backward.conditional->else_branch.outputs[i].materialization.storage_dtype,
                  backward.outputs[i].materialization.storage_dtype);
    }
}

TEST(ExpressionGraphConditionalOps, BuildBackwardOutputsRoutesGradientThroughSelectedBranch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    auto predicate = predicate_value.greaterThan(Expression::constantScalar(0.0));
    Outputs forward = Outputs::conditional(
        predicate,
        Expression::outputs({{"y", x * x}}),
        Expression::outputs({{"y", x * Expression::constantScalar(3.0)}}));

    const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims = {
        {"x", {4}},
        {"predicate_value", {1}},
    };
    BackwardBuildResult backward_build = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(),
        {"x"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        forward_input_dims);
    PhysicalOutputs& backward = backward_build.outputs;
    ASSERT_TRUE(backward.isConditional());
    ASSERT_NE(backward.conditional, nullptr);
    ASSERT_EQ(backward.outputs.size(), 1u);
    EXPECT_EQ(backward.outputs[0].name, "x_grad");

    FusedEquation backward_equation =
        FusedEquation::compile(forward.physicalOutputs(), 0).compileBackward({"x"}, "dy");
    Tensor x_tensor = makeGpuTensor({4}, {-2.0f, -1.0f, 2.0f, 4.0f}, stream);
    Tensor dy = makeGpuTensor({4}, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    Tensor true_predicate = makeGpuTensor({1}, {1.0f}, stream);
    auto [true_forward, true_plan] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"predicate_value", true_predicate}, {"dy", dy}}, stream);
    true_forward.run();
    true_plan.run();
    expectNear(copyToCpuValues(true_plan.output("x_grad"), stream), {-4.0f, -4.0f, 12.0f, 32.0f});

    Tensor false_predicate = makeGpuTensor({1}, {-1.0f}, stream);
    auto [false_forward, false_plan] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"predicate_value", false_predicate}, {"dy", dy}}, stream);
    false_forward.run();
    false_plan.run();
    expectNear(copyToCpuValues(false_plan.output("x_grad"), stream), {3.0f, 6.0f, 9.0f, 12.0f});
}

TEST(ExpressionGraphConditionalOps, BuildBackwardOutputsZerosGradientForInputsUnusedBySelectedBranch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto z = Expression::input("z", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x * Expression::constantScalar(2.0)}}),
        Expression::outputs({{"y", z * Expression::constantScalar(3.0)}}));

    const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims = {
        {"x", {3}},
        {"z", {3}},
        {"predicate_value", {1}},
    };
    BackwardBuildResult backward_build = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(),
        {"x", "z"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        forward_input_dims);
    PhysicalOutputs& backward = backward_build.outputs;
    ASSERT_TRUE(backward.isConditional());
    EXPECT_EQ(backward.outputs.size(), 2u);
    EXPECT_EQ(backward.outputs[0].name, "x_grad");
    EXPECT_EQ(backward.outputs[1].name, "z_grad");

    FusedEquation backward_equation =
        FusedEquation::compile(forward.physicalOutputs(), 0).compileBackward({"x", "z"}, "dy");
    Tensor x_tensor = makeGpuTensor({3}, {1.0f, 2.0f, 3.0f}, stream);
    Tensor z_tensor = makeGpuTensor({3}, {4.0f, 5.0f, 6.0f}, stream);
    Tensor dy = makeGpuTensor({3}, {1.0f, 2.0f, 4.0f}, stream);

    Tensor true_predicate = makeGpuTensor({1}, {1.0f}, stream);
    auto [true_forward, true_plan] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"z", z_tensor}, {"predicate_value", true_predicate}, {"dy", dy}}, stream);
    true_forward.run();
    true_plan.run();
    expectNear(copyToCpuValues(true_plan.output("x_grad"), stream), {2.0f, 4.0f, 8.0f});
    expectNear(copyToCpuValues(true_plan.output("z_grad"), stream), {0.0f, 0.0f, 0.0f});

    Tensor false_predicate = makeGpuTensor({1}, {-1.0f}, stream);
    auto [false_forward, false_plan] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"z", z_tensor}, {"predicate_value", false_predicate}, {"dy", dy}}, stream);
    false_forward.run();
    false_plan.run();
    expectNear(copyToCpuValues(false_plan.output("x_grad"), stream), {0.0f, 0.0f, 0.0f});
    expectNear(copyToCpuValues(false_plan.output("z_grad"), stream), {3.0f, 6.0f, 12.0f});
}

TEST(ExpressionGraphConditionalOps, BuildBackwardOutputsPreservesAccumulationAcrossInactiveBranch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto z = Expression::input("z", DataType::FP32, DataType::FP32);
    auto predicate_value = Expression::input("predicate_value", DataType::FP32, DataType::FP32);
    Outputs forward = Outputs::conditional(
        predicate_value.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x * Expression::constantScalar(2.0)}}),
        Expression::outputs({{"y", z * Expression::constantScalar(3.0)}}));

    const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims = {
        {"x", {2}},
        {"z", {2}},
        {"predicate_value", {1}},
    };
    BackwardBuildResult backward_build = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(),
        {"x"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        forward_input_dims,
        true);
    EXPECT_TRUE(backward_build.outputs.isConditional());
    FusedEquation backward_equation =
        FusedEquation::compile(forward.physicalOutputs(), 0).compileBackward({"x"}, "dy", true);

    Tensor x_tensor = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor z_tensor = makeGpuTensor({2}, {5.0f, 7.0f}, stream);
    Tensor dy = makeGpuTensor({2}, {3.0f, 4.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    Tensor active_grad = makeGpuTensor({2}, {10.0f, 20.0f}, stream);
    auto [active_forward, active_plan] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"z", z_tensor}, {"predicate_value", positive}, {"dy", dy}},
        stream,
        {},
        {{"x_grad", active_grad}});
    active_forward.run();
    active_plan.run();
    expectNear(copyToCpuValues(active_grad, stream), {16.0f, 28.0f});

    Tensor inactive_grad = makeGpuTensor({2}, {10.0f, 20.0f}, stream);
    auto [inactive_forward, inactive_plan] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"z", z_tensor}, {"predicate_value", negative}, {"dy", dy}},
        stream,
        {},
        {{"x_grad", inactive_grad}});
    inactive_forward.run();
    inactive_plan.run();
    expectNear(copyToCpuValues(inactive_grad, stream), {10.0f, 20.0f});
}

TEST(ExpressionGraphConditionalOps, HostRuntimeScalarsUpdatePerQueuedConditionalLaunch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto threshold = Expression::runtimeScalar("threshold", DataType::FP32, DataType::FP32);
    auto scale = Expression::runtimeScalar("scale", DataType::FP32, DataType::FP32);
    auto predicate = x.reduce_sum().greaterThan(threshold);
    Outputs conditional = Outputs::conditional(
        predicate,
        Expression::outputs({{"y", x * scale}}),
        Expression::outputs({{"y", x + scale}}));

    FusedEquation equation = FusedEquation::compile(conditional.physicalOutputs(), 0);
    Tensor x_tensor = makeGpuTensor({2}, {2.0f, 3.0f}, stream);
    StampedExecutionPlan plan = equation.stamp({{"x", x_tensor}}, stream);
    EXPECT_EQ(plan.runtimeScalarNames(), (std::unordered_set<std::string>{"threshold", "scale"}));

    Tensor first_snapshot(gpuPlacement, TensorDescriptor(DataType::FP32, {2}));
    Tensor second_snapshot(gpuPlacement, TensorDescriptor(DataType::FP32, {2}));
    Tensor third_snapshot(gpuPlacement, TensorDescriptor(DataType::FP32, {2}));

    // Queue all launches before synchronizing. Updating the executable graph for a later
    // launch must not retroactively change scalar arguments already committed by an
    // earlier cudaGraphLaunch().
    plan.run({{"threshold", 0.0f}, {"scale", 2.0f}});
    first_snapshot.copyFromAsync(plan.output("y"), stream);
    plan.run({{"threshold", 100.0f}, {"scale", 3.0f}});
    second_snapshot.copyFromAsync(plan.output("y"), stream);
    plan.run({{"threshold", 0.0f}, {"scale", 4.0f}});
    third_snapshot.copyFromAsync(plan.output("y"), stream);

    expectNear(copyToCpuValues(first_snapshot, stream), {4.0f, 6.0f});
    expectNear(copyToCpuValues(second_snapshot, stream), {5.0f, 6.0f});
    expectNear(copyToCpuValues(third_snapshot, stream), {8.0f, 12.0f});
}

TEST(ExpressionGraphConditionalOps, HostRuntimeScalarFeedsConditionalDynamicGemmScale) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto lhs = Expression::input("lhs", DataType::FP32, DataType::FP32);
    auto rhs = Expression::input("rhs", DataType::FP32, DataType::FP32);
    auto addend = Expression::input("addend", DataType::FP32, DataType::FP32);
    auto alpha = Expression::runtimeScalar("alpha", DataType::FP32, DataType::FP32);
    auto beta = Expression::constantScalar(0.0);
    auto predicate = Expression::input("predicate_value", DataType::FP32, DataType::FP32)
                         .greaterThan(Expression::constantScalar(0.0));
    Expression gemm = Expression::gemm(lhs, rhs, addend, alpha, beta, false, false, false, DataType::FP32, DataType::FP32);
    Outputs conditional = Outputs::conditional(
        predicate,
        Expression::outputs({{"y", gemm}}),
        Expression::outputs({{"y", lhs}}));

    FusedEquation equation = FusedEquation::compile(conditional.physicalOutputs(), 0);
    Tensor lhs_tensor = makeGpuTensor({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}, stream);
    Tensor rhs_tensor = makeGpuTensor({2, 2}, {2.0f, 0.0f, 0.0f, 3.0f}, stream);
    Tensor addend_tensor = makeGpuTensor({2, 2}, {0.0f, 0.0f, 0.0f, 0.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);

    StampedExecutionPlan plan = equation.stamp(
        {{"lhs", lhs_tensor}, {"rhs", rhs_tensor}, {"addend", addend_tensor}, {"predicate_value", positive}}, stream);
    EXPECT_EQ(plan.runtimeScalarNames(), (std::unordered_set<std::string>{"alpha"}));

    plan.run({{"alpha", 2.0f}});
    expectNear(copyToCpuValues(plan.output("y"), stream), {4.0f, 12.0f, 12.0f, 24.0f});
    plan.run({{"alpha", -1.0f}});
    expectNear(copyToCpuValues(plan.output("y"), stream), {-2.0f, -6.0f, -6.0f, -12.0f});
}

TEST(ExpressionGraphConditionalOps, NestedConditionalExecutionRunsSelectedBranch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto outer_predicate = Expression::input("outer_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    auto inner_predicate = Expression::input("inner_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    Outputs inner = Outputs::conditional(
        inner_predicate,
        Expression::outputs({{"y", x * Expression::constantScalar(2.0)}}),
        Expression::outputs({{"y", x * Expression::constantScalar(3.0)}}));
    Outputs forward = Outputs::conditional(
        outer_predicate,
        inner,
        Expression::outputs({{"y", x * Expression::constantScalar(4.0)}}));

    FusedEquation equation = FusedEquation::compile(forward.physicalOutputs(), 0);
    Tensor x_tensor = makeGpuTensor({2}, {5.0f, 7.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    StampedExecutionPlan inner_then = equation.stamp(
        {{"x", x_tensor}, {"outer_predicate", positive}, {"inner_predicate", positive}}, stream);
    inner_then.run();
    expectNear(copyToCpuValues(inner_then.output("y"), stream), {10.0f, 14.0f});

    StampedExecutionPlan inner_else = equation.stamp(
        {{"x", x_tensor}, {"outer_predicate", positive}, {"inner_predicate", negative}}, stream);
    inner_else.run();
    expectNear(copyToCpuValues(inner_else.output("y"), stream), {15.0f, 21.0f});

    StampedExecutionPlan outer_else = equation.stamp(
        {{"x", x_tensor}, {"outer_predicate", negative}, {"inner_predicate", positive}}, stream);
    outer_else.run();
    expectNear(copyToCpuValues(outer_else.output("y"), stream), {20.0f, 28.0f});
}

TEST(ExpressionGraphConditionalOps, BuildBackwardOutputsRecursesThroughNestedConditionals) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x = Expression::input("x", DataType::FP32, DataType::FP32);
    auto outer_predicate = Expression::input("outer_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    auto inner_predicate = Expression::input("inner_predicate", DataType::FP32, DataType::FP32)
                               .greaterThan(Expression::constantScalar(0.0));
    Outputs inner = Outputs::conditional(
        inner_predicate,
        Expression::outputs({{"y", x * Expression::constantScalar(2.0)}}),
        Expression::outputs({{"y", x * Expression::constantScalar(3.0)}}));
    Outputs forward = Outputs::conditional(
        outer_predicate,
        inner,
        Expression::outputs({{"y", x * Expression::constantScalar(4.0)}}));

    const std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims = {
        {"x", {2}},
        {"outer_predicate", {1}},
        {"inner_predicate", {1}},
    };
    BackwardBuildResult backward_build = buildBackwardOutputsWithForwardValueRequirements(
        forward.physicalOutputs(),
        {"x"},
        std::unordered_map<std::string, std::string>{{"y", "dy"}},
        std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
        forward_input_dims);
    PhysicalOutputs& backward = backward_build.outputs;
    ASSERT_TRUE(backward.isConditional());
    ASSERT_TRUE(backward.conditional->then_branch.isConditional());

    FusedEquation backward_equation =
        FusedEquation::compile(forward.physicalOutputs(), 0).compileBackward({"x"}, "dy");
    Tensor x_tensor = makeGpuTensor({2}, {5.0f, 7.0f}, stream);
    Tensor dy = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor positive = makeGpuTensor({1}, {1.0f}, stream);
    Tensor negative = makeGpuTensor({1}, {-1.0f}, stream);

    auto [inner_then_forward, inner_then] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"outer_predicate", positive}, {"inner_predicate", positive}, {"dy", dy}}, stream);
    inner_then_forward.run();
    inner_then.run();
    expectNear(copyToCpuValues(inner_then.output("x_grad"), stream), {2.0f, 4.0f});

    auto [inner_else_forward, inner_else] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"outer_predicate", positive}, {"inner_predicate", negative}, {"dy", dy}}, stream);
    inner_else_forward.run();
    inner_else.run();
    expectNear(copyToCpuValues(inner_else.output("x_grad"), stream), {3.0f, 6.0f});

    auto [outer_else_forward, outer_else] = backward_equation.stampForwardBackwardPair(
        {{"x", x_tensor}, {"outer_predicate", negative}, {"inner_predicate", positive}, {"dy", dy}}, stream);
    outer_else_forward.run();
    outer_else.run();
    expectNear(copyToCpuValues(outer_else.output("x_grad"), stream), {4.0f, 8.0f});
}

TEST(ExpressionGraphConditionalOps, NestedConditionalDefinitionRoundTripsAndTamperingIsRejected) {
    auto x = Expression::input("x");
    auto outer_predicate = Expression::input("outer_predicate").greaterThan(Expression::constantScalar(0.0));
    auto inner_predicate = Expression::input("inner_predicate").greaterThan(Expression::constantScalar(0.0));

    Outputs inner = Outputs::conditional(
        inner_predicate,
        Expression::outputs({{"y", x + Expression::constantScalar(2.0)}, {"z", x * Expression::constantScalar(3.0)}}),
        Expression::outputs({{"y", x - Expression::constantScalar(2.0)}, {"z", x * Expression::constantScalar(4.0)}}));
    Outputs outer = Outputs::conditional(
        outer_predicate,
        inner,
        Expression::outputs({{"y", x + Expression::constantScalar(10.0)}, {"z", x * Expression::constantScalar(5.0)}}));

    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(outer);
    nlohmann::json payload = definition.architectureJson();
    ASSERT_TRUE(payload.at("conditional").at("then_branch").contains("conditional"));

    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    EXPECT_TRUE(loaded.outputs.isConditional());
    ASSERT_TRUE(loaded.outputs.conditional->then_branch.isConditional());
    EXPECT_EQ(loaded.expected_input_names, definition.expected_input_names);
    EXPECT_EQ(loaded.expected_output_names, (std::vector<std::string>{"y", "z"}));
    EXPECT_EQ(loaded.architectureJson(), payload);

    nlohmann::json tampered = payload;
    auto& nested_then_nodes = tampered["conditional"]["then_branch"]["conditional"]["then_branch"]["nodes"];
    bool changed_scalar = false;
    for (auto& node : nested_then_nodes) {
        if (node.at("op").get<std::string>() == "scalar_fp") {
            node["scalar_fp"] = 1234.0f;
            changed_scalar = true;
            break;
        }
    }
    ASSERT_TRUE(changed_scalar);
    EXPECT_THROW((void)ExpressionDefinition::deserialize(tampered), std::runtime_error);

    nlohmann::json unsupported_cuda = payload;
    unsupported_cuda["conditional"]["then_branch"]["cuda_kernels"] = nlohmann::json::array({nlohmann::json::object()});
    EXPECT_THROW((void)ExpressionDefinition::deserialize(unsupported_cuda), std::runtime_error);
}

TEST(ExpressionGraphConditionalOps, OutputInferenceRequiresMatchingConditionalBranchShapesAndDTypes) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);

    auto x_expr = Expression::input("x", DataType::FP32, DataType::FP32);
    auto predicate = x_expr.reduce_sum().greaterThan(Expression::constantScalar(0.0));

    Outputs compatible = Outputs::conditional(
        predicate,
        Expression::outputs({{"y", x_expr + Expression::constantScalar(1.0)}}),
        Expression::outputs({{"y", x_expr - Expression::constantScalar(1.0)}}));
    FusedEquation compatible_equation = FusedEquation::compile(compatible.physicalOutputs(), 0);
    EXPECT_EQ(compatible_equation.getOutputShapes({{"x", x}}).at("y"), (std::vector<uint64_t>{2, 3}));
    EXPECT_EQ(compatible_equation.getOutputDataTypes({{"x", x}}).at("y"), DataType::FP32);

    Outputs shape_mismatch = Outputs::conditional(
        predicate,
        Expression::outputs({{"y", x_expr}}),
        Expression::outputs({{"y", x_expr.reshape({6})}}));
    FusedEquation shape_mismatch_equation = FusedEquation::compile(shape_mismatch.physicalOutputs(), 0);
    EXPECT_THROW((void)shape_mismatch_equation.getOutputShapes({{"x", x}}), std::runtime_error);

    Outputs dtype_mismatch = Outputs::conditional(
        predicate,
        Expression::outputs({{"y", x_expr}}),
        Expression::outputs({{"y", x_expr.cast(DataType::FP16)}}));
    FusedEquation dtype_mismatch_equation = FusedEquation::compile(dtype_mismatch.physicalOutputs(), 0);
    EXPECT_THROW((void)dtype_mismatch_equation.getOutputDataTypes({{"x", x}}), std::runtime_error);

    Outputs non_scalar_predicate = Outputs::conditional(
        x_expr.greaterThan(Expression::constantScalar(0.0)),
        Expression::outputs({{"y", x_expr}}),
        Expression::outputs({{"y", x_expr}}));
    FusedEquation non_scalar_predicate_equation = FusedEquation::compile(non_scalar_predicate.physicalOutputs(), 0);
    EXPECT_THROW((void)non_scalar_predicate_equation.getOutputShapes({{"x", x}}), std::runtime_error);

    Outputs non_boolean_predicate = Outputs::conditional(
        x_expr.reduce_sum(),
        Expression::outputs({{"y", x_expr}}),
        Expression::outputs({{"y", x_expr}}));
    FusedEquation non_boolean_predicate_equation = FusedEquation::compile(non_boolean_predicate.physicalOutputs(), 0);
    EXPECT_THROW((void)non_boolean_predicate_equation.getOutputDataTypes({{"x", x}}), std::runtime_error);
}

TEST(ExpressionGraphConditionalOps, RunsThenAndElseBranchesWithDeviceScalarPredicate) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x_expr = Expression::input("x");
    auto predicate = Expression::input("predicate_value").greaterThan(Expression::constantScalar(0.0));
    Outputs conditional = Outputs::conditional(predicate,
                                               Expression::outputs({{"y", x_expr + Expression::constantScalar(10.0)}}),
                                               Expression::outputs({{"y", x_expr - Expression::constantScalar(10.0)}}));
    ExpressionDefinition loaded =
        ExpressionDefinition::deserialize(ExpressionDefinition::fromOutputs(conditional).architectureJson());
    FusedEquation equation = FusedEquation::compile(loaded.outputs, 0);

    Tensor x = makeGpuTensor({4}, {1.0f, 2.0f, 3.0f, 4.0f}, stream);

    Tensor true_predicate = makeGpuTensor({1}, {1.0f}, stream);
    StampedExecutionPlan true_plan = equation.stamp({{"x", x}, {"predicate_value", true_predicate}}, stream);
    EXPECT_EQ(true_plan.stageKindNames(), (std::vector<std::string>{"Conditional"}));
    true_plan.run();
    expectNear(copyToCpuValues(true_plan.output("y"), stream), {11.0f, 12.0f, 13.0f, 14.0f});

    Tensor false_predicate = makeGpuTensor({1}, {-1.0f}, stream);
    StampedExecutionPlan false_plan = equation.stamp({{"x", x}, {"predicate_value", false_predicate}}, stream);
    EXPECT_EQ(false_plan.stageKindNames(), (std::vector<std::string>{"Conditional"}));
    false_plan.run();
    expectNear(copyToCpuValues(false_plan.output("y"), stream), {-9.0f, -8.0f, -7.0f, -6.0f});
}

TEST(ExpressionGraphConditionalOps, MultiOutputBranchesShareFinalOutputTensorsAndSelectCorrectBranch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x_expr = Expression::input("x");
    auto predicate = Expression::input("predicate_value").greaterThan(Expression::constantScalar(0.0));
    Outputs then_outputs = Expression::outputs({
        {"sum", x_expr + Expression::constantScalar(5.0)},
        {"scaled", x_expr * Expression::constantScalar(2.0)},
    });
    Outputs else_outputs = Expression::outputs({
        {"sum", x_expr - Expression::constantScalar(5.0)},
        {"scaled", x_expr * Expression::constantScalar(3.0)},
    });
    FusedEquation equation = FusedEquation::compile(Outputs::conditional(predicate, then_outputs, else_outputs).physicalOutputs(), 0);

    Tensor x = makeGpuTensor({3}, {1.0f, 2.0f, 3.0f}, stream);
    Tensor true_predicate = makeGpuTensor({1}, {1.0f}, stream);
    StampedExecutionPlan true_plan = equation.stamp({{"x", x}, {"predicate_value", true_predicate}}, stream);
    true_plan.run();
    expectNear(copyToCpuValues(true_plan.output("sum"), stream), {6.0f, 7.0f, 8.0f});
    expectNear(copyToCpuValues(true_plan.output("scaled"), stream), {2.0f, 4.0f, 6.0f});

    Tensor false_predicate = makeGpuTensor({1}, {-1.0f}, stream);
    StampedExecutionPlan false_plan = equation.stamp({{"x", x}, {"predicate_value", false_predicate}}, stream);
    false_plan.run();
    expectNear(copyToCpuValues(false_plan.output("sum"), stream), {-4.0f, -3.0f, -2.0f});
    expectNear(copyToCpuValues(false_plan.output("scaled"), stream), {3.0f, 6.0f, 9.0f});
}

TEST(ExpressionGraphConditionalOps, StampRejectsNonBooleanPredicateOutput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x_expr = Expression::input("x");
    Outputs conditional = Outputs::conditional(Expression::input("predicate_value"),
                                               Expression::outputs({{"y", x_expr + Expression::constantScalar(1.0)}}),
                                               Expression::outputs({{"y", x_expr - Expression::constantScalar(1.0)}}));
    FusedEquation equation = FusedEquation::compile(conditional.physicalOutputs(), 0);

    Tensor x = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor predicate = makeGpuTensor({1}, {1.0f}, stream);
    EXPECT_THROW((void)equation.stamp({{"x", x}, {"predicate_value", predicate}}, stream), std::runtime_error);
}

TEST(ExpressionGraphConditionalOps, StampRejectsNonScalarPredicateOutput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    auto x_expr = Expression::input("x");
    auto predicate = Expression::input("predicate_value").greaterThan(Expression::constantScalar(0.0));
    Outputs conditional = Outputs::conditional(predicate,
                                               Expression::outputs({{"y", x_expr + Expression::constantScalar(1.0)}}),
                                               Expression::outputs({{"y", x_expr - Expression::constantScalar(1.0)}}));
    FusedEquation equation = FusedEquation::compile(conditional.physicalOutputs(), 0);

    Tensor x = makeGpuTensor({2}, {1.0f, 2.0f}, stream);
    Tensor predicate_values = makeGpuTensor({2}, {1.0f, -1.0f}, stream);
    EXPECT_THROW((void)equation.stamp({{"x", x}, {"predicate_value", predicate_values}}, stream), std::runtime_error);
}

TEST(ExpressionRoundingOps, LowerToUnaryExpressionNodes) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::CEIL, x.ceil()},
        {ExprOp::FLOOR, x.floor()},
        {ExprOp::ROUND, x.round()},
        {ExprOp::TRUNC, x.trunc()},
    };

    for (const auto& [expectedOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& node = outputNode(outputs);
        EXPECT_EQ(node.op, expectedOp);
        ASSERT_NE(node.lhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(node.lhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionRoundingOps, StayInSingleFusedStage) {
    auto x = Expression::input("x");
    auto y = x.ceil() + x.floor() + x.round() + x.trunc();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32});

    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionRoundingOps, AutodiffRejectsNondifferentiableRoundingOps) {
    auto x = Expression::input("x");

    const std::vector<Expression> cases = {x.ceil(), x.floor(), x.round(), x.trunc()};
    for (const auto& expr : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        EXPECT_THROW((void)buildSelfContainedBackwardOutputs(outputs, {"x"}), std::runtime_error);
    }
}

TEST(ExpressionRoundingOps, CeilProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({3, 4}, {-2.7f, -2.5f, -2.1f, -1.0f, -0.5f, -0.1f, 0.0f, 0.1f, 0.5f, 1.5f, 2.1f, 2.7f}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").ceil()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{3, 4}));
    expectNear(copyToCpuValues(y, stream), {-2.0f, -2.0f, -2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 3.0f, 3.0f});
}

TEST(ExpressionRoundingOps, FloorProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({3, 4}, {-2.7f, -2.5f, -2.1f, -1.0f, -0.5f, -0.1f, 0.0f, 0.1f, 0.5f, 1.5f, 2.1f, 2.7f}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").floor()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{3, 4}));
    expectNear(copyToCpuValues(y, stream), {-3.0f, -3.0f, -3.0f, -1.0f, -1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 2.0f});
}

TEST(ExpressionRoundingOps, RoundProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({3, 4}, {-2.7f, -2.5f, -2.1f, -1.0f, -0.5f, -0.1f, 0.0f, 0.1f, 0.5f, 1.5f, 2.1f, 2.7f}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").round()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{3, 4}));
    expectNear(copyToCpuValues(y, stream), {-3.0f, -3.0f, -2.0f, -1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 2.0f, 3.0f});
}

TEST(ExpressionRoundingOps, TruncProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({3, 4}, {-2.7f, -2.5f, -2.1f, -1.0f, -0.5f, -0.1f, 0.0f, 0.1f, 0.5f, 1.5f, 2.1f, 2.7f}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").trunc()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{3, 4}));
    expectNear(copyToCpuValues(y, stream), {-2.0f, -2.0f, -2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 2.0f});
}

TEST(ExpressionTrigOps, PrimitiveCircularTrigOpsLowerToUnaryExpressionNodes) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::SIN, x.sin()},
        {ExprOp::COS, x.cos()},
        {ExprOp::TAN, x.tan()},
        {ExprOp::ASIN, x.asin()},
        {ExprOp::ACOS, x.acos()},
        {ExprOp::ATAN, x.atan()},
    };

    for (const auto& [expectedOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& node = outputNode(outputs);
        EXPECT_EQ(node.op, expectedOp);
        ASSERT_NE(node.lhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(node.lhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionTrigOps, ReciprocalCircularTrigHelpersLowerToDocumentedCompositeGraphs) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::SIN, x.csc()},
        {ExprOp::COS, x.sec()},
        {ExprOp::TAN, x.cot()},
    };

    for (const auto& [expectedInnerOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& divNode = outputNode(outputs);
        ASSERT_EQ(divNode.op, ExprOp::DIV);
        ASSERT_NE(divNode.lhs, UINT32_MAX);
        ASSERT_NE(divNode.rhs, UINT32_MAX);

        const ExprNode& numeratorNode = outputs.expr->nodes.at(divNode.lhs);
        ASSERT_EQ(numeratorNode.op, ExprOp::SCALAR_FP);
        EXPECT_DOUBLE_EQ(numeratorNode.scalar_fp, 1.0);

        const ExprNode& innerNode = outputs.expr->nodes.at(divNode.rhs);
        ASSERT_EQ(innerNode.op, expectedInnerOp);
        ASSERT_NE(innerNode.lhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(innerNode.lhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionTrigOps, InverseReciprocalCircularTrigHelpersLowerToDocumentedCompositeGraphs) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::ASIN, x.acsc()},
        {ExprOp::ACOS, x.asec()},
        {ExprOp::ATAN, x.acot()},
    };

    for (const auto& [expectedRootOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& rootNode = outputNode(outputs);
        ASSERT_EQ(rootNode.op, expectedRootOp);
        ASSERT_NE(rootNode.lhs, UINT32_MAX);

        const ExprNode& divNode = outputs.expr->nodes.at(rootNode.lhs);
        ASSERT_EQ(divNode.op, ExprOp::DIV);
        ASSERT_NE(divNode.lhs, UINT32_MAX);
        ASSERT_NE(divNode.rhs, UINT32_MAX);

        const ExprNode& numeratorNode = outputs.expr->nodes.at(divNode.lhs);
        ASSERT_EQ(numeratorNode.op, ExprOp::SCALAR_FP);
        EXPECT_DOUBLE_EQ(numeratorNode.scalar_fp, 1.0);
        EXPECT_EQ(outputs.expr->nodes.at(divNode.rhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionTrigOps, CircularTrigOpsStayInSingleFusedStage) {
    auto x = Expression::input("x");
    auto y = x.sin() + x.cos() + x.tan() + x.asin() + x.acos() + x.atan() + x.csc() + x.sec() + x.cot() + x.acsc() + x.asec() + x.acot();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32});

    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionTrigOps, CircularTrigPrimitiveAutodiffRulesAreSupported) {
    auto x = Expression::input("x");
    auto y = x.sin() + x.cos() + x.tan() + x.asin() + x.acos() + x.atan();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    EXPECT_NO_THROW((void)buildBackwardOutputsWithForwardValueRequirements(outputs, {"x"}));
}

TEST(ExpressionTrigOps, CircularTrigPrimitiveBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::vector<float> small_values = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    const std::vector<float> small_upstream = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.5f, -0.75f};

    expectUnaryBackwardValues(
        "sin",
        small_values,
        small_upstream,
        [](const Expression& x) { return x.sin(); },
        expectedElementwiseGradient(small_values, small_upstream, [](double v) { return std::cos(v); }),
        2.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "cos",
        small_values,
        small_upstream,
        [](const Expression& x) { return x.cos(); },
        expectedElementwiseGradient(small_values, small_upstream, [](double v) { return -std::sin(v); }),
        2.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "tan",
        small_values,
        small_upstream,
        [](const Expression& x) { return x.tan(); },
        expectedElementwiseGradient(small_values,
                                    small_upstream,
                                    [](double v) {
                                        const double c = std::cos(v);
                                        return 1.0 / (c * c);
                                    }),
        3.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "asin",
        small_values,
        small_upstream,
        [](const Expression& x) { return x.asin(); },
        expectedElementwiseGradient(small_values, small_upstream, [](double v) { return 1.0 / std::sqrt(1.0 - v * v); }),
        3.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "acos",
        small_values,
        small_upstream,
        [](const Expression& x) { return x.acos(); },
        expectedElementwiseGradient(small_values, small_upstream, [](double v) { return -1.0 / std::sqrt(1.0 - v * v); }),
        3.0e-5f,
        stream);

    const std::vector<float> atan_values = {-3.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 3.0f};
    const std::vector<float> atan_upstream = {0.25f, -1.0f, 2.0f, -3.0f, 1.5f, -0.5f, 4.0f};
    expectUnaryBackwardValues(
        "atan",
        atan_values,
        atan_upstream,
        [](const Expression& x) { return x.atan(); },
        expectedElementwiseGradient(atan_values, atan_upstream, [](double v) { return 1.0 / (1.0 + v * v); }),
        2.0e-5f,
        stream);
}

TEST(ExpressionTrigOps, ReciprocalCircularTrigBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::vector<float> reciprocal_values = {-1.25f, -0.75f, -0.25f, 0.25f, 0.75f, 1.25f};
    const std::vector<float> reciprocal_upstream = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.5f};

    expectUnaryBackwardValues(
        "csc",
        reciprocal_values,
        reciprocal_upstream,
        [](const Expression& x) { return x.csc(); },
        expectedElementwiseGradient(reciprocal_values,
                                    reciprocal_upstream,
                                    [](double v) {
                                        const double s = std::sin(v);
                                        return -std::cos(v) / (s * s);
                                    }),
        5.0e-4f,
        stream);
    expectUnaryBackwardValues(
        "sec",
        reciprocal_values,
        reciprocal_upstream,
        [](const Expression& x) { return x.sec(); },
        expectedElementwiseGradient(reciprocal_values,
                                    reciprocal_upstream,
                                    [](double v) {
                                        const double c = std::cos(v);
                                        return std::sin(v) / (c * c);
                                    }),
        5.0e-4f,
        stream);
    expectUnaryBackwardValues(
        "cot",
        reciprocal_values,
        reciprocal_upstream,
        [](const Expression& x) { return x.cot(); },
        expectedElementwiseGradient(reciprocal_values,
                                    reciprocal_upstream,
                                    [](double v) {
                                        const double s = std::sin(v);
                                        return -1.0 / (s * s);
                                    }),
        5.0e-4f,
        stream);

    const std::vector<float> inverse_reciprocal_values = {-4.0f, -2.0f, -1.25f, 1.25f, 2.0f, 4.0f};
    const std::vector<float> inverse_reciprocal_upstream = {-1.0f, 0.5f, -2.0f, 3.0f, -0.75f, 1.25f};
    expectUnaryBackwardValues(
        "acsc",
        inverse_reciprocal_values,
        inverse_reciprocal_upstream,
        [](const Expression& x) { return x.acsc(); },
        expectedElementwiseGradient(inverse_reciprocal_values,
                                    inverse_reciprocal_upstream,
                                    [](double v) { return (-1.0 / (v * v)) / std::sqrt(1.0 - 1.0 / (v * v)); }),
        2.0e-4f,
        stream);
    expectUnaryBackwardValues(
        "asec",
        inverse_reciprocal_values,
        inverse_reciprocal_upstream,
        [](const Expression& x) { return x.asec(); },
        expectedElementwiseGradient(inverse_reciprocal_values,
                                    inverse_reciprocal_upstream,
                                    [](double v) { return (1.0 / (v * v)) / std::sqrt(1.0 - 1.0 / (v * v)); }),
        2.0e-4f,
        stream);

    const std::vector<float> acot_values = {-4.0f, -2.0f, -0.5f, 0.5f, 2.0f, 4.0f};
    const std::vector<float> acot_upstream = {1.25f, -0.75f, 3.0f, -2.0f, 0.5f, -1.0f};
    expectUnaryBackwardValues(
        "acot",
        acot_values,
        acot_upstream,
        [](const Expression& x) { return x.acot(); },
        expectedElementwiseGradient(acot_values, acot_upstream, [](double v) { return -1.0 / (1.0 + v * v); }),
        2.0e-4f,
        stream);
}

TEST(ExpressionTrigOps, SinProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").sin()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::sin(v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, CosProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").cos()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::cos(v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, TanProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.75f, -0.5f, -0.25f, 0.25f, 0.5f, 0.75f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").tan()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::tan(v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, AsinProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").asin()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::asin(v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, AcosProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").acos()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::acos(v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, AtanProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-3.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 3.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").atan()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::atan(v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, CscProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-1.25f, -0.75f, -0.25f, 0.25f, 0.75f, 1.25f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").csc()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return 1.0 / std::sin(v); }), 2.0e-5f);
}

TEST(ExpressionTrigOps, SecProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-1.25f, -0.75f, -0.25f, 0.25f, 0.75f, 1.25f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").sec()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return 1.0 / std::cos(v); }), 2.0e-5f);
}

TEST(ExpressionTrigOps, CotProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-1.25f, -0.75f, -0.25f, 0.25f, 0.75f, 1.25f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").cot()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return 1.0 / std::tan(v); }), 2.0e-5f);
}

TEST(ExpressionTrigOps, AcscProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-4.0f, -2.0f, -1.25f, 1.25f, 2.0f, 4.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").acsc()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::asin(1.0 / v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, AsecProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-4.0f, -2.0f, -1.25f, 1.25f, 2.0f, 4.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").asec()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::acos(1.0 / v); }), 1.0e-5f);
}

TEST(ExpressionTrigOps, AcotProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-4.0f, -2.0f, -0.5f, 0.5f, 2.0f, 4.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").acot()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::atan(1.0 / v); }), 1.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, PrimitiveHyperbolicTrigOpsLowerToUnaryExpressionNodes) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::SINH, x.sinh()},
        {ExprOp::COSH, x.cosh()},
        {ExprOp::ASINH, x.asinh()},
        {ExprOp::ACOSH, x.acosh()},
        {ExprOp::ATANH, x.atanh()},
    };

    for (const auto& [expectedOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& node = outputNode(outputs);
        EXPECT_EQ(node.op, expectedOp);
        ASSERT_NE(node.lhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(node.lhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionHyperbolicTrigOps, ReciprocalHyperbolicTrigHelpersLowerToDocumentedCompositeGraphs) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::SINH, x.csch()},
        {ExprOp::COSH, x.sech()},
        {ExprOp::TANH, x.coth()},
    };

    for (const auto& [expectedInnerOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& divNode = outputNode(outputs);
        ASSERT_EQ(divNode.op, ExprOp::DIV);
        ASSERT_NE(divNode.lhs, UINT32_MAX);
        ASSERT_NE(divNode.rhs, UINT32_MAX);

        const ExprNode& numeratorNode = outputs.expr->nodes.at(divNode.lhs);
        ASSERT_EQ(numeratorNode.op, ExprOp::SCALAR_FP);
        EXPECT_DOUBLE_EQ(numeratorNode.scalar_fp, 1.0);

        const ExprNode& innerNode = outputs.expr->nodes.at(divNode.rhs);
        ASSERT_EQ(innerNode.op, expectedInnerOp);
        ASSERT_NE(innerNode.lhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(innerNode.lhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionHyperbolicTrigOps, InverseReciprocalHyperbolicTrigHelpersLowerToDocumentedCompositeGraphs) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::ASINH, x.acsch()},
        {ExprOp::ACOSH, x.asech()},
        {ExprOp::ATANH, x.acoth()},
    };

    for (const auto& [expectedRootOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& rootNode = outputNode(outputs);
        ASSERT_EQ(rootNode.op, expectedRootOp);
        ASSERT_NE(rootNode.lhs, UINT32_MAX);

        const ExprNode& divNode = outputs.expr->nodes.at(rootNode.lhs);
        ASSERT_EQ(divNode.op, ExprOp::DIV);
        ASSERT_NE(divNode.lhs, UINT32_MAX);
        ASSERT_NE(divNode.rhs, UINT32_MAX);

        const ExprNode& numeratorNode = outputs.expr->nodes.at(divNode.lhs);
        ASSERT_EQ(numeratorNode.op, ExprOp::SCALAR_FP);
        EXPECT_DOUBLE_EQ(numeratorNode.scalar_fp, 1.0);
        EXPECT_EQ(outputs.expr->nodes.at(divNode.rhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionHyperbolicTrigOps, HyperbolicTrigOpsStayInSingleFusedStage) {
    auto x = Expression::input("x");
    auto y = x.sinh() + x.cosh() + x.tanh() + x.asinh() + x.acosh() + x.atanh() + x.csch() + x.sech() + x.coth() + x.acsch() + x.asech() +
             x.acoth();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32});

    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionHyperbolicTrigOps, HyperbolicTrigPrimitiveAutodiffRulesAreSupported) {
    auto x = Expression::input("x");
    auto y = x.sinh() + x.cosh() + x.asinh() + x.acosh() + x.atanh();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    EXPECT_NO_THROW((void)buildBackwardOutputsWithForwardValueRequirements(outputs, {"x"}));
}

TEST(ExpressionHyperbolicTrigOps, HyperbolicTrigPrimitiveBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::vector<float> values = {-2.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 2.0f};
    const std::vector<float> upstream = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.5f, -0.75f};

    expectUnaryBackwardValues(
        "sinh",
        values,
        upstream,
        [](const Expression& x) { return x.sinh(); },
        expectedElementwiseGradient(values, upstream, [](double v) { return std::cosh(v); }),
        4.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "cosh",
        values,
        upstream,
        [](const Expression& x) { return x.cosh(); },
        expectedElementwiseGradient(values, upstream, [](double v) { return std::sinh(v); }),
        4.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "tanh",
        values,
        upstream,
        [](const Expression& x) { return x.tanh(); },
        expectedElementwiseGradient(values,
                                    upstream,
                                    [](double v) {
                                        const double t = std::tanh(v);
                                        return 1.0 - t * t;
                                    }),
        4.0e-5f,
        stream);

    const std::vector<float> asinh_values = {-8.0f, -2.0f, -0.25f, 0.0f, 0.25f, 2.0f, 8.0f};
    const std::vector<float> asinh_upstream = {-1.0f, 0.5f, -2.0f, 3.0f, -0.75f, 1.25f, 2.0f};
    expectUnaryBackwardValues(
        "asinh",
        asinh_values,
        asinh_upstream,
        [](const Expression& x) { return x.asinh(); },
        expectedElementwiseGradient(asinh_values, asinh_upstream, [](double v) { return 1.0 / std::sqrt(v * v + 1.0); }),
        4.0e-5f,
        stream);

    const std::vector<float> acosh_values = {1.125f, 1.5f, 2.0f, 4.0f, 8.0f};
    const std::vector<float> acosh_upstream = {1.0f, -2.0f, 0.5f, -0.75f, 1.25f};
    expectUnaryBackwardValues(
        "acosh",
        acosh_values,
        acosh_upstream,
        [](const Expression& x) { return x.acosh(); },
        expectedElementwiseGradient(acosh_values, acosh_upstream, [](double v) { return 1.0 / (std::sqrt(v - 1.0) * std::sqrt(v + 1.0)); }),
        6.0e-5f,
        stream);

    const std::vector<float> atanh_values = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    const std::vector<float> atanh_upstream = {0.25f, -1.0f, 2.0f, -3.0f, 1.5f, -0.5f, 4.0f};
    expectUnaryBackwardValues(
        "atanh",
        atanh_values,
        atanh_upstream,
        [](const Expression& x) { return x.atanh(); },
        expectedElementwiseGradient(atanh_values, atanh_upstream, [](double v) { return 1.0 / (1.0 - v * v); }),
        5.0e-5f,
        stream);
}

TEST(ExpressionHyperbolicTrigOps, ReciprocalHyperbolicTrigBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::vector<float> reciprocal_values = {-2.0f, -1.0f, -0.5f, 0.5f, 1.0f, 2.0f};
    const std::vector<float> reciprocal_upstream = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.5f};

    expectUnaryBackwardValues(
        "csch",
        reciprocal_values,
        reciprocal_upstream,
        [](const Expression& x) { return x.csch(); },
        expectedElementwiseGradient(reciprocal_values,
                                    reciprocal_upstream,
                                    [](double v) {
                                        const double s = std::sinh(v);
                                        return -std::cosh(v) / (s * s);
                                    }),
        8.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "coth",
        reciprocal_values,
        reciprocal_upstream,
        [](const Expression& x) { return x.coth(); },
        expectedElementwiseGradient(reciprocal_values,
                                    reciprocal_upstream,
                                    [](double v) {
                                        const double s = std::sinh(v);
                                        return -1.0 / (s * s);
                                    }),
        8.0e-5f,
        stream);

    const std::vector<float> sech_values = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f};
    const std::vector<float> sech_upstream = {-1.0f, 0.5f, -2.0f, 3.0f, -0.75f, 1.25f, 2.0f};
    expectUnaryBackwardValues(
        "sech",
        sech_values,
        sech_upstream,
        [](const Expression& x) { return x.sech(); },
        expectedElementwiseGradient(sech_values,
                                    sech_upstream,
                                    [](double v) {
                                        const double c = std::cosh(v);
                                        return -std::sinh(v) / (c * c);
                                    }),
        6.0e-5f,
        stream);

    const std::vector<float> inverse_values = {-4.0f, -2.0f, -0.5f, 0.5f, 2.0f, 4.0f};
    const std::vector<float> inverse_upstream = {1.25f, -0.75f, 3.0f, -2.0f, 0.5f, -1.0f};
    expectUnaryBackwardValues(
        "acsch",
        inverse_values,
        inverse_upstream,
        [](const Expression& x) { return x.acsch(); },
        expectedElementwiseGradient(
            inverse_values, inverse_upstream, [](double v) { return (-1.0 / (v * v)) / std::sqrt(1.0 + 1.0 / (v * v)); }),
        6.0e-5f,
        stream);

    const std::vector<float> asech_values = {0.125f, 0.25f, 0.5f, 0.75f};
    const std::vector<float> asech_upstream = {1.0f, -2.0f, 0.5f, -0.75f};
    expectUnaryBackwardValues(
        "asech",
        asech_values,
        asech_upstream,
        [](const Expression& x) { return x.asech(); },
        expectedElementwiseGradient(asech_values,
                                    asech_upstream,
                                    [](double v) {
                                        const double inv = 1.0 / v;
                                        return (-1.0 / (v * v)) / (std::sqrt(inv - 1.0) * std::sqrt(inv + 1.0));
                                    }),
        8.0e-5f,
        stream);

    const std::vector<float> acoth_values = {-4.0f, -2.0f, -1.25f, 1.25f, 2.0f, 4.0f};
    const std::vector<float> acoth_upstream = {-1.0f, 0.5f, -2.0f, 3.0f, -0.75f, 1.25f};
    expectUnaryBackwardValues(
        "acoth",
        acoth_values,
        acoth_upstream,
        [](const Expression& x) { return x.acoth(); },
        expectedElementwiseGradient(acoth_values, acoth_upstream, [](double v) { return -1.0 / (v * v - 1.0); }),
        8.0e-5f,
        stream);
}

TEST(ExpressionHyperbolicTrigOps, SinhProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-2.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 2.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").sinh()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::sinh(v); }), 2.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, CoshProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-2.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 2.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").cosh()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::cosh(v); }), 2.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, AsinhProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-8.0f, -2.0f, -0.25f, 0.0f, 0.25f, 2.0f, 8.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").asinh()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::asinh(v); }), 1.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, AcoshProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {1.0f, 1.125f, 1.5f, 2.0f, 4.0f, 8.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").acosh()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::acosh(v); }), 1.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, AtanhProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.75f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.75f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").atanh()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::atanh(v); }), 1.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, CschProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-2.0f, -1.0f, -0.5f, 0.5f, 1.0f, 2.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").csch()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return 1.0 / std::sinh(v); }), 2.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, SechProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").sech()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return 1.0 / std::cosh(v); }), 2.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, CothProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-2.0f, -1.0f, -0.5f, 0.5f, 1.0f, 2.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").coth()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return 1.0 / std::tanh(v); }), 2.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, AcschProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-4.0f, -2.0f, -0.5f, 0.5f, 2.0f, 4.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").acsch()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::asinh(1.0 / v); }), 1.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, AsechProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {0.125f, 0.25f, 0.5f, 0.75f, 1.0f};
    Tensor x = makeGpuTensor({5}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").asech()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{5}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::acosh(1.0 / v); }), 1.0e-5f);
}

TEST(ExpressionHyperbolicTrigOps, AcothProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-4.0f, -2.0f, -1.25f, 1.25f, 2.0f, 4.0f};
    Tensor x = makeGpuTensor({2, 3}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").acoth()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::atanh(1.0 / v); }), 1.0e-5f);
}

TEST(ExpressionErrorFunctionOps, PrimitiveErrorFunctionOpsLowerToUnaryExpressionNodes) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::ERF, x.erf()},
        {ExprOp::ERFC, x.erfc()},
        {ExprOp::ERFCX, x.erfcx()},
        {ExprOp::ERFINV, x.erfinv()},
        {ExprOp::ERFCINV, x.erfcinv()},
    };

    for (const auto& [expectedOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& node = outputNode(outputs);
        EXPECT_EQ(node.op, expectedOp);
        ASSERT_NE(node.lhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(node.lhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionErrorFunctionOps, ErrorFunctionOpsStayInSingleFusedStage) {
    auto x = Expression::input("x");
    auto y = x.erf() + x.erfc() + x.erfcx() + x.erfinv() + x.erfcinv();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32});

    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionErrorFunctionOps, ErrorFunctionPrimitiveAutodiffRulesAreSupported) {
    auto x = Expression::input("x");
    auto y = x.erf() + x.erfc() + x.erfcx() + x.erfinv() + x.erfcinv();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    EXPECT_NO_THROW((void)buildBackwardOutputsWithForwardValueRequirements(outputs, {"x"}));
}

TEST(ExpressionErrorFunctionOps, ErrorFunctionBackwardProducesExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr double two_over_sqrt_pi = 1.1283791670955126;
    constexpr double sqrt_pi_over_two = 0.8862269254527580;

    const std::vector<float> values = {-1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f};
    const std::vector<float> upstream = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.5f, -0.75f};

    expectUnaryBackwardValues(
        "erf",
        values,
        upstream,
        [](const Expression& x) { return x.erf(); },
        expectedElementwiseGradient(values, upstream, [two_over_sqrt_pi](double v) { return two_over_sqrt_pi * std::exp(-(v * v)); }),
        5.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "erfc",
        values,
        upstream,
        [](const Expression& x) { return x.erfc(); },
        expectedElementwiseGradient(values, upstream, [two_over_sqrt_pi](double v) { return -two_over_sqrt_pi * std::exp(-(v * v)); }),
        5.0e-5f,
        stream);
    expectUnaryBackwardValues(
        "erfcx",
        values,
        upstream,
        [](const Expression& x) { return x.erfcx(); },
        expectedElementwiseGradient(
            values, upstream, [two_over_sqrt_pi](double v) { return 2.0 * v * std::exp(v * v) * std::erfc(v) - two_over_sqrt_pi; }),
        1.0e-3f,
        stream);

    const std::vector<float> erfinv_values = {-0.9f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.9f};
    const std::vector<float> erfinv_upstream = {-1.0f, 0.5f, -2.0f, 3.0f, -0.75f, 1.25f, 2.0f};
    const std::vector<float> erfinv_outputs = {-1.163087154f, -0.476936276f, -0.225312055f, 0.0f, 0.225312055f, 0.476936276f, 1.163087154f};
    std::vector<float> erfinv_derivatives;
    erfinv_derivatives.reserve(erfinv_outputs.size());
    for (float inverse : erfinv_outputs) {
        erfinv_derivatives.push_back(static_cast<float>(sqrt_pi_over_two * std::exp(static_cast<double>(inverse) * inverse)));
    }
    expectUnaryBackwardValues(
        "erfinv",
        erfinv_values,
        erfinv_upstream,
        [](const Expression& x) { return x.erfinv(); },
        scaleDerivatives(erfinv_derivatives, erfinv_upstream),
        1.0e-4f,
        stream);

    const std::vector<float> erfcinv_values = {0.1f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.9f};
    const std::vector<float> erfcinv_upstream = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.5f, -0.75f, 1.25f};
    const std::vector<float> erfcinv_outputs = {
        1.163087154f, 0.813419848f, 0.476936276f, 0.225312055f, 0.0f, -0.225312055f, -0.476936276f, -1.163087154f};
    std::vector<float> erfcinv_derivatives;
    erfcinv_derivatives.reserve(erfcinv_outputs.size());
    for (float inverse : erfcinv_outputs) {
        erfcinv_derivatives.push_back(static_cast<float>(-sqrt_pi_over_two * std::exp(static_cast<double>(inverse) * inverse)));
    }
    expectUnaryBackwardValues(
        "erfcinv",
        erfcinv_values,
        erfcinv_upstream,
        [](const Expression& x) { return x.erfcinv(); },
        scaleDerivatives(erfcinv_derivatives, erfcinv_upstream),
        1.0e-4f,
        stream);
}

TEST(ExpressionErrorFunctionOps, ErfProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").erf()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::erf(v); }), 1.0e-5f);
}

TEST(ExpressionErrorFunctionOps, ErfcProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").erfc()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::erfc(v); }), 1.0e-5f);
}

TEST(ExpressionErrorFunctionOps, ErfcxProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").erfcx()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::exp(v * v) * std::erfc(v); }), 1.0e-4f);
}

TEST(ExpressionErrorFunctionOps, ErfinvProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.9f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 0.9f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").erfinv()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(
        copyToCpuValues(y, stream), {-1.163087154f, -0.476936276f, -0.225312055f, 0.0f, 0.225312055f, 0.476936276f, 1.163087154f}, 2.0e-5f);
}

TEST(ExpressionErrorFunctionOps, ErfcinvProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {0.1f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.9f};
    Tensor x = makeGpuTensor({2, 4}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").erfcinv()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 4}));
    expectNear(copyToCpuValues(y, stream),
               {1.163087154f, 0.813419848f, 0.476936276f, 0.225312055f, 0.0f, -0.225312055f, -0.476936276f, -1.163087154f},
               2.0e-5f);
}

TEST(ExpressionErrorFunctionOps, InverseErrorFunctionsRoundTripThroughForwardFunctions) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> erf_values = {-0.9f, -0.5f, -0.1f, 0.0f, 0.1f, 0.5f, 0.9f};
    Tensor erf_x = makeGpuTensor({7}, erf_values, stream);
    auto erf_outputs = Expression::outputs({{"y", Expression::input("x").erfinv().erf()}});
    Tensor erf_roundtrip = runExpressionOutput(erf_outputs, {{"x", erf_x}}, "y", stream);

    EXPECT_EQ(erf_roundtrip.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(erf_roundtrip, stream), erf_values, 2.0e-5f);

    const std::vector<float> erfc_values = {0.1f, 0.25f, 0.5f, 0.9f, 1.1f, 1.5f, 1.9f};
    Tensor erfc_x = makeGpuTensor({7}, erfc_values, stream);
    auto erfc_outputs = Expression::outputs({{"y", Expression::input("x").erfcinv().erfc()}});
    Tensor erfc_roundtrip = runExpressionOutput(erfc_outputs, {{"x", erfc_x}}, "y", stream);

    EXPECT_EQ(erfc_roundtrip.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(erfc_roundtrip, stream), erfc_values, 3.0e-5f);
}

TEST(ExpressionGammaFunctionOps, PrimitiveGammaFunctionOpsLowerToUnaryExpressionNodes) {
    auto x = Expression::input("x");

    const std::vector<std::pair<ExprOp, Expression>> cases = {
        {ExprOp::TGAMMA, x.tgamma()},
        {ExprOp::LGAMMA, x.lgamma()},
        {ExprOp::DIGAMMA, x.digamma()},
    };

    for (const auto& [expectedOp, expr] : cases) {
        auto outputs = Expression::outputs({{"y", expr}}).physicalOutputs();
        const ExprNode& node = outputNode(outputs);
        EXPECT_EQ(node.op, expectedOp);
        ASSERT_NE(node.lhs, UINT32_MAX);
        EXPECT_EQ(outputs.expr->nodes.at(node.lhs).op, ExprOp::INPUT);
    }
}

TEST(ExpressionAutoDiffShapeSpecialization, RuntimeScalarsDoNotRequireTensorDimensions) {
    Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    Expression scale = Expression::tensorRuntimeScalar("scale", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", x * scale}}).physicalOutputs();

    const std::unordered_map<std::string, std::vector<uint64_t>> forwardInputDims = {
        {"x", {2, 3}},
    };

    EXPECT_NO_THROW((void)buildSelfContainedBackwardOutputs(forward, {"x"}, std::nullopt, forwardInputDims));
}

TEST(ExpressionCastAutoDiff, SameDtypeCastPropagatesIncomingGradientNumerically) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    const std::vector<float> values = {-2.0f, -0.5f, 0.0f, 1.25f, 3.5f};
    const std::vector<float> upstream = {1.0f, -2.0f, 0.25f, 4.0f, -0.75f};
    expectUnaryBackwardValues(
        "cast_fp32_to_fp32",
        values,
        upstream,
        [](const Expression& x) { return x.cast(DataType::FP32); },
        upstream,
        1.0e-6f,
        stream);
}

TEST(ExpressionGammaFunctionOps, GammaFunctionOpsStayInSingleFusedStage) {
    auto x = Expression::input("x");
    auto y = x.tgamma() + x.lgamma() + x.digamma();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, {DataType::FP32});

    const auto stages = planStagesForTest(outputs);
    ASSERT_EQ(stages.size(), 1);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionGammaFunctionOps, TgammaAndLgammaAutodiffUseDigamma) {
    auto x = Expression::input("x");
    auto y = x.tgamma() + x.lgamma();

    auto outputs = Expression::outputs({{"y", y}}).physicalOutputs();
    auto backward = buildBackwardOutputsWithForwardValueRequirements(outputs, {"x"}).outputs;

    ASSERT_TRUE(backward.expr != nullptr);
    bool foundDigamma = false;
    for (const ExprNode& node : backward.expr->nodes) {
        foundDigamma = foundDigamma || node.op == ExprOp::DIGAMMA;
    }
    EXPECT_TRUE(foundDigamma);
}

TEST(ExpressionGammaFunctionOps, TgammaAndLgammaBackwardProduceExpectedGradients) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr double euler_gamma = 0.5772156649015329;

    const std::vector<float> values = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> upstream = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.5f};
    const std::vector<float> digamma_values = {
        static_cast<float>(-euler_gamma - 2.0 * std::log(2.0)),
        static_cast<float>(-euler_gamma),
        static_cast<float>(-euler_gamma - 2.0 * std::log(2.0) + 2.0),
        static_cast<float>(1.0 - euler_gamma),
        static_cast<float>(1.5 - euler_gamma),
        static_cast<float>(1.0 + 0.5 + 1.0 / 3.0 - euler_gamma),
    };

    std::vector<float> tgamma_derivatives;
    tgamma_derivatives.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        tgamma_derivatives.push_back(static_cast<float>(std::tgamma(static_cast<double>(values[i])) * digamma_values[i]));
    }

    expectUnaryBackwardValues(
        "tgamma",
        values,
        upstream,
        [](const Expression& x) { return x.tgamma(); },
        scaleDerivatives(tgamma_derivatives, upstream),
        3.0e-4f,
        stream);
    expectUnaryBackwardValues(
        "lgamma",
        values,
        upstream,
        [](const Expression& x) { return x.lgamma(); },
        scaleDerivatives(digamma_values, upstream),
        1.0e-4f,
        stream);
}

TEST(ExpressionGammaFunctionOps, DigammaAutodiffRejectsUntilTrigammaExists) {
    auto x = Expression::input("x");
    auto outputs = Expression::outputs({{"y", x.digamma()}}).physicalOutputs();

    EXPECT_THROW((void)buildSelfContainedBackwardOutputs(outputs, {"x"}), std::runtime_error);
}

TEST(ExpressionGammaFunctionOps, TgammaProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.5f, 0.5f, 1.0f, 1.5f, 2.0f, 3.5f, 5.0f};
    Tensor x = makeGpuTensor({7}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").tgamma()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{7}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::tgamma(v); }), 2.0e-5f);
}

TEST(ExpressionGammaFunctionOps, LgammaProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.5f, 0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.5f, 5.0f};
    Tensor x = makeGpuTensor({2, 4}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").lgamma()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 4}));
    expectNear(copyToCpuValues(y, stream), mapFloatValues(values, [](double v) { return std::lgamma(v); }), 2.0e-5f);
}

TEST(ExpressionGammaFunctionOps, DigammaProducesExpectedValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<float> values = {-0.5f, 0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 8.0f};
    Tensor x = makeGpuTensor({9}, values, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").digamma()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{9}));
    expectNear(copyToCpuValues(y, stream),
               {
                   0.036489974f,
                   -4.227453709f,
                   -1.963510036f,
                   -0.577215672f,
                   0.036489974f,
                   0.422784328f,
                   0.922784328f,
                   1.256117702f,
                   2.015641451f,
               },
               2.0e-5f);
}

TEST(ExpressionGammaFunctionOps, DigammaProducesNanAtNonpositiveIntegerPoles) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor x = makeGpuTensor({4}, {0.0f, -1.0f, -2.0f, -3.0f}, stream);

    auto expression_outputs = Expression::outputs({{"y", Expression::input("x").digamma()}});
    Tensor y = runExpressionOutput(expression_outputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{4}));
    const std::vector<float> values = copyToCpuValues(y, stream);
    ASSERT_EQ(values.size(), 4U);
    for (float value : values) {
        EXPECT_TRUE(std::isnan(value));
    }
}

namespace {

std::vector<double> matmulCpu(
    const std::vector<double>& a, uint64_t a_rows, uint64_t a_cols, const std::vector<double>& b, uint64_t b_rows, uint64_t b_cols) {
    if (a_cols != b_rows) {
        throw std::runtime_error("matmulCpu dimension mismatch.");
    }
    std::vector<double> out(a_rows * b_cols, 0.0);
    for (uint64_t i = 0; i < a_rows; ++i) {
        for (uint64_t k = 0; k < a_cols; ++k) {
            const double av = a[i * a_cols + k];
            for (uint64_t j = 0; j < b_cols; ++j) {
                out[i * b_cols + j] += av * b[k * b_cols + j];
            }
        }
    }
    return out;
}

std::vector<double> transposeCpu(const std::vector<double>& x, uint64_t rows, uint64_t cols) {
    std::vector<double> out(rows * cols);
    for (uint64_t i = 0; i < rows; ++i) {
        for (uint64_t j = 0; j < cols; ++j) {
            out[j * rows + i] = x[i * cols + j];
        }
    }
    return out;
}

std::vector<double> newtonSchulzCpu(const std::vector<float>& input,
                                    uint64_t numRows,
                                    uint64_t numCols,
                                    NewtonSchulzOrthogonalizationOptions options) {
    std::vector<double> x(input.begin(), input.end());

    double sumSquares = 0.0;
    for (double v : x) {
        sumSquares += v * v;
    }
    const double invNorm = 1.0 / (std::sqrt(sumSquares) + options.epsilon);
    for (double& v : x) {
        v *= invNorm;
    }

    for (uint32_t step = 0; step < options.numIterations; ++step) {
        if (numRows <= numCols) {
            const auto xT = transposeCpu(x, numRows, numCols);
            const auto gram = matmulCpu(x, numRows, numCols, xT, numCols, numRows);
            const auto gram2 = matmulCpu(gram, numRows, numRows, gram, numRows, numRows);
            std::vector<double> polynomial(numRows * numRows);
            for (size_t i = 0; i < polynomial.size(); ++i) {
                polynomial[i] = options.coefficientB * gram[i] + options.coefficientC * gram2[i];
            }
            const auto polynomialX = matmulCpu(polynomial, numRows, numRows, x, numRows, numCols);
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = options.coefficientA * x[i] + polynomialX[i];
            }
        } else {
            const auto xT = transposeCpu(x, numRows, numCols);
            const auto gram = matmulCpu(xT, numCols, numRows, x, numRows, numCols);
            const auto gram2 = matmulCpu(gram, numCols, numCols, gram, numCols, numCols);
            std::vector<double> polynomial(numCols * numCols);
            for (size_t i = 0; i < polynomial.size(); ++i) {
                polynomial[i] = options.coefficientB * gram[i] + options.coefficientC * gram2[i];
            }
            const auto xPolynomial = matmulCpu(x, numRows, numCols, polynomial, numCols, numCols);
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = options.coefficientA * x[i] + xPolynomial[i];
            }
        }
    }

    return x;
}

std::vector<float> toFloatValues(const std::vector<double>& values) {
    std::vector<float> out;
    out.reserve(values.size());
    for (double value : values) {
        out.push_back(static_cast<float>(value));
    }
    return out;
}

}  // namespace

TEST(ExpressionConvenienceOps, GlobalFusedKernelCacheKeepsRuntimeScalarNamesStampLocal) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor x = makeGpuTensor({3}, {1.0f, 2.0f, 3.0f}, stream);

    auto build = [](const std::string& inputName, const std::string& scalarName) {
        Expression input = Expression::input(inputName);
        Expression scale = Expression::runtimeScalar(scalarName, DataType::FP32, DataType::FP32);
        Expression output = input * scale + Expression::constantScalar(0.31415927);
        return Expression::outputs({{"y", output}});
    };

    FusedEquation first = FusedEquation::compile(build("cache_binding_x_first", "cache_binding_scale_first").physicalOutputs(), 0);
    StampedExecutionPlan firstPlan = first.stamp({{"cache_binding_x_first", x}}, stream);
    EXPECT_EQ(firstPlan.runtimeScalarNames(), (std::unordered_set<std::string>{"cache_binding_scale_first"}));
    firstPlan.run({{"cache_binding_scale_first", 2.0f}});
    expectNear(copyToCpuValues(firstPlan.output("y"), stream), {2.31415927f, 4.31415927f, 6.31415927f});

    // This graph is structurally identical to the first one, so its fused CUDA kernel
    // should be served by the global structural cache. Semantic input names must still
    // come from this stamp rather than from whichever graph populated the cache first.
    FusedEquation second = FusedEquation::compile(build("cache_binding_x_second", "cache_binding_scale_second").physicalOutputs(), 0);
    StampedExecutionPlan secondPlan = second.stamp({{"cache_binding_x_second", x}}, stream);
    EXPECT_EQ(secondPlan.runtimeScalarNames(), (std::unordered_set<std::string>{"cache_binding_scale_second"}));
    EXPECT_NO_THROW(secondPlan.run({{"cache_binding_scale_second", 3.0f}}));
    expectNear(copyToCpuValues(secondPlan.output("y"), stream), {3.31415927f, 6.31415927f, 9.31415927f});
}

TEST(ExpressionConvenienceOps, FusedKernelConsumesNonDenseStridedView) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor boxes = makeGpuTensor({2, 4}, {0.10f, 0.20f, 1.40f, 1.80f, 2.00f, 0.50f, 3.50f, 1.90f}, stream);

    // x1 = boxes[:, 0], a stride-4 view taken inside the expression.
    auto x = Expression::input("x").stridedView({2}, {4}, 0);
    auto expressionOutputs = Expression::outputs({{"y", x * Expression::constantScalar(2.0) + Expression::constantScalar(1.0)}});
    Tensor y = runExpressionOutput(expressionOutputs, {{"x", boxes}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2}));
    expectNear(copyToCpuValues(y, stream), {1.20f, 5.00f});
}

TEST(ExpressionConvenienceOps, InternalStridedViewAliasExecutesInStampedAndConvenienceRuns) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({3, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);

    auto x = Expression::input("x");
    auto view = x.stridedView({3}, {4}, 2);
    auto expressionOutputs = Expression::outputs({{"y", view * Expression::constantScalar(2.0) + Expression::constantScalar(1.0)}});

    Tensor stamped = runExpressionOutput(expressionOutputs, {{"x", storage}}, "y", stream);
    EXPECT_EQ(stamped.getDimensions(), (std::vector<uint64_t>{3}));
    expectNear(copyToCpuValues(stamped, stream), {5.0f, 13.0f, 21.0f});

    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);
    auto plan = eq.prepareConvenienceRunPlanForInputs({{"x", storage}});
    ASSERT_EQ(plan->stages.size(), 1);
    Tensor convenience(gpuPlacement, TensorDescriptor(DataType::FP32, {3}));
    eq.run({{"x", storage}}, convenience, stream);
    expectNear(copyToCpuValues(convenience, stream), {5.0f, 13.0f, 21.0f});
}

TEST(ExpressionConvenienceOps, InternalRankTwoStridedViewUsesBothRuntimeStrides) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage =
        makeGpuTensor({3, 5}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f}, stream);

    auto x = Expression::input("x");
    auto view = x.stridedView({3, 2}, {5, 2}, 1);
    auto expressionOutputs = Expression::outputs({{"y", view + Expression::constantScalar(0.5)}});
    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {3, 2}));
    eq.run({{"x", storage}}, y, stream);

    expectNear(copyToCpuValues(y, stream), {1.5f, 3.5f, 6.5f, 8.5f, 11.5f, 13.5f});
}

TEST(ExpressionConvenienceOps, InternalStridedViewCanAliasFromNonDenseStridedViewBase) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage =
        makeGpuTensor({3, 5}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f}, stream);

    // paddedRows is a [3, 4] view with row pitch 5; column is a view of it (strides in the storage's elements).
    auto paddedRows = Expression::input("x").stridedView({3, 4}, {5, 1}, 0);
    auto column = paddedRows.stridedView({3}, {5}, 2);
    auto expressionOutputs = Expression::outputs({{"y", column - Expression::constantScalar(1.0)}});
    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {3}));
    eq.run({{"x", storage}}, y, stream);

    expectNear(copyToCpuValues(y, stream), {1.0f, 6.0f, 11.0f});
}

TEST(ExpressionConvenienceOps, NonDenseStridedViewBroadcastsWithDenseInput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({3, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);
    Tensor bias = makeGpuTensor({1, 2}, {1.0f, 2.0f}, stream);

    auto a = Expression::input("a").stridedView({3, 1}, {4, 1}, 0);
    auto b = Expression::input("b");
    auto expressionOutputs = Expression::outputs({{"y", a + b}});
    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {3, 2}));
    eq.run({{"a", storage}, {"b", bias}}, y, stream);

    expectNear(copyToCpuValues(y, stream), {1.0f, 2.0f, 5.0f, 6.0f, 9.0f, 10.0f});
}

TEST(ExpressionConvenienceOps, TallMaterializedTransposeSpillsLogicalRowTilesAcrossGridYAndZ) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t TILE_DIM = 32;
    constexpr uint64_t CUDA_GRID_Y_LIMIT = 65535;
    constexpr uint64_t rows = TILE_DIM * CUDA_GRID_Y_LIMIT + 1;
    constexpr uint64_t cols = 2;

    Tensor x(gpuPlacement, TensorDescriptor(DataType::FP32, {rows, cols}));
    ASSERT_EQ(cudaMemsetAsync(x.getMemPtr<void>(), 0, x.getArraySizeInBytes(), stream.getStream()), cudaSuccess);

    Expression input = Expression::input("x");
    FusedEquation eq = FusedEquation::compile(Expression::outputs({{"y", input.transpose()}}).physicalOutputs(), 0);
    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {cols, rows}));

    EXPECT_NO_THROW({
        eq.run({{"x", x}}, y, stream);
        stream.synchronize();
    });
    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{cols, rows}));
}

TEST(ExpressionConvenienceOps, InternalNonDenseStridedViewCanBeUnsqueezedThenBroadcast) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);
    Tensor bias = makeGpuTensor({2, 1, 3}, {10.0f, 20.0f, 30.0f, 100.0f, 200.0f, 300.0f}, stream);

    auto x = Expression::input("x");
    auto b = Expression::input("b");
    auto transposed = x.stridedView({2, 3}, {1, 2});
    auto expressionOutputs = Expression::outputs({{"y", transposed.unsqueeze({0}) + b}});
    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2, 3}));
    eq.run({{"x", storage}, {"b", bias}}, y, stream);

    expectNear(copyToCpuValues(y, stream), {11.0f, 23.0f, 35.0f, 12.0f, 24.0f, 36.0f, 101.0f, 203.0f, 305.0f, 102.0f, 204.0f, 306.0f});
}

TEST(ExpressionConvenienceOps, NonDenseStridedViewCanBeSqueezedThenBroadcast) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);
    Tensor bias = makeGpuTensor({1, 3}, {10.0f, 20.0f, 30.0f}, stream);

    auto x = Expression::input("x").stridedView({2, 1, 3}, {1, 6, 2}, 0);
    auto b = Expression::input("b");
    auto expressionOutputs = Expression::outputs({{"y", x.squeeze({1}) + b}});
    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 3}));
    eq.run({{"x", storage}, {"b", bias}}, y, stream);

    expectNear(copyToCpuValues(y, stream), {11.0f, 23.0f, 35.0f, 12.0f, 24.0f, 36.0f});
}

TEST(ExpressionConvenienceOps, MultipleInternalStridedViewsExecuteCorrectlyThroughConvenienceRun) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({2, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}, stream);

    auto x = Expression::input("x");
    auto first = x.stridedView({2}, {4}, 0);
    auto third = x.stridedView({2}, {4}, 2);
    auto expressionOutputs = Expression::outputs({
        {"first", first + Expression::constantScalar(10.0)},
        {"third", third * Expression::constantScalar(3.0)},
    });
    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);
    auto plan = eq.prepareConvenienceRunPlanForInputs({{"x", storage}});
    ASSERT_FALSE(plan->stages.empty());

    Tensor firstOut(gpuPlacement, TensorDescriptor(DataType::FP32, {2}));
    Tensor thirdOut(gpuPlacement, TensorDescriptor(DataType::FP32, {2}));
    std::unordered_map<std::string, Tensor> outputs{{"first", firstOut}, {"third", thirdOut}};
    eq.run({{"x", storage}}, outputs, stream);

    expectNear(copyToCpuValues(outputs.at("first"), stream), {10.0f, 14.0f});
    expectNear(copyToCpuValues(outputs.at("third"), stream), {6.0f, 18.0f});
}

TEST(ExpressionConvenienceOps, BroadcastStatsSurviveFlattenAndUnflattenReshapeFusion) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor x = makeGpuTensor({2, 3, 4},
                             {0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f,
                              12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f},
                             stream);
    Tensor stats = makeGpuTensor({6, 1}, {100.0f, 200.0f, 300.0f, 400.0f, 500.0f, 600.0f}, stream);

    auto xin = Expression::input("x");
    auto stats_in = Expression::input("stats");
    auto expressionOutputs = Expression::outputs({{"y", (xin.reshape({6, 4}) + stats_in).reshape({2, 3, 4})}});
    Tensor y = runExpressionOutput(expressionOutputs, {{"x", x}, {"stats", stats}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3, 4}));
    expectNear(copyToCpuValues(y, stream),
               {100.0f, 101.0f, 102.0f, 103.0f, 204.0f, 205.0f, 206.0f, 207.0f, 308.0f, 309.0f, 310.0f, 311.0f,
                412.0f, 413.0f, 414.0f, 415.0f, 516.0f, 517.0f, 518.0f, 519.0f, 620.0f, 621.0f, 622.0f, 623.0f});
}

TEST(ExpressionConvenienceOps, BackwardReshapesPublicOutputAdjointToInternalMulShape) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor x = makeGpuTensor({6, 4},
                             {0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f,
                              12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f},
                             stream);
    Tensor dy = makeGpuTensor({2, 3, 4},
                              {1.0f, 0.5f,  -1.0f, 2.0f, 1.5f, -0.5f, 0.25f,  3.0f, -2.0f, 4.0f,   0.75f, -1.5f,
                               2.5f, -3.0f, 1.25f, 0.0f, 0.5f, 2.0f,  -0.25f, 1.0f, -1.0f, 0.125f, 3.5f,  -2.5f},
                              stream);

    auto xin = Expression::input("x");
    auto forwardOutputs = Expression::outputs({{"y", (xin * xin).reshape({2, 3, 4})}});
    auto gradients = runBackwardValues(forwardOutputs, {{"x", x}, {"dy", dy}}, {"x"}, "dy", stream);

    expectNear(gradients.at("x_grad"), {0.0f,  1.0f,   -4.0f, 12.0f, 12.0f, -5.0f, 3.0f,  42.0f, -32.0f, 72.0f, 15.0f,  -33.0f,
                                        60.0f, -78.0f, 35.0f, 0.0f,  16.0f, 68.0f, -9.0f, 38.0f, -40.0f, 5.25f, 154.0f, -115.0f});
}

TEST(ExpressionConvenienceOps, TerminalStridedViewMaterializesIntoCallerProvidedDenseOutput) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({2, 6, 2},
                                   {0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f,
                                    12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f},
                                   stream);

    auto x = Expression::input("x");
    auto tail = x.stridedView({2, 3, 2}, {12, 2, 1}, 6);
    auto expressionOutputs = Expression::outputs({{"y", tail}});
    FusedEquation equation = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    Tensor denseOutput(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 3, 2}));
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream, {}, {{"y", denseOutput}});
    EXPECT_EQ(plan.output("y"), denseOutput);
    plan.run();

    expectNear(copyToCpuValues(denseOutput, stream), {6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f});
}

TEST(ExpressionConvenienceOps, TerminalStridedViewWithoutCallerOutputIsCopiedIntoADenseTensorOfItsOwn) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({2, 6, 2},
                                   {0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,  9.0f,  10.0f, 11.0f,
                                    12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f},
                                   stream);

    auto x = Expression::input("x");
    auto tail = x.stridedView({2, 3, 2}, {12, 2, 1}, 6);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", tail}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    plan.run();

    // The caller gets a dense tensor of its own, never a view of x.
    const Tensor y = plan.output("y");
    EXPECT_TRUE(y.isDenseContiguous());
    EXPECT_NE(y.getTensorId(), storage.getTensorId());
    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{2, 3, 2}));
    expectNear(copyToCpuValues(y, stream), {6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f});
}

TEST(ExpressionConvenienceOps, StridedViewDifferingFromDenseOnlyInAUnitAxisStrideIsAReshape) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values(12);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
    Tensor storage = makeGpuTensor({2, 6}, values, stream);

    // The extent-one axis is never stepped, so its stride (0 here, dense would be 4) changes nothing: still the
    // source's own layout, so a reshape, not a view or a copy.
    auto x = Expression::input("x");
    auto same_layout = x.stridedView({3, 1, 4}, {4, 0, 1}, 0);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", same_layout}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    plan.run();

    const Tensor y = plan.output("y");
    EXPECT_EQ(y.getTensorId(), storage.getTensorId());
    EXPECT_EQ(y.getMemPtr(), storage.getMemPtr());
    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{3, 1, 4}));
    expectNear(copyToCpuValues(y, stream), values);
}

TEST(ExpressionConvenienceOps, StridedViewThatIsItsSourcesDenseLayoutIsReturnedWithoutACopy) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values(12);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
    Tensor storage = makeGpuTensor({2, 6}, values, stream);

    // Dense strides, offset 0, every element: the same layout x already has, so it is a reshape, not a view or a copy.
    auto x = Expression::input("x");
    auto same_layout = x.stridedView({3, 4}, {4, 1}, 0);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", same_layout}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    plan.run();

    const Tensor y = plan.output("y");
    EXPECT_EQ(y.getTensorId(), storage.getTensorId());
    EXPECT_EQ(y.getMemPtr(), storage.getMemPtr());
    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{3, 4}));
    expectNear(copyToCpuValues(y, stream), values);
}

TEST(ExpressionConvenienceOps, StridedViewIntoAStageThatReadsDenseStorageIsCopiedOnceForAllItsReaders) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    // lhs is a transposed view of a stored [3, 2] matrix. A GEMM with an addend reads its operands as dense
    // row-major matrices (leading dimension = columns), so it reads the view's dense copy; both GEMMs share one copy.
    Tensor lhs_storage = makeGpuTensor({3, 2}, {1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 0, 0, 1, 1, 1}, stream);
    Tensor rhs2 = makeGpuTensor({3, 2}, {0, 1, 1, 0, 0, 0}, stream);
    Tensor addend = makeGpuTensor({2, 2}, {0, 0, 0, 0}, stream);

    auto lhs = Expression::input("lhs").stridedView({2, 3}, {1, 2}, 0);
    auto y = Expression::gemm(lhs, Expression::input("rhs"), Expression::input("addend"));
    auto y2 = Expression::gemm(lhs, Expression::input("rhs2"), Expression::input("addend"));
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}, {"y2", y2}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"lhs", lhs_storage}, {"rhs", rhs}, {"rhs2", rhs2}, {"addend", addend}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Matmul"), 2);
    plan.run();

    // lhs = [[1, 3, 5], [2, 4, 6]].
    expectNear(copyToCpuValues(plan.output("y"), stream), {6.0f, 8.0f, 8.0f, 10.0f});
    expectNear(copyToCpuValues(plan.output("y2"), stream), {3.0f, 1.0f, 4.0f, 2.0f});
}

TEST(ExpressionConvenienceOps, ReductionReadsAPermutedViewInPlaceWithoutACopy) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor(
        {3, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);

    // The transpose [4, 3] of x, reduced over its rows: the reduction reads x's bytes as the dense [3, 4] over axis 0
    // in place (a span of x); no copy stage.
    auto columns = Expression::input("x").stridedView({4, 3}, {1, 4}, 0);
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", columns.reduce_sum({1}, {1})}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 0);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Reduction"), 1);
    plan.run();

    expectNear(copyToCpuValues(plan.output("y"), stream), {12.0f, 15.0f, 18.0f, 21.0f});
}

// The reducer refuses a view whose rows have gaps (case H), so Expression copies it into a dense tensor of its own (a
// DenseCopy stage) and reduces that.
TEST(ExpressionConvenienceOps, ReductionOfAViewWithRowGapsReadsItsDenseCopy) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor(
        {3, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);

    // rows = {1, 2}, {5, 6}, {9, 10}: a [3, 2] view with row pitch 4, from element 1.
    auto rows = Expression::input("x").stridedView({3, 2}, {4, 1}, 1);
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", rows.reduce_sum({1}, {1})}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Reduction"), 1);
    plan.run();

    expectNear(copyToCpuValues(plan.output("y"), stream), {3.0f, 11.0f, 19.0f});
}

// When the view's storage holds the gap after its last row and reading the rows at their pitch moves fewer bytes than
// the packed copy, the reduction reads x as the dense [6, 8] (gap columns included) into [8], and a DenseCopy stage
// writes its first 5 columns: no copy of the input.
TEST(ExpressionConvenienceOps, ReductionOfAViewWithRowGapsReadsTheRowsAtTheirPitch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values(48);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
    Tensor storage = makeGpuTensor({6, 8}, values, stream);

    // x[:, :5] reduced over its rows: y[c] = sum_r (8 r + c) = 120 + 6 c.
    auto columns = Expression::input("x").stridedView({6, 5}, {8, 1}, 0);
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", columns.reduce_sum({0}, {0})}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(plan.output("y").getDimensions(), (std::vector<uint64_t>{5}));
    plan.run();
    expectNear(copyToCpuValues(plan.output("y"), stream), {120.0f, 126.0f, 132.0f, 138.0f, 144.0f});
}

// A pitched view with wide rows and many outputs is one Reduction stage that reads the rows at their row and slab
// pitches (RuntimeK PacketComplete), with no copy before or after it.
TEST(ExpressionConvenienceOps, ReductionOfAPitchedViewWithManyOutputsReadsItInPlace) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    constexpr uint64_t slabs = 8192, rows = 4, width = 64, pitch = 80, slab_pitch = 400;
    std::vector<float> values(slabs * slab_pitch);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 1000);
    Tensor storage = makeGpuTensor({slabs, slab_pitch}, values, stream);

    // x viewed as [8192, 4, 64] at strides [400, 80, 1] and reduced over its rows: y[o][c] = sum_r x[400 o + 80 r + c].
    auto view = Expression::input("x").stridedView({slabs, rows, width}, {slab_pitch, pitch, 1}, 0);
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", view.reduce_sum({1}, {1})}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 0);
    EXPECT_EQ(plan.output("y").getDimensions(), (std::vector<uint64_t>{slabs, width}));
    plan.run();
    std::vector<float> expected(slabs * width, 0.0f);
    for (uint64_t o = 0; o < slabs; ++o)
        for (uint64_t r = 0; r < rows; ++r)
            for (uint64_t c = 0; c < width; ++c) expected[o * width + c] += values[o * slab_pitch + r * pitch + c];
    expectNear(copyToCpuValues(plan.output("y"), stream), expected);
}

// A view whose kept axes come out of physical order (a rotated output: F, and G with a payload) runs as two stages: the
// reduction of its bytes in physical order into a buffer, then a DenseCopy stage that writes the buffer, read rotated,
// into the output (the caller's when it gives one).
TEST(ExpressionConvenienceOps, ReductionWithARotatedOutputReducesTheBytesThenCopiesTheResultRotated) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values(24);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
    Tensor storage = makeGpuTensor({2, 3, 4}, values, stream);

    // x is a dense [o 2, r 3, i 4]; the view [i, o, r] reduced over r is [i, o], the rotation of the dense [o, i]:
    // y[i][o] = sum_r x[o][r][i] = 36 o + 3 i + 12.
    auto view = Expression::input("x").stridedView({4, 2, 3}, {1, 12, 4}, 0);
    const std::vector<float> expected = {12.0f, 48.0f, 15.0f, 51.0f, 18.0f, 54.0f, 21.0f, 57.0f};
    for (const bool squeeze : {true, false}) {
        SCOPED_TRACE(squeeze);
        Expression reduced = squeeze ? view.reduce_sum({2}, {2}) : view.reduce_sum({2}, {});
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", reduced}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"x", storage}}, stream);
        const std::vector<std::string> kinds = plan.stageKindNames();
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Reduction"), 1);
        EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
        EXPECT_EQ(plan.output("y").getDimensions(),
                  squeeze ? std::vector<uint64_t>({4, 2}) : std::vector<uint64_t>({4, 2, 1}));
        plan.run();
        expectNear(copyToCpuValues(plan.output("y"), stream), expected);

        // Into the caller's output (a staged plan: FusedEquation::run takes fused kernels only).
        Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, plan.output("y").getDimensions()));
        StampedExecutionPlan into = equation.stamp({{"x", storage}}, stream, {}, {{"y", y}});
        EXPECT_EQ(into.output("y").getMemPtr<void>(), y.getMemPtr<void>());
        into.run();
        expectNear(copyToCpuValues(y, stream), expected);
    }

    // G: x2 a dense [a 2, r 3, b 2, p 3]; the view [r, b, a, p] reduced over r is [b, a, p].
    std::vector<float> values2(36);
    for (size_t i = 0; i < values2.size(); ++i) values2[i] = static_cast<float>(i % 7) - 3.0f;
    Tensor storage2 = makeGpuTensor({2, 3, 2, 3}, values2, stream);
    std::vector<float> expected2;
    for (uint64_t b = 0; b < 2; ++b)
        for (uint64_t a = 0; a < 2; ++a)
            for (uint64_t p = 0; p < 3; ++p) {
                float sum = 0.0f;
                for (uint64_t r = 0; r < 3; ++r) sum += values2[a * 18 + r * 6 + b * 3 + p];
                expected2.push_back(sum);
            }
    auto payload_view = Expression::input("x").stridedView({3, 2, 2, 3}, {6, 3, 18, 1}, 0);
    FusedEquation equation2 =
        FusedEquation::compile(Expression::outputs({{"y", payload_view.reduce_sum({0}, {0})}}).physicalOutputs(), 0);
    StampedExecutionPlan plan2 = equation2.stamp({{"x", storage2}}, stream);
    const std::vector<std::string> kinds2 = plan2.stageKindNames();
    EXPECT_EQ(std::count(kinds2.begin(), kinds2.end(), "Reduction"), 1);
    EXPECT_EQ(std::count(kinds2.begin(), kinds2.end(), "DenseCopy"), 1);
    EXPECT_EQ(plan2.output("y").getDimensions(), (std::vector<uint64_t>{2, 2, 3}));
    plan2.run();
    expectNear(copyToCpuValues(plan2.output("y"), stream), expected2);
}

TEST(ExpressionConvenienceOps, ArgMaxReadsADenseSliceInPlaceAndAStridedViewThroughItsCopy) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({3, 4}, {5.0f, 1.0f, 9.0f, 2.0f, 3.0f, 8.0f, 0.0f, 4.0f, 7.0f, 6.0f, 10.0f, 11.0f}, stream);
    auto readIndices = [&](const Tensor& gpu) {
        Tensor cpu(TensorPlacement(TensorPlacement::MemDevices::CPU), gpu.getDescriptor());
        cpu.copyFromAsync(gpu, stream);
        stream.synchronize();
        const uint32_t* values = cpu.getMemPtr<uint32_t>();
        return std::vector<uint32_t>(values, values + cpu.getTotalNumElements());
    };

    // Rows 1..2: dense, starting at element 4. ARG reads dense input in place, so no copy.
    auto rows = Expression::input("x").stridedView({2, 4}, {4, 1}, 4);
    FusedEquation dense_eq = FusedEquation::compile(Expression::outputs({{"i", rows.argmax({1}, {1})}}).physicalOutputs(), 0);
    StampedExecutionPlan dense_plan = dense_eq.stamp({{"x", storage}}, stream);
    std::vector<std::string> kinds = dense_plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 0);
    dense_plan.run();
    EXPECT_EQ(readIndices(dense_plan.output("i")), (std::vector<uint32_t>{1, 3}));

    // Columns 0 and 2: strided, which ARG does not read, so it reads the view's dense copy.
    auto columns = Expression::input("x").stridedView({3, 2}, {4, 2}, 0);
    FusedEquation strided_eq = FusedEquation::compile(Expression::outputs({{"i", columns.argmax({1}, {1})}}).physicalOutputs(), 0);
    StampedExecutionPlan strided_plan = strided_eq.stamp({{"x", storage}}, stream);
    kinds = strided_plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    strided_plan.run();
    EXPECT_EQ(readIndices(strided_plan.output("i")), (std::vector<uint32_t>{1, 0, 1}));
}

// A stage that only copies a view in its own dtype (a permutation written dense by a same-dtype cast, as einsum writes
// the copies around a GEMM) is Thor's dense copy: a DenseCopy stage, not a fused kernel (FusedEquation.cpp's
// denseCopySourceForFusedStage). x is [2, 3, 4]; y is x permuted to [4, 2, 3], written dense and read as [4, 6].
TEST(ExpressionConvenienceOps, SameDtypeCopyOfAPermutedViewIsADenseCopy) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> values(24);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
    std::vector<float> expected;
    for (uint64_t c = 0; c < 4; ++c)
        for (uint64_t a = 0; a < 2; ++a)
            for (uint64_t b = 0; b < 3; ++b) expected.push_back(static_cast<float>(a * 12 + b * 4 + c));
    Tensor x = makeGpuTensor({2, 3, 4}, values, stream);
    auto y = Expression::input("x").stridedView({4, 2, 3}, {1, 12, 4}, 0).cast(DataType::FP32).reshape({4, 6});
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);

    StampedExecutionPlan plan = equation.stamp({{"x", x}}, stream);
    std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "FusedKernel"), 0);
    plan.run();
    EXPECT_EQ(plan.output("y").getDimensions(), (std::vector<uint64_t>{4, 6}));
    expectNear(copyToCpuValues(plan.output("y"), stream), expected, 0.0f);

    // Into a caller's output tensor.
    Tensor out(gpuPlacement, TensorDescriptor(DataType::FP32, {4, 6}));
    StampedExecutionPlan preallocated = equation.stamp({{"x", x}}, stream, {}, {{"y", out}});
    kinds = preallocated.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    preallocated.run();
    EXPECT_EQ(preallocated.output("y").getMemPtr<void>(), out.getMemPtr<void>());
    expectNear(copyToCpuValues(out, stream), expected, 0.0f);

    // In BF16, the bytes as they are.
    Tensor x_bf16(gpuPlacement, TensorDescriptor(DataType::BF16, {2, 3, 4}));
    x_bf16.copyFromAsync(x, stream);
    auto y_bf16 = Expression::input("x").stridedView({4, 2, 3}, {1, 12, 4}, 0).cast(DataType::BF16).reshape({4, 6});
    FusedEquation bf16_equation = FusedEquation::compile(Expression::outputs({{"y", y_bf16}}).physicalOutputs(), 0);
    StampedExecutionPlan bf16_plan = bf16_equation.stamp({{"x", x_bf16}}, stream);
    kinds = bf16_plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    bf16_plan.run();
    Tensor y_fp32(gpuPlacement, TensorDescriptor(DataType::FP32, {4, 6}));
    y_fp32.copyFromAsync(bf16_plan.output("y"), stream);
    expectNear(copyToCpuValues(y_fp32, stream), expected, 0.0f);
}

// A copy that changes the dtype, or computes, stays a fused kernel.
TEST(ExpressionConvenienceOps, ConvertingOrComputingCopyOfAViewStaysAFusedKernel) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor x = makeGpuTensor({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, stream);
    Tensor x_bf16(gpuPlacement, TensorDescriptor(DataType::BF16, {2, 3}));
    x_bf16.copyFromAsync(x, stream);
    auto transposed = Expression::input("x").stridedView({3, 2}, {1, 3}, 0);

    FusedEquation widen = FusedEquation::compile(Expression::outputs({{"y", transposed.cast(DataType::FP32)}}).physicalOutputs(), 0);
    StampedExecutionPlan widen_plan = widen.stamp({{"x", x_bf16}}, stream);
    std::vector<std::string> kinds = widen_plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "FusedKernel"), 1);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 0);
    widen_plan.run();
    expectNear(copyToCpuValues(widen_plan.output("y"), stream), {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}, 0.0f);

    // FP32 -> BF16 -> FP32 rounds: not a copy of x.
    FusedEquation round_trip = FusedEquation::compile(
        Expression::outputs({{"y", transposed.cast(DataType::BF16).cast(DataType::FP32)}}).physicalOutputs(), 0);
    StampedExecutionPlan round_trip_plan = round_trip.stamp({{"x", x}}, stream);
    kinds = round_trip_plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 0);

    FusedEquation scaled = FusedEquation::compile(
        Expression::outputs({{"y", transposed * Expression::constantScalar(2.0)}}).physicalOutputs(), 0);
    StampedExecutionPlan scaled_plan = scaled.stamp({{"x", x}}, stream);
    kinds = scaled_plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "FusedKernel"), 1);
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 0);
    scaled_plan.run();
    expectNear(copyToCpuValues(scaled_plan.output("y"), stream), {2.0f, 8.0f, 4.0f, 10.0f, 6.0f, 12.0f});
}

TEST(ExpressionConvenienceOps, DenseSliceIntoAStageThatReadsDenseStorageIsCopied) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    // lhs = rows 1..2 of a stored [3, 3] matrix: dense, but starting partway into its storage. The GEMM reads a dense
    // tensor of its own, so it gets the slice's copy.
    Tensor lhs_storage = makeGpuTensor({3, 3}, {9, 9, 9, 1, 2, 3, 4, 5, 6}, stream);
    Tensor rhs = makeGpuTensor({3, 2}, {1, 0, 0, 1, 1, 1}, stream);
    Tensor addend = makeGpuTensor({2, 2}, {0, 0, 0, 0}, stream);

    auto lhs = Expression::input("lhs").stridedView({2, 3}, {3, 1}, 3);
    auto y = Expression::gemm(lhs, Expression::input("rhs"), Expression::input("addend"));
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", y}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"lhs", lhs_storage}, {"rhs", rhs}, {"addend", addend}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "DenseCopy"), 1);
    plan.run();

    expectNear(copyToCpuValues(plan.output("y"), stream), {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(ExpressionConvenienceOps, StridedViewBackwardScattersToDenseSourceGradient) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({3, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);
    Tensor upstream = makeGpuTensor({3}, {1.0f, 0.5f, -2.0f}, stream);

    auto x = Expression::input("x");
    auto column = x.stridedView({3}, {4}, 1);
    auto forwardOutputs = Expression::outputs({{"y", column * column}});
    auto gradients = runBackwardValues(forwardOutputs, {{"x", storage}, {"dy", upstream}}, {"x"}, "dy", stream);

    expectNear(gradients.at("x_grad"), {0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, -36.0f, 0.0f, 0.0f});
}

TEST(ExpressionConvenienceOps, StridedViewBackwardComposesWithBroadcastChildWithoutMaterialization) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor upstream = makeGpuTensor({2}, {1.5f, -0.75f}, stream);

    auto dy = Expression::input("dy");
    auto expanded = dy.unsqueeze({1}).broadcastTo({2, 3});
    auto dense = expanded.stridedViewBackward(
        /*source_dims=*/{2, 3, 3},
        /*view_dims=*/{2, 3},
        /*view_strides_elements=*/{9, 4},
        /*view_element_offset=*/0);
    auto expressionOutputs = Expression::outputs({{"dx", dense}});
    FusedEquation equation = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    auto plan = equation.prepareConvenienceRunPlanForInputs({{"dy", upstream}});
    ASSERT_EQ(plan->stages.size(), 1u);

    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 3, 3}));
    equation.run({{"dy", upstream}}, gradient, stream);

    expectNear(copyToCpuValues(gradient, stream),
               {1.5f, 0.0f, 0.0f,
                0.0f, 1.5f, 0.0f,
                0.0f, 0.0f, 1.5f,
                -0.75f, 0.0f, 0.0f,
                0.0f, -0.75f, 0.0f,
                0.0f, 0.0f, -0.75f});
}

TEST(ExpressionConvenienceOps, MultipleStridedViewBackwardNodesSharingBroadcastChildFuseWithoutCodegenNameCollisions) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor upstream = makeGpuTensor({2}, {1.5f, -0.75f}, stream);

    auto dy = Expression::input("dy");
    auto expanded = dy.unsqueeze({1}).broadcastTo({2, 3});
    auto diagonal = expanded.stridedViewBackward(
        /*source_dims=*/{2, 3, 3},
        /*view_dims=*/{2, 3},
        /*view_strides_elements=*/{9, 4},
        /*view_element_offset=*/0);
    auto first_column = expanded.stridedViewBackward(
        /*source_dims=*/{2, 3, 3},
        /*view_dims=*/{2, 3},
        /*view_strides_elements=*/{9, 3},
        /*view_element_offset=*/0);
    auto expressionOutputs = Expression::outputs({{"dx", diagonal + first_column}});
    FusedEquation equation = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    auto plan = equation.prepareConvenienceRunPlanForInputs({{"dy", upstream}});
    ASSERT_EQ(plan->stages.size(), 1u);

    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 3, 3}));
    ASSERT_NO_THROW(equation.run({{"dy", upstream}}, gradient, stream));

    expectNear(copyToCpuValues(gradient, stream),
               {3.0f, 0.0f, 0.0f,
                1.5f, 1.5f, 0.0f,
                1.5f, 0.0f, 1.5f,
                -1.5f, 0.0f, 0.0f,
                -0.75f, -0.75f, 0.0f,
                -0.75f, 0.0f, -0.75f});
}

TEST(ExpressionConvenienceOps, StridedViewBackwardBroadcastChildHonorsRuntimeStridedInputLayout) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({3, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f}, stream);

    // v = storage[:, 1], a stride-4 view taken inside the expression.
    auto v = Expression::input("v").stridedView({3}, {4}, 1);
    auto expanded = v.unsqueeze({1}).broadcastTo({3, 2});
    auto dense = expanded.stridedViewBackward(
        /*source_dims=*/{3, 2, 2},
        /*view_dims=*/{3, 2},
        /*view_strides_elements=*/{4, 3},
        /*view_element_offset=*/0);
    auto expressionOutputs = Expression::outputs({{"dx", dense}});
    FusedEquation equation = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    auto plan = equation.prepareConvenienceRunPlanForInputs({{"v", storage}});
    ASSERT_EQ(plan->stages.size(), 1u);

    Tensor gradient(gpuPlacement, TensorDescriptor(DataType::FP32, {3, 2, 2}));
    equation.run({{"v", storage}}, gradient, stream);

    expectNear(copyToCpuValues(gradient, stream),
               {1.0f, 0.0f, 0.0f, 1.0f,
                5.0f, 0.0f, 0.0f, 5.0f,
                9.0f, 0.0f, 0.0f, 9.0f});
}

// A reshape of a view that is not dense is no alias of the view's storage: the kernel that reads it reads the view's elements.
TEST(ExpressionConvenienceOps, ReshapeOfANonDenseStridedViewReadsTheViewsElements) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor storage = makeGpuTensor({2, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}, stream);

    auto x = Expression::input("x");
    auto view = x.stridedView({2}, {4}, 0).reshape({1, 2});
    auto expressionOutputs = Expression::outputs({{"y", view + Expression::constantScalar(1.0)}});
    FusedEquation eq = FusedEquation::compile(expressionOutputs.physicalOutputs(), 0);

    // storage[:, 0] + 1
    const StampedExecutionPlan plan = eq.stamp({{"x", storage}}, stream);
    EXPECT_EQ(plan.stageKindNames(), (std::vector<std::string>{"FusedKernel"}));
    plan.runOn(stream);
    expectNear(copyToCpuValues(plan.getFinalOutputs().at("y"), stream), {1.0f, 5.0f});
    Tensor y(gpuPlacement, TensorDescriptor(DataType::FP32, {1, 2}));
    eq.run({{"x", storage}}, y, stream);
    expectNear(copyToCpuValues(y, stream), {1.0f, 5.0f});
}

TEST(ExpressionConvenienceOps, PreallocatedOutputAliasingInputWaitsForSiblingReaders) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor input = makeGpuTensor({3}, {1.0f, 2.0f, 3.0f}, stream);
    auto x = Expression::input("x");
    auto expression_outputs = Expression::outputs({
        {"norm", x.reduce_norm2(/*reduction_axes=*/{}, /*squeeze_axes=*/{UINT64_MAX}, DataType::FP32)},
        {"state", x + Expression::constantScalar(1.0)},
    });

    FusedEquation equation = FusedEquation::compile(expression_outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream, {}, {{"state", input}});

    // "state" is intentionally in-place, but "norm" still denotes the old x value. The
    // physical output alias therefore needs a write-after-read dependency even though the
    // two logical outputs have no producer/consumer edge in the Expression DAG.
    EXPECT_EQ(plan.stageKindNames(), (std::vector<std::string>{"Reduction", "FusedKernel"}));
    EXPECT_EQ(plan.stageDependencyIndices(), (std::vector<std::vector<uint32_t>>{{}, {0}}));

    plan.run();
    expectNear(copyToCpuValues(plan.output("norm"), stream), {std::sqrt(14.0f)});
    expectNear(copyToCpuValues(input, stream), {2.0f, 3.0f, 4.0f});
}

// Benchmarks time a plan's stages one at a time (StampedExecutionPlan::runStageForDiagnostics): each stage alone writes
// what it writes in the whole plan, and a stage index past the plan throws.
TEST(ExpressionConvenienceOps, EachStageRunsAloneForDiagnostics) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor input = makeGpuTensor({3}, {1.0f, 2.0f, 3.0f}, stream);
    auto x = Expression::input("x");
    auto expression_outputs = Expression::outputs({
        {"norm", x.reduce_norm2(/*reduction_axes=*/{}, /*squeeze_axes=*/{UINT64_MAX}, DataType::FP32)},
        {"doubled", x * Expression::constantScalar(2.0)},
    });
    FusedEquation equation = FusedEquation::compile(expression_outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream);
    ASSERT_EQ(plan.stageCountForDiagnostics(), plan.stageKindNames().size());
    ASSERT_GE(plan.stageCountForDiagnostics(), 2u);

    for (size_t stage = 0; stage < plan.stageCountForDiagnostics(); ++stage) {
        plan.runStageForDiagnostics(stage, stream, {});
    }
    expectNear(copyToCpuValues(plan.output("norm"), stream), {std::sqrt(14.0f)});
    expectNear(copyToCpuValues(plan.output("doubled"), stream), {2.0f, 4.0f, 6.0f});
    EXPECT_THROW(plan.runStageForDiagnostics(plan.stageCountForDiagnostics(), stream, {}), std::runtime_error);
}

// Benchmarks trace a plan's data flow by address (StampedExecutionPlan::stageIoDiagnostics): a reduction, a fused kernel
// and a matmul each report the tensors they read and write, and every output is written by a stage or an output copy.
TEST(ExpressionConvenienceOps, EachStageReportsTheTensorsItReadsAndWrites) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    auto addressOf = [](const Tensor& tensor) { return reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>()); };
    auto readsAddress = [](const StageIoDiagnostic& io, uintptr_t address) {
        return std::any_of(io.reads.begin(), io.reads.end(), [&](const StageTensorDiagnostic& t) { return t.address == address; });
    };
    auto written = [](const StampedExecutionPlan& plan, uintptr_t address) {
        std::vector<StageIoDiagnostic> all = plan.stageIoDiagnostics();
        for (const StageIoDiagnostic& io : plan.outputCopyIoDiagnostics())
            all.push_back(io);
        return std::any_of(all.begin(), all.end(), [&](const StageIoDiagnostic& io) {
            return std::any_of(io.writes.begin(), io.writes.end(), [&](const StageTensorDiagnostic& t) { return t.address == address; });
        });
    };

    Tensor input = makeGpuTensor({3}, {1.0f, 2.0f, 3.0f}, stream);
    auto x = Expression::input("x");
    FusedEquation elementwise = FusedEquation::compile(
        Expression::outputs({
                                {"norm", x.reduce_norm2(/*reduction_axes=*/{}, /*squeeze_axes=*/{UINT64_MAX}, DataType::FP32)},
                                {"doubled", x * Expression::constantScalar(2.0)},
                            })
            .physicalOutputs(),
        0);
    StampedExecutionPlan plan = elementwise.stamp({{"x", input}}, stream);
    const std::vector<std::string> kinds = plan.stageKindNames();
    const std::vector<StageIoDiagnostic> io = plan.stageIoDiagnostics();
    ASSERT_EQ(io.size(), kinds.size());
    bool sawReduction = false, sawFusedKernel = false, sawReadOfX = false;
    for (size_t stage = 0; stage < kinds.size(); ++stage) {
        if (kinds[stage] != "Reduction" && kinds[stage] != "FusedKernel")
            continue;
        sawReduction = sawReduction || kinds[stage] == "Reduction";
        sawFusedKernel = sawFusedKernel || kinds[stage] == "FusedKernel";
        sawReadOfX = sawReadOfX || readsAddress(io[stage], addressOf(input));
        EXPECT_FALSE(io[stage].detail.empty()) << kinds[stage];
        EXPECT_FALSE(io[stage].reads.empty()) << kinds[stage];
        ASSERT_FALSE(io[stage].writes.empty()) << kinds[stage];
        EXPECT_GT(io[stage].writes.front().bytes, 0u);
    }
    EXPECT_TRUE(sawReduction);
    EXPECT_TRUE(sawFusedKernel);
    EXPECT_TRUE(sawReadOfX);
    EXPECT_TRUE(written(plan, addressOf(plan.output("norm"))));
    EXPECT_TRUE(written(plan, addressOf(plan.output("doubled"))));

    Tensor a = Tensor::randoms(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), TensorDescriptor(DataType::FP32, {32, 16}), stream, -1.0, 1.0);
    Tensor b = Tensor::randoms(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), TensorDescriptor(DataType::FP32, {16, 8}), stream, -1.0, 1.0);
    FusedEquation product = FusedEquation::compile(
        Expression::outputs({{"c", Expression::matmul(Expression::input("a"), Expression::input("b"))}}).physicalOutputs(), 0);
    StampedExecutionPlan matmulPlan = product.stamp({{"a", a}, {"b", b}}, stream);
    const std::vector<std::string> matmulKinds = matmulPlan.stageKindNames();
    const std::vector<StageIoDiagnostic> matmulIo = matmulPlan.stageIoDiagnostics();
    const auto matmul = std::find(matmulKinds.begin(), matmulKinds.end(), "Matmul");
    ASSERT_NE(matmul, matmulKinds.end());
    const StageIoDiagnostic& gemm = matmulIo[static_cast<size_t>(matmul - matmulKinds.begin())];
    ASSERT_GE(gemm.reads.size(), 2u);
    EXPECT_EQ(gemm.reads[0].role, "lhs");
    EXPECT_EQ(gemm.reads[0].address, addressOf(a));
    EXPECT_EQ(gemm.reads[0].dims, (std::vector<uint64_t>{32, 16}));
    EXPECT_EQ(gemm.reads[1].role, "rhs");
    EXPECT_EQ(gemm.reads[1].address, addressOf(b));
    ASSERT_EQ(gemm.writes.size(), 1u);
    EXPECT_EQ(gemm.writes[0].dims, (std::vector<uint64_t>{32, 8}));
    EXPECT_NE(gemm.detail.find("m 32 n 8 k 16"), std::string::npos) << gemm.detail;
    EXPECT_TRUE(written(matmulPlan, addressOf(matmulPlan.output("c"))));
}

// AutoDiff hands a matmul its upstream gradient through a cast to the operand dtype, and a bias gradient reduces that
// gradient itself. Where the cast changes nothing (BF16 to BF16) the two are one value: the activation gradient is
// written once, and the GEMMs and the bias reduction read the same tensor (thor_expression_split_benchmark found it
// written twice, a full extra pass over the hidden value).
TEST(ExpressionConvenienceOps, BiasAndMatmulGradientsReadOneActivationGradient) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    constexpr DataType bf16 = DataType::BF16;
    const Expression x = Expression::input("x", bf16, bf16);
    const Expression w = Expression::input("w", bf16, bf16);
    const Expression b = Expression::input("b", bf16, bf16);
    const Expression h = (Expression::matmul(x, w, false, false, DataType::FP32, bf16) + b).gelu();
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"h", h}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x", "w", "b"}, "dh");
    auto make = [&](std::vector<uint64_t> dims) { return Tensor::randoms(gpu, TensorDescriptor(bf16, dims), stream, -1.0, 1.0); };
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair(
        {{"x", make({64, 32})}, {"w", make({32, 48})}, {"b", make({48})}, {"dh", make({64, 48})}}, stream);
    forwardPlan.run();
    backwardPlan.run();
    stream.synchronize();

    const std::vector<std::string> kinds = backwardPlan.stageKindNames();
    const std::vector<StageIoDiagnostic> io = backwardPlan.stageIoDiagnostics();
    ASSERT_EQ(io.size(), kinds.size());
    size_t activationGradientWrites = 0;
    std::vector<uintptr_t> matmulReads;
    std::optional<uintptr_t> reductionRead;
    for (size_t stage = 0; stage < kinds.size(); ++stage) {
        if (kinds[stage] == "FusedKernel") {
            for (const StageTensorDiagnostic& written : io[stage].writes)
                activationGradientWrites += written.dims == std::vector<uint64_t>{64, 48} ? 1u : 0u;
        } else if (kinds[stage] == "Matmul") {
            for (const StageTensorDiagnostic& read : io[stage].reads)
                matmulReads.push_back(read.address);
        } else if (kinds[stage] == "Reduction") {
            ASSERT_FALSE(io[stage].reads.empty());
            reductionRead = io[stage].reads.front().address;
        }
    }
    EXPECT_EQ(activationGradientWrites, 1u);
    ASSERT_TRUE(reductionRead.has_value());
    EXPECT_NE(std::find(matmulReads.begin(), matmulReads.end(), reductionRead.value()), matmulReads.end())
        << "the bias reduction should read the tensor the GEMMs read";
}

// A stage whose output the caller sees through a reshape writes the caller's tensor itself: no copy after the stages.
// Before 2258 the softmax, reduction, scan, segmented, embedding, attention and CUDA kernel stages looked the caller's
// tensor up by their own output's name, which a reshaped output does not carry, so they wrote a tensor of their own
// and the plan copied it into the caller's; before 2259 a strided view with dense strides was not followed either.
TEST(ExpressionConvenienceOps, AReshapedStageOutputIsWrittenIntoTheCallersTensor) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    auto addressOf = [](const Tensor& tensor) { return reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>()); };

    std::vector<float> values(24);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = 0.25f * static_cast<float>(i % 7) - 0.5f;
    const Tensor x = makeGpuTensor({4, 6}, values, stream);

    const Expression input = Expression::input("x");
    const Expression probabilities = input.softmax(CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_INSTANCE);
    const Expression sums = input.reduce_sum({1}, {1});
    // A layer's output view of its result (SegmentedReduction's): a strided view with dense strides at offset 0.
    const Expression maxima = input.reduce_max({1}, {1});
    FusedEquation reshaped = FusedEquation::compile(Expression::outputs({{"p", probabilities.reshape({2, 2, 6})},
                                                                         {"s", sums.reshape({2, 2})},
                                                                         {"m", maxima.stridedView({2, 2}, {2, 1}, 0)}})
                                                        .physicalOutputs(),
                                                    0);
    FusedEquation plain =
        FusedEquation::compile(Expression::outputs({{"p", probabilities}, {"s", sums}, {"m", maxima}}).physicalOutputs(), 0);

    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    const Tensor p(gpu, TensorDescriptor(DataType::FP32, {2, 2, 6}));
    const Tensor s(gpu, TensorDescriptor(DataType::FP32, {2, 2}));
    const Tensor m(gpu, TensorDescriptor(DataType::FP32, {2, 2}));
    StampedExecutionPlan plan = reshaped.stamp({{"x", x}}, stream, {}, {{"p", p}, {"s", s}, {"m", m}});
    StampedExecutionPlan expected = plain.stamp({{"x", x}}, stream);
    plan.run();
    expected.run();
    stream.synchronize();

    EXPECT_EQ(plan.outputCopyCountForDiagnostics(), 0u);
    std::vector<uintptr_t> written;
    for (const StageIoDiagnostic& io : plan.stageIoDiagnostics())
        for (const StageTensorDiagnostic& tensor : io.writes)
            written.push_back(tensor.address);
    EXPECT_NE(std::find(written.begin(), written.end(), addressOf(p)), written.end()) << "the softmax should write p";
    EXPECT_NE(std::find(written.begin(), written.end(), addressOf(s)), written.end()) << "the reduction should write s";
    EXPECT_NE(std::find(written.begin(), written.end(), addressOf(m)), written.end()) << "the reduction should write m";
    expectNear(copyToCpuValues(plan.output("p"), stream), copyToCpuValues(expected.output("p"), stream));
    expectNear(copyToCpuValues(plan.output("s"), stream), copyToCpuValues(expected.output("s"), stream));
    expectNear(copyToCpuValues(plan.output("m"), stream), copyToCpuValues(expected.output("m"), stream));
}

TEST(ExpressionConvenienceOps, MaskedLowPrecisionValueReductionDoesNotMaterializeFp32CompatibilityTensor) {
    for (DataType sourceDType : {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16}) {
        Expression values = Expression::input("values", DataType::FP32, sourceDType);
        Expression validity = Expression::input("validity", DataType::FP32, DataType::FP32);
        Expression masked = (values * validity).withOutputDType(sourceDType);
        PhysicalOutputs outputs = Expression::outputs({{"sum", masked.reduce_sum({0, 1}, {0}, DataType::FP32)}}).physicalOutputs();

        ASSERT_EQ(outputs.expr->inputs.size(), 2u);
        std::vector<DataType> inputDTypes(outputs.expr->inputs.size(), DataType::FP32);
        for (const NamedInput& input : outputs.expr->inputs) {
            if (input.name == "values")
                inputDTypes.at(input.slot) = sourceDType;
        }
        ASSERT_NO_THROW(resolveOutputsDTypesInPlace(outputs, inputDTypes));

        const ExprNode& reduction = outputNode(outputs);
        ASSERT_EQ(reduction.op, ExprOp::REDUCE_SUM);
        ASSERT_NE(reduction.lhs, UINT32_MAX);
        ASSERT_LT(reduction.lhs, outputs.expr->nodes.size());
        const std::optional<DataType> parentStorage = materializedValueStorageDType(*outputs.expr, reduction.lhs);
        ASSERT_TRUE(parentStorage.has_value());
        EXPECT_EQ(parentStorage.value(), sourceDType);
        ASSERT_TRUE(reduction.output_dtype.has_value());
        EXPECT_EQ(reduction.output_dtype.value(), DataType::FP32);
    }
}

TEST(ExpressionConvenienceOps, DenseValueReductionsExecuteThroughTheCentralReductionUtility) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor input = makeGpuTensor({2, 3}, {-2.0f, 1.0f, 3.0f, 4.0f, -1.0f, 2.0f}, stream);
    auto x = Expression::input("x");
    auto expression_outputs = Expression::outputs({
        {"sum", x.reduce_sum({1}, {1})},
        {"product", x.reduce_prod({1}, {1})},
        {"minimum", x.reduce_min({1}, {1})},
        {"maximum", x.reduce_max({1}, {1})},
        {"mean", x.reduce_mean({1}, {1})},
        {"norm1", x.reduce_norm1({1}, {1})},
        {"norm2", x.reduce_norm2({1}, {1})},
        {"sum_squares", x.reduce_sum_squares({1}, {1}, DataType::FP32)},
    });

    FusedEquation equation = FusedEquation::compile(expression_outputs.physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", input}}, stream);
    plan.run();

    expectNear(copyToCpuValues(plan.output("sum"), stream), {2.0f, 5.0f});
    expectNear(copyToCpuValues(plan.output("product"), stream), {-6.0f, -8.0f});
    expectNear(copyToCpuValues(plan.output("minimum"), stream), {-2.0f, -1.0f});
    expectNear(copyToCpuValues(plan.output("maximum"), stream), {3.0f, 4.0f});
    expectNear(copyToCpuValues(plan.output("mean"), stream), {2.0f / 3.0f, 5.0f / 3.0f});
    expectNear(copyToCpuValues(plan.output("norm1"), stream), {6.0f, 7.0f});
    expectNear(copyToCpuValues(plan.output("norm2"), stream), {std::sqrt(14.0f), std::sqrt(21.0f)});
    expectNear(copyToCpuValues(plan.output("sum_squares"), stream), {14.0f, 21.0f});
}

TEST(ExpressionConvenienceOps, SumSquaresReductionRoundTripsExpressionDefinition) {
    Expression x = Expression::input("x", DataType::FP32, DataType::FP16);
    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(
        Expression::outputs({{"sum_squares", x.reduce_sum_squares({1}, {1}, DataType::FP32)}}));

    const nlohmann::json payload = definition.architectureJson();
    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);
    EXPECT_EQ(loaded.architectureJson(), payload);
    EXPECT_EQ(loaded.content_hash, definition.content_hash);
}

TEST(ExpressionConvenienceOps, SumSquaresReductionBackwardProducesTwoXTimesUpstream) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    FusedEquation forward = FusedEquation::compile(
        Expression::outputs({{"y", x.reduce_sum_squares({1}, {1}, DataType::FP32)}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");

    Tensor xTensor = makeGpuTensor({2, 3}, {-2.0f, 1.0f, 3.0f, 4.0f, -1.0f, 2.0f}, stream);
    Tensor dy = makeGpuTensor({2}, {0.5f, -2.0f}, stream);
    StampedExecutionPlan plan = backward.stamp({{"x", xTensor}, {"dy", dy}}, stream);
    plan.run();

    expectNear(copyToCpuValues(plan.output("x_grad"), stream),
               {-2.0f, 1.0f, 3.0f, -16.0f, 4.0f, -8.0f});
}

TEST(ExpressionConvenienceOps, SumSquaresReductionDoesNotMaterializePointwiseSquare) {
    for (DataType sourceDType : {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16}) {
        Expression x = Expression::input("x", DataType::FP32, sourceDType);
        PhysicalOutputs outputs = Expression::outputs(
            {{"sum_squares", x.reduce_sum_squares({1}, {1}, DataType::FP32)}}).physicalOutputs();

        ASSERT_NO_THROW(resolveOutputsDTypesInPlace(outputs, {sourceDType}));
        const ExprNode& reduction = outputNode(outputs);
        ASSERT_EQ(reduction.op, ExprOp::REDUCE_SUM_SQUARES);
        ASSERT_NE(reduction.lhs, UINT32_MAX);
        ASSERT_LT(reduction.lhs, outputs.expr->nodes.size());
        EXPECT_EQ(outputs.expr->nodes[reduction.lhs].op, ExprOp::INPUT);
        const std::optional<DataType> parentStorage = materializedValueStorageDType(*outputs.expr, reduction.lhs);
        ASSERT_TRUE(parentStorage.has_value());
        EXPECT_EQ(parentStorage.value(), sourceDType);
        ASSERT_TRUE(reduction.output_dtype.has_value());
        EXPECT_EQ(reduction.output_dtype.value(), DataType::FP32);
    }
}

TEST(NewtonSchulzOrthogonalization, FrobeniusNormalizationUsesDirectNorm2Reduction) {
    NewtonSchulzOrthogonalizationOptions options;
    options.numIterations = 0;
    Expression normalized = newtonSchulzOrthogonalize(Expression::input("x"), 3, 4, options);
    PhysicalOutputs outputs = Expression::outputs({{"y", normalized}}).physicalOutputs();

    bool foundNorm2 = false;
    for (const ExprNode& node : outputs.expr->nodes) {
        foundNorm2 = foundNorm2 || node.op == ExprOp::REDUCE_NORM2;
        EXPECT_NE(node.op, ExprOp::REDUCE_SUM);
    }
    EXPECT_TRUE(foundNorm2);
}

TEST(NewtonSchulzOrthogonalization, RejectsInvalidOptions) {
    auto x = Expression::input("x");
    EXPECT_THROW((void)newtonSchulzOrthogonalize(x, 0, 4), std::logic_error);
    EXPECT_THROW((void)newtonSchulzOrthogonalize(x, 4, 0), std::logic_error);

    NewtonSchulzOrthogonalizationOptions options;
    options.epsilon = 0.0;
    EXPECT_THROW((void)newtonSchulzOrthogonalize(x, 4, 4, options), std::logic_error);

    options.epsilon = 1.0e-8;
    options.coefficientA = std::numeric_limits<double>::infinity();
    EXPECT_THROW((void)newtonSchulzOrthogonalize(x, 4, 4, options), std::logic_error);

    options.coefficientA = 3.4445;
    options.computeDType = DataType::INT8;
    EXPECT_THROW((void)newtonSchulzOrthogonalize(x, 4, 4, options), std::invalid_argument);
}

TEST(NewtonSchulzOrthogonalization, Bf16ComputeStoresIterateInBf16AndNormalizesInFp32) {
    NewtonSchulzOrthogonalizationOptions options;
    options.numIterations = 2;
    options.computeDType = DataType::BF16;
    options.outputDType = DataType::FP32;
    Expression y = newtonSchulzOrthogonalize(Expression::input("x", DataType::FP32, DataType::FP32), 3, 4, options);
    PhysicalOutputs outputs = Expression::outputs({{"y", y}}).physicalOutputs();

    uint32_t numMatmuls = 0;
    for (const ExprNode& node : outputs.expr->nodes) {
        if (isMatmulOp(node.op)) {
            ++numMatmuls;
            ASSERT_TRUE(node.compute_dtype.has_value());
            EXPECT_EQ(node.compute_dtype.value(), DataType::BF16);
            if (node.output_dtype.has_value()) {
                EXPECT_EQ(node.output_dtype.value(), DataType::BF16);
            }
        }
        if (node.op == ExprOp::REDUCE_NORM2) {
            ASSERT_TRUE(node.compute_dtype.has_value());
            EXPECT_EQ(node.compute_dtype.value(), DataType::FP32);
        }
    }
    EXPECT_GE(numMatmuls, 2u * options.numIterations);
}

TEST(NewtonSchulzOrthogonalization, Bf16AndTf32ComputeMatchCpuReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t rows = 3;
    constexpr uint64_t cols = 5;
    const std::vector<float> inputValues = {0.8f, -0.4f, 1.2f, 0.5f, -1.1f, 0.3f, 0.7f, -0.9f, 0.2f, 1.4f, -0.6f, 0.1f, 0.9f, -1.3f, 0.4f};
    Tensor x = makeGpuTensor({rows, cols}, inputValues, stream);

    for (DataType computeDType : {DataType::BF16, DataType::TF32}) {
        NewtonSchulzOrthogonalizationOptions options;
        options.numIterations = 5;
        options.computeDType = computeDType;
        options.outputDType = DataType::FP32;
        auto expressionOutputs = Expression::outputs({{"y", newtonSchulzOrthogonalize(Expression::input("x"), rows, cols, options)}});
        Tensor y = runExpressionOutput(expressionOutputs, {{"x", x}}, "y", stream);

        NewtonSchulzOrthogonalizationOptions referenceOptions = options;
        referenceOptions.computeDType = DataType::FP32;
        // BF16 keeps 8 mantissa bits through 15 GEMMs; TF32 keeps 10 in the multiplies only.
        const float tolerance = computeDType == DataType::BF16 ? 4.0e-2f : 1.0e-2f;
        expectNear(copyToCpuValues(y, stream),
                   toFloatValues(newtonSchulzCpu(inputValues, rows, cols, referenceOptions)),
                   tolerance);
    }
}

TEST(NewtonSchulzOrthogonalization, WideMatrixMatchesCpuReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t rows = 2;
    constexpr uint64_t cols = 4;
    const std::vector<float> inputValues = {
        0.8f,
        -0.4f,
        1.2f,
        0.5f,
        -1.1f,
        0.3f,
        0.7f,
        -0.9f,
    };
    Tensor x = makeGpuTensor({rows, cols}, inputValues, stream);

    NewtonSchulzOrthogonalizationOptions options;
    options.numIterations = 3;
    auto expressionOutputs = Expression::outputs({{"y", newtonSchulzOrthogonalize(Expression::input("x"), rows, cols, options)}});
    Tensor y = runExpressionOutput(expressionOutputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{rows, cols}));
    expectNear(copyToCpuValues(y, stream), toFloatValues(newtonSchulzCpu(inputValues, rows, cols, options)), 2.0e-4f);
}

// A tall matrix iterates on X^T X with the right polynomial, untransposed: transposing it, running the left polynomial
// and transposing back is the same computation (the same Gram matrices and GEMM sizes) with transpose kernels around it.
TEST(NewtonSchulzOrthogonalization, TallMatrixIteratesOnItsShortSideWithoutTransposing) {
    NewtonSchulzOrthogonalizationOptions options;
    options.numIterations = 3;
    const PhysicalOutputs outputs =
        Expression::outputs({{"y", newtonSchulzOrthogonalize(Expression::input("x"), 4, 2, options)}}).physicalOutputs();
    for (const ExprNode& node : outputs.expr->nodes) {
        EXPECT_FALSE(isTransposeOp(node.op)) << "node " << opName(node.op);
    }

    // The two formulations agree (CPU, in double).
    const std::vector<float> tall = {0.8f, -0.4f, 1.2f, 0.5f, -1.1f, 0.3f, 0.7f, -0.9f};
    std::vector<float> wide(tall.size());
    for (uint64_t r = 0; r < 4; ++r) {
        for (uint64_t c = 0; c < 2; ++c) {
            wide[c * 4 + r] = tall[r * 2 + c];
        }
    }
    const std::vector<double> direct = newtonSchulzCpu(tall, 4, 2, options);
    const std::vector<double> viaTranspose = transposeCpu(newtonSchulzCpu(wide, 2, 4, options), 2, 4);
    ASSERT_EQ(direct.size(), viaTranspose.size());
    for (size_t i = 0; i < direct.size(); ++i) {
        EXPECT_NEAR(direct[i], viaTranspose[i], 1.0e-12) << "element " << i;
    }
}

TEST(NewtonSchulzOrthogonalization, TallMatrixMatchesCpuReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t rows = 4;
    constexpr uint64_t cols = 2;
    const std::vector<float> inputValues = {
        0.8f,
        -0.4f,
        1.2f,
        0.5f,
        -1.1f,
        0.3f,
        0.7f,
        -0.9f,
    };
    Tensor x = makeGpuTensor({rows, cols}, inputValues, stream);

    NewtonSchulzOrthogonalizationOptions options;
    options.numIterations = 3;
    auto expressionOutputs = Expression::outputs({{"y", newtonSchulzOrthogonalize(Expression::input("x"), rows, cols, options)}});
    Tensor y = runExpressionOutput(expressionOutputs, {{"x", x}}, "y", stream);

    EXPECT_EQ(y.getDimensions(), (std::vector<uint64_t>{rows, cols}));
    expectNear(copyToCpuValues(y, stream), toFloatValues(newtonSchulzCpu(inputValues, rows, cols, options)), 2.0e-4f);
}

TEST(ExpressionConvenienceOps, Uint64RowLengthDifferenceIsExactBeforeFloatingConversion) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    // Values above 2^24 deliberately distinguish exact UINT64 subtraction from the incorrect
    // "cast offsets to FP32, then subtract" implementation.
    Tensor starts = makeGpuUint64Tensor({2}, {16777216ULL, 16777220ULL}, stream);
    Tensor ends = makeGpuUint64Tensor({2}, {16777219ULL, 16777225ULL}, stream);

    Expression exactLengths = (Expression::input("ends") - Expression::input("starts")).cast(DataType::FP32);
    Tensor result =
        runExpressionOutput(Expression::outputs({{"lengths", exactLengths}}), {{"starts", starts}, {"ends", ends}}, "lengths", stream);

    expectNear(copyToCpuValues(result, stream), {3.0f, 5.0f}, 0.0f);
}

TEST(ExpressionConvenienceOps, DynamicNtkRuntimeEffectiveSequenceLengthControlsForwardAndBackward) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> xValues(24);
    std::vector<float> dyValues(24);
    for (uint64_t i = 0; i < xValues.size(); ++i) {
        xValues[i] = 0.05f * static_cast<float>(i + 1);
        dyValues[i] = 0.03f * static_cast<float>((i % 7) + 1);
    }
    Tensor x = makeGpuTensor({1, 6, 1, 4}, xValues, stream);
    Tensor lengths = makeGpuUint32Tensor({2}, {4U, 2U}, stream);
    Tensor dy = makeGpuTensor({1, 6, 1, 4}, dyValues, stream);

    RotaryPositionEmbeddingOptions dynamicOptions;
    dynamicOptions.sequence_axis = 1;
    dynamicOptions.head_dim_axis = 3;
    dynamicOptions.rotary_dim = 4;
    dynamicOptions.scaling_kind = RotaryScalingKind::DynamicNTK;
    dynamicOptions.scaling_factor = 2.0;
    dynamicOptions.original_max_position_embeddings = 4;
    dynamicOptions.output_dtype = DataType::FP32;
    dynamicOptions.compute_dtype = DataType::FP32;

    RotaryPositionEmbeddingOptions unscaledOptions = dynamicOptions;
    unscaledOptions.scaling_kind = RotaryScalingKind::None;

    Expression xExpr = Expression::input("x");
    Expression maxLength = Expression::input("lengths").cast(DataType::FP32).reduce_max({0}, {});
    Outputs runtimeOutputs =
        Expression::outputs({{"y", xExpr.rotaryPositionEmbeddingWithEffectiveSequenceLength(maxLength, dynamicOptions)}});
    Outputs referenceOutputs = Expression::outputs({{"y", xExpr.rotaryPositionEmbedding(unscaledOptions)}});
    Outputs physicalExtentOutputs = Expression::outputs({{"y", xExpr.rotaryPositionEmbedding(dynamicOptions)}});

    const auto runtimeValues = copyToCpuValues(runExpressionOutput(runtimeOutputs, {{"x", x}, {"lengths", lengths}}, "y", stream), stream);
    const auto referenceValues = copyToCpuValues(runExpressionOutput(referenceOutputs, {{"x", x}}, "y", stream), stream);
    const auto physicalExtentValues = copyToCpuValues(runExpressionOutput(physicalExtentOutputs, {{"x", x}}, "y", stream), stream);

    // max(lengths)=4 does not activate Dynamic-NTK, even though physical S=6 would.
    expectNear(runtimeValues, referenceValues, 2.0e-5f);
    bool differsFromPhysicalExtent = false;
    for (uint64_t i = 0; i < runtimeValues.size(); ++i) {
        differsFromPhysicalExtent |= std::fabs(runtimeValues[i] - physicalExtentValues[i]) > 1.0e-4f;
    }
    EXPECT_TRUE(differsFromPhysicalExtent);

    const auto runtimeGradients = runBackwardValues(runtimeOutputs, {{"x", x}, {"lengths", lengths}, {"dy", dy}}, {"x"}, "dy", stream);
    const auto referenceGradients = runBackwardValues(referenceOutputs, {{"x", x}, {"dy", dy}}, {"x"}, "dy", stream);
    expectNear(runtimeGradients.at("x_grad"), referenceGradients.at("x_grad"), 2.0e-5f);
}

TEST(ExpressionConvenienceOps, LongRopeRuntimeEffectiveSequenceLengthSelectsShortFactors) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> xValues(24);
    std::vector<float> dyValues(24);
    for (uint64_t i = 0; i < xValues.size(); ++i) {
        xValues[i] = 0.04f * static_cast<float>(i + 1);
        dyValues[i] = 0.02f * static_cast<float>((i % 5) + 1);
    }
    Tensor x = makeGpuTensor({1, 6, 1, 4}, xValues, stream);
    Tensor lengths = makeGpuUint32Tensor({2}, {4U, 2U}, stream);
    Tensor dy = makeGpuTensor({1, 6, 1, 4}, dyValues, stream);

    RotaryPositionEmbeddingOptions longOptions;
    longOptions.sequence_axis = 1;
    longOptions.head_dim_axis = 3;
    longOptions.rotary_dim = 4;
    longOptions.scaling_kind = RotaryScalingKind::LongRope;
    longOptions.scaling_factor = 2.0;
    longOptions.original_max_position_embeddings = 4;
    longOptions.attention_factor = 1.0;
    longOptions.long_rope_short_factors = {1.0, 1.0};
    longOptions.long_rope_long_factors = {2.0, 2.0};
    longOptions.output_dtype = DataType::FP32;
    longOptions.compute_dtype = DataType::FP32;

    RotaryPositionEmbeddingOptions shortReference = longOptions;
    shortReference.scaling_kind = RotaryScalingKind::None;

    Expression xExpr = Expression::input("x");
    Expression maxLength = Expression::input("lengths").cast(DataType::FP32).reduce_max({0}, {});
    Outputs runtimeOutputs = Expression::outputs({{"y", xExpr.rotaryPositionEmbeddingWithEffectiveSequenceLength(maxLength, longOptions)}});
    Outputs shortReferenceOutputs = Expression::outputs({{"y", xExpr.rotaryPositionEmbedding(shortReference)}});
    Outputs physicalExtentOutputs = Expression::outputs({{"y", xExpr.rotaryPositionEmbedding(longOptions)}});

    const auto runtimeValues = copyToCpuValues(runExpressionOutput(runtimeOutputs, {{"x", x}, {"lengths", lengths}}, "y", stream), stream);
    const auto shortValues = copyToCpuValues(runExpressionOutput(shortReferenceOutputs, {{"x", x}}, "y", stream), stream);
    const auto physicalExtentValues = copyToCpuValues(runExpressionOutput(physicalExtentOutputs, {{"x", x}}, "y", stream), stream);

    // max(lengths)=4 must select short factors; physical S=6 would incorrectly select long factors.
    expectNear(runtimeValues, shortValues, 2.0e-5f);
    bool differsFromPhysicalExtent = false;
    for (uint64_t i = 0; i < runtimeValues.size(); ++i) {
        differsFromPhysicalExtent |= std::fabs(runtimeValues[i] - physicalExtentValues[i]) > 1.0e-4f;
    }
    EXPECT_TRUE(differsFromPhysicalExtent);

    const auto runtimeGradients = runBackwardValues(runtimeOutputs, {{"x", x}, {"lengths", lengths}, {"dy", dy}}, {"x"}, "dy", stream);
    const auto referenceGradients = runBackwardValues(shortReferenceOutputs, {{"x", x}, {"dy", dy}}, {"x"}, "dy", stream);
    expectNear(runtimeGradients.at("x_grad"), referenceGradients.at("x_grad"), 2.0e-5f);
}

TEST(ExpressionConvenienceOps, RuntimeEffectiveSequenceLengthMustBeScalarMetadata) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor x = makeGpuTensor({1, 4, 1, 4}, std::vector<float>(16, 0.25f), stream);
    Tensor lengths = makeGpuUint32Tensor({2}, {4U, 2U}, stream);

    RotaryPositionEmbeddingOptions options;
    options.sequence_axis = 1;
    options.head_dim_axis = 3;
    options.rotary_dim = 4;
    options.scaling_kind = RotaryScalingKind::DynamicNTK;
    options.scaling_factor = 2.0;
    options.original_max_position_embeddings = 4;
    options.output_dtype = DataType::FP32;
    options.compute_dtype = DataType::FP32;

    Outputs outputs = Expression::outputs(
        {{"y", Expression::input("x").rotaryPositionEmbeddingWithEffectiveSequenceLength(Expression::input("lengths"), options)}});
    FusedEquation equation = FusedEquation::compile(outputs.physicalOutputs(), 0);
    EXPECT_THROW((void)equation.stamp({{"x", x}, {"lengths", lengths}}, stream), std::runtime_error);
}

TEST(ExpressionConvenienceOps, RopeExplicitPositionIdsMatchRowLocalScalarOffsetForwardAndBackward) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    std::vector<float> xValues(16);
    std::vector<float> dyValues(16);
    for (uint64_t i = 0; i < xValues.size(); ++i) {
        xValues[i] = 0.07f * static_cast<float>(i + 1);
        dyValues[i] = 0.03f * static_cast<float>((i % 5) + 1);
    }
    Tensor packed = makeGpuTensor({4, 1, 4}, xValues, stream);
    Tensor denseRows = makeGpuTensor({2, 2, 1, 4}, xValues, stream);
    Tensor positions = makeGpuTensor({4}, {7.0f, 8.0f, 7.0f, 8.0f}, stream);
    Tensor packedDy = makeGpuTensor({4, 1, 4}, dyValues, stream);
    Tensor denseDy = makeGpuTensor({2, 2, 1, 4}, dyValues, stream);

    RotaryPositionEmbeddingOptions packedOptions;
    packedOptions.sequence_axis = 0;
    packedOptions.head_dim_axis = 2;
    packedOptions.rotary_dim = 4;
    packedOptions.output_dtype = DataType::FP32;
    packedOptions.compute_dtype = DataType::FP32;

    RotaryPositionEmbeddingOptions denseOptions = packedOptions;
    denseOptions.sequence_axis = 1;
    denseOptions.head_dim_axis = 3;
    denseOptions.position_offset = 7;

    Outputs packedOutputs = Expression::outputs({{
        "y", Expression::input("x").rotaryPositionEmbeddingWithPositionIds(Expression::input("positions"), packedOptions)}});
    Outputs denseOutputs = Expression::outputs({{"y", Expression::input("x").rotaryPositionEmbedding(denseOptions)}});

    const auto packedValues =
        copyToCpuValues(runExpressionOutput(packedOutputs, {{"x", packed}, {"positions", positions}}, "y", stream), stream);
    const auto denseValues = copyToCpuValues(runExpressionOutput(denseOutputs, {{"x", denseRows}}, "y", stream), stream);
    expectNear(packedValues, denseValues, 2.0e-5f);

    const auto packedGradients =
        runBackwardValues(packedOutputs, {{"x", packed}, {"positions", positions}, {"dy", packedDy}}, {"x"}, "dy", stream);
    const auto denseGradients = runBackwardValues(denseOutputs, {{"x", denseRows}, {"dy", denseDy}}, {"x"}, "dy", stream);
    expectNear(packedGradients.at("x_grad"), denseGradients.at("x_grad"), 2.0e-5f);
}

TEST(ExpressionConvenienceOps, RopeExplicitPositionIdsRoundTripExpressionDefinition) {
    RotaryPositionEmbeddingOptions options;
    options.sequence_axis = 0;
    options.head_dim_axis = 2;
    options.rotary_dim = 4;
    options.output_dtype = DataType::FP32;
    options.compute_dtype = DataType::FP32;

    Outputs outputs = Expression::outputs(
        {{"y", Expression::input("x").rotaryPositionEmbeddingWithPositionIds(Expression::input("positions"), options)}});
    ExpressionDefinition definition = ExpressionDefinition::fromOutputs(outputs);
    const nlohmann::json payload = definition.architectureJson();
    ExpressionDefinition loaded = ExpressionDefinition::deserialize(payload);

    EXPECT_EQ(loaded.architectureJson(), payload);
    EXPECT_EQ(loaded.content_hash, definition.content_hash);
    bool foundExplicitPositions = false;
    for (const ExprNode& node : loaded.outputs.expr->nodes) {
        if (node.op == ExprOp::ROPE) {
            EXPECT_NE(node.rope_position_ids_node, UINT32_MAX);
            foundExplicitPositions = true;
        }
    }
    EXPECT_TRUE(foundExplicitPositions);
}

TEST(ExpressionConvenienceOps, RopeExplicitPositionIdsRejectNonzeroScalarOffset) {
    RotaryPositionEmbeddingOptions options;
    options.position_offset = 3;
    EXPECT_THROW((void)Expression::input("x").rotaryPositionEmbeddingWithPositionIds(Expression::input("positions"), options),
                 std::runtime_error);
}

#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

// AutoDiff recomputes deterministic elementwise forward values inside backward from the one value they depend on,
// instead of retaining each of them from the real forward (BackwardGraphBuilder::isRecomputedInBackward, in
// BackwardGraphBuilder.h).

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

bool haveCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

ExprOp requiredOp(const PhysicalOutputs& forward, const ForwardValueRequirement& requirement) {
    return forward.expr->nodes.at(requirement.forward_node_index).op;
}

bool isMatmulLike(ExprOp op) { return op == ExprOp::MATMUL || op == ExprOp::GEMM; }

BackwardBuildResult backwardFor(const PhysicalOutputs& forward,
                                const std::vector<std::string>& wrt,
                                const std::unordered_map<std::string, std::vector<uint64_t>>& dims) {
    return buildBackwardOutputsWithForwardValueRequirements(forward,
                                                            wrt,
                                                            std::unordered_map<std::string, std::string>{{"y", "dy"}},
                                                            std::unordered_map<std::string, DataType>{{"y", DataType::FP32}},
                                                            dims);
}

BackwardBuildResult backwardForX(const PhysicalOutputs& forward,
                                 const std::unordered_map<std::string, std::vector<uint64_t>>& dims) {
    return backwardFor(forward, {"x"}, dims);
}

// The value the forward's second matmul reads as its left operand (the hidden value of y = act(x w1) w2).
uint32_t secondMatmulLhs(const PhysicalOutputs& forward) {
    for (const ExprNode& node : forward.expr->nodes) {
        if (isMatmulLike(node.op) && forward.expr->nodes.at(node.lhs).op != ExprOp::INPUT)
            return node.lhs;
    }
    ADD_FAILURE() << "No matmul reads a computed left operand.";
    return UINT32_MAX;
}

Tensor gpuTensor(const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(DataType::FP32, dims));
    for (size_t i = 0; i < values.size(); ++i)
        cpu.getMemPtr<float>()[i] = values[i];
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

std::vector<float> hostValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    return std::vector<float>(cpu.getMemPtr<float>(), cpu.getMemPtr<float>() + gpu.getTotalNumElements());
}

}  // namespace

TEST(ElementwiseRecomputeAutoDiff, GeluOverAMatmulRetainsOnlyTheMatmulOutput) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression projection = Expression::matmul(x, w, false, false, DataType::FP32, DataType::FP32);
    // GELU = p * normcdf(p) is internal; y = tanh(GELU) is the public output.
    const PhysicalOutputs forward = Expression::outputs({{"y", projection.gelu().tanh()}}).physicalOutputs();

    const BackwardBuildResult backward = backwardForX(forward, {{"x", {2, 3}}, {"w", {3, 4}}});

    // TANH's VJP reads y (public: kept anyway). GELU's VJP reads p and normcdf(p): p is retained, normcdf(p) is
    // recomputed from it. Nothing elementwise and internal is retained.
    ASSERT_EQ(backward.forward_value_requirements.size(), 2u);
    bool retains_output = false;
    bool retains_matmul = false;
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements) {
        EXPECT_EQ(requirement.kind, ForwardValueRequirementKind::NodeOutput);
        if (requirement.forward_node_index == forward.outputs.front().node_idx)
            retains_output = true;
        else if (isMatmulLike(requiredOp(forward, requirement)))
            retains_matmul = true;
        else
            ADD_FAILURE() << "Retained an internal " << opName(requiredOp(forward, requirement)) << " value.";
    }
    EXPECT_TRUE(retains_output);
    EXPECT_TRUE(retains_matmul);
}

TEST(ElementwiseRecomputeAutoDiff, AChainOverInputsRetainsNothing) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression inner = (x * x + Expression::constantScalar(1.0)).exp();
    const PhysicalOutputs forward = Expression::outputs({{"y", inner.sin()}}).physicalOutputs();

    const BackwardBuildResult backward = backwardForX(forward, {{"x", {2, 4}}});

    EXPECT_TRUE(backward.forward_value_requirements.empty())
        << "SIN's VJP reads exp(x * x + 1), which backward recomputes from x.";
}

TEST(ElementwiseRecomputeAutoDiff, AValueOverTwoRetainedValuesIsRetainedItself) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w1 = Expression::input("w1", DataType::FP32, DataType::FP32);
    const Expression w2 = Expression::input("w2", DataType::FP32, DataType::FP32);
    const Expression a = Expression::matmul(x, w1, false, false, DataType::FP32, DataType::FP32);
    const Expression b = Expression::matmul(x, w2, false, false, DataType::FP32, DataType::FP32);
    // exp(a * b) depends on two matmul outputs. Recomputing it could retain both where it alone would do, so it is
    // retained. (Here MUL's own VJP reads a and b too.)
    const PhysicalOutputs forward = Expression::outputs({{"y", (a * b).exp().sin()}}).physicalOutputs();

    const BackwardBuildResult backward =
        backwardForX(forward, {{"x", {2, 3}}, {"w1", {3, 4}}, {"w2", {3, 4}}});

    uint32_t exp_count = 0;
    uint32_t matmul_count = 0;
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements) {
        const ExprOp op = requiredOp(forward, requirement);
        exp_count += op == ExprOp::EXP ? 1u : 0u;
        matmul_count += isMatmulLike(op) ? 1u : 0u;
    }
    EXPECT_EQ(exp_count, 1u);
    EXPECT_EQ(matmul_count, 2u);
    EXPECT_EQ(backward.forward_value_requirements.size(), 3u);
}

TEST(ElementwiseRecomputeAutoDiff, RecomputedValuesGiveTheExactGradient) {
    if (!haveCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    constexpr uint64_t rows = 4;
    constexpr uint64_t inner = 8;
    constexpr uint64_t columns = 5;
    Stream stream(0);

    const Expression x_expr = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w_expr = Expression::input("w", DataType::FP32, DataType::FP32);
    const Expression p = Expression::matmul(x_expr, w_expr, false, false, DataType::FP32, DataType::FP32);
    // y = tanh(sin(p) * cos(p)): backward recomputes sin(p) and cos(p) from the retained p.
    const PhysicalOutputs forward = Expression::outputs({{"y", (p.sin() * p.cos()).tanh()}}).physicalOutputs();
    const BackwardBuildResult backward = backwardForX(forward, {{"x", {rows, inner}}, {"w", {inner, columns}}});
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements) {
        const ExprOp op = requiredOp(forward, requirement);
        EXPECT_TRUE(isMatmulLike(op) || requirement.forward_node_index == forward.outputs.front().node_idx)
            << "Retained an internal " << opName(op) << " value.";
    }

    std::vector<float> x(rows * inner), w(inner * columns), dy(rows * columns);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = 0.1f * static_cast<float>(static_cast<int>(i % 11) - 5);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
    for (size_t i = 0; i < dy.size(); ++i)
        dy[i] = 0.25f * static_cast<float>(static_cast<int>(i % 5) - 2);
    Tensor xGpu = gpuTensor({rows, inner}, x, stream);
    Tensor wGpu = gpuTensor({inner, columns}, w, stream);
    Tensor dyGpu = gpuTensor({rows, columns}, dy, stream);

    std::vector<uint32_t> retained;
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements)
        retained.push_back(requirement.forward_node_index);
    StampedExecutionPlan forwardPlan =
        FusedEquation::compile(forward, 0).stampRetainingForwardValues(retained, {{"x", xGpu}, {"w", wGpu}}, stream);
    forwardPlan.run();

    std::unordered_map<std::string, Tensor> backwardInputs{{"x", xGpu}, {"w", wGpu}, {"dy", dyGpu}};
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements)
        backwardInputs.emplace(requirement.backward_input_name, forwardPlan.retainedForwardValue(requirement.forward_node_index));
    StampedExecutionPlan backwardPlan = FusedEquation::compile(backward.outputs, 0).stamp(backwardInputs, stream);
    backwardPlan.run();
    const std::vector<float> dx = hostValues(backwardPlan.output("x_grad"), stream);

    // Host reference in double.
    std::vector<double> dp(rows * columns);
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < columns; ++c) {
            double pv = 0.0;
            for (uint64_t k = 0; k < inner; ++k)
                pv += static_cast<double>(x[r * inner + k]) * w[k * columns + c];
            const double s = std::sin(pv), co = std::cos(pv);
            const double y = std::tanh(s * co);
            dp[r * columns + c] = dy[r * columns + c] * (1.0 - y * y) * (co * co - s * s);
        }
    }
    ASSERT_EQ(dx.size(), rows * inner);
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t k = 0; k < inner; ++k) {
            double expected = 0.0;
            for (uint64_t c = 0; c < columns; ++c)
                expected += dp[r * columns + c] * w[k * columns + c];
            EXPECT_NEAR(dx[r * inner + k], expected, 1e-4) << "row " << r << " col " << k;
        }
    }
}

TEST(ElementwiseRecomputeAutoDiff, AnInputThatBackwardLinksToByTensorIsRetainedNotRecomputed) {
    // A min / max backward reads the forward reduction's winners, found by the reduction's input tensor; LayerNorm,
    // RMSNorm and attention backward link their forward state the same way. So their elementwise inputs are retained.
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression doubled = x * Expression::constantScalar(2.0);
    const PhysicalOutputs forward = Expression::outputs({{"y", doubled.reduce_min({0}, {0})}}).physicalOutputs();

    const BackwardBuildResult backward = backwardForX(forward, {{"x", {2, 3}}});

    ASSERT_EQ(backward.forward_value_requirements.size(), 1u);
    EXPECT_EQ(requiredOp(forward, backward.forward_value_requirements.front()), ExprOp::MUL);
}

// Recompute only where it is free. dW2 = h^T dy reads h, GELU of a matmul, from memory: recomputing h there would be a
// stage of its own (read the matmul output, write h again), so backward reads h as the forward wrote it (it was the
// forward's own matmul operand). GELU's VJP still recomputes normcdf(p) inside its fused kernel.
TEST(ElementwiseRecomputeAutoDiff, AValueAMatmulReadsInBackwardIsRetained) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w1 = Expression::input("w1", DataType::FP32, DataType::FP32);
    const Expression w2 = Expression::input("w2", DataType::FP32, DataType::FP32);
    const Expression hidden = Expression::matmul(x, w1, false, false, DataType::FP32, DataType::FP32).gelu();
    const PhysicalOutputs forward =
        Expression::outputs({{"y", Expression::matmul(hidden, w2, false, false, DataType::FP32, DataType::FP32)}}).physicalOutputs();
    const uint32_t hiddenNode = secondMatmulLhs(forward);
    ASSERT_NE(hiddenNode, UINT32_MAX);

    // Without w2's gradient no stage reads h: it is not retained (GELU's VJP reads only the first matmul's output).
    const BackwardBuildResult dxOnly = backwardFor(forward, {"x"}, {{"x", {2, 3}}, {"w1", {3, 4}}, {"w2", {4, 5}}});
    for (const ForwardValueRequirement& requirement : dxOnly.forward_value_requirements)
        EXPECT_NE(requirement.forward_node_index, hiddenNode) << "h retained though no stage reads it.";

    const BackwardBuildResult withDw2 = backwardFor(forward, {"x", "w2"}, {{"x", {2, 3}}, {"w1", {3, 4}}, {"w2", {4, 5}}});
    bool retainsHidden = false;
    for (const ForwardValueRequirement& requirement : withDw2.forward_value_requirements) {
        const ExprOp op = requiredOp(forward, requirement);
        if (requirement.forward_node_index == hiddenNode)
            retainsHidden = true;
        else
            EXPECT_TRUE(isMatmulLike(op)) << "Retained an internal " << opName(op) << " value.";
    }
    EXPECT_TRUE(retainsHidden) << "dW2's matmul reads h: it should be the forward's tensor, not a recompute.";
}

TEST(ElementwiseRecomputeAutoDiff, ARetainedMatmulOperandGivesTheExactGradient) {
    if (!haveCudaDevice())
        GTEST_SKIP() << "CUDA device is required.";
    constexpr uint64_t rows = 4, inner = 8, hiddenWidth = 6, columns = 5;
    Stream stream(0);

    const Expression x_expr = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w1_expr = Expression::input("w1", DataType::FP32, DataType::FP32);
    const Expression w2_expr = Expression::input("w2", DataType::FP32, DataType::FP32);
    const Expression p = Expression::matmul(x_expr, w1_expr, false, false, DataType::FP32, DataType::FP32);
    const PhysicalOutputs forward =
        Expression::outputs({{"y", Expression::matmul(p.tanh(), w2_expr, false, false, DataType::FP32, DataType::FP32)}})
            .physicalOutputs();
    const BackwardBuildResult backward =
        backwardFor(forward, {"x", "w2"}, {{"x", {rows, inner}}, {"w1", {inner, hiddenWidth}}, {"w2", {hiddenWidth, columns}}});

    std::vector<float> x(rows * inner), w1(inner * hiddenWidth), w2(hiddenWidth * columns), dy(rows * columns);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = 0.1f * static_cast<float>(static_cast<int>(i % 11) - 5);
    for (size_t i = 0; i < w1.size(); ++i)
        w1[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
    for (size_t i = 0; i < w2.size(); ++i)
        w2[i] = 0.04f * static_cast<float>(static_cast<int>(i % 9) - 4);
    for (size_t i = 0; i < dy.size(); ++i)
        dy[i] = 0.25f * static_cast<float>(static_cast<int>(i % 5) - 2);
    Tensor xGpu = gpuTensor({rows, inner}, x, stream);
    Tensor w1Gpu = gpuTensor({inner, hiddenWidth}, w1, stream);
    Tensor w2Gpu = gpuTensor({hiddenWidth, columns}, w2, stream);
    Tensor dyGpu = gpuTensor({rows, columns}, dy, stream);

    std::vector<uint32_t> retained;
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements)
        retained.push_back(requirement.forward_node_index);
    StampedExecutionPlan forwardPlan = FusedEquation::compile(forward, 0).stampRetainingForwardValues(
        retained, {{"x", xGpu}, {"w1", w1Gpu}, {"w2", w2Gpu}}, stream);
    forwardPlan.run();

    std::unordered_map<std::string, Tensor> backwardInputs{{"x", xGpu}, {"w1", w1Gpu}, {"w2", w2Gpu}, {"dy", dyGpu}};
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements)
        backwardInputs.emplace(requirement.backward_input_name, forwardPlan.retainedForwardValue(requirement.forward_node_index));
    StampedExecutionPlan backwardPlan = FusedEquation::compile(backward.outputs, 0).stamp(backwardInputs, stream);
    backwardPlan.run();
    const std::vector<float> dw2 = hostValues(backwardPlan.output("w2_grad"), stream);

    // Host reference in double: dW2 = tanh(x w1)^T dy.
    std::vector<double> h(rows * hiddenWidth);
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t j = 0; j < hiddenWidth; ++j) {
            double pv = 0.0;
            for (uint64_t k = 0; k < inner; ++k)
                pv += static_cast<double>(x[r * inner + k]) * w1[k * hiddenWidth + j];
            h[r * hiddenWidth + j] = std::tanh(pv);
        }
    }
    ASSERT_EQ(dw2.size(), hiddenWidth * columns);
    for (uint64_t j = 0; j < hiddenWidth; ++j) {
        for (uint64_t c = 0; c < columns; ++c) {
            double expected = 0.0;
            for (uint64_t r = 0; r < rows; ++r)
                expected += h[r * hiddenWidth + j] * dy[r * columns + c];
            EXPECT_NEAR(dw2[j * columns + c], expected, 1e-4) << "row " << j << " col " << c;
        }
    }
}

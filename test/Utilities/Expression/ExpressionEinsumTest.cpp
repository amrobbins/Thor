// Expression::einsum (plans/Thor_Expression_Einsum_Staged_Design_2026-12-20.md): an EINSUM node runs as a stage of its
// own the einsum the Einsum layer runs, and its gradient is an EINSUM_BACKWARD stage per operand running the layer's
// backward. So the results are bitwise the layer's objects': Einsum::stamp's for the forward and
// StampedEinsumOperandBackward's (the layer's backward, without its batch axis) for each gradient, with operands as
// inputs or computed, in mixed dtypes (promoted, the stage converts), with an output dtype of its own, and around other
// expression work. Values are multiples of 1/8, so FP32 sums are exact.

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumBackwardPlanner.h"
#include "Utilities/TensorOperations/Einsum/EinsumOperandBackward.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

bool haveGpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

uint64_t elementCount(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t d : dims) count *= d;
    return count;
}

std::vector<float> randomValues(uint64_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> distribution(-8, 8);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(distribution(rng)) * 0.125f;
    return values;
}

Tensor gpuTensor(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    for (size_t i = 0; i < values.size(); ++i) {
        if (dtype == DataType::FP16) {
            cpu.getMemPtr<half>()[i] = __float2half_rn(values[i]);
        } else if (dtype == DataType::BF16) {
            cpu.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(values[i]);
        } else {
            cpu.getMemPtr<float>()[i] = values[i];
        }
    }
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

// The tensor's bytes, for a bitwise comparison.
std::vector<uint8_t> bytes(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    // Raw bytes: getMemPtr's element type must match the dtype, so read through void.
    const uint8_t* data = static_cast<const uint8_t*>(cpu.getMemPtr<void>());
    return std::vector<uint8_t>(data, data + cpu.getArraySizeInBytes());
}

std::vector<float> floats(const Tensor& gpu, Stream& stream) {
    Tensor cpu(cpuPlacement, gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<float> values(cpu.getTotalNumElements());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = cpu.getDataType() == DataType::FP16   ? __half2float(cpu.getMemPtr<half>()[i])
                    : cpu.getDataType() == DataType::BF16 ? __bfloat162float(cpu.getMemPtr<__nv_bfloat16>()[i])
                                                          : cpu.getMemPtr<float>()[i];
    }
    return values;
}

std::string operandName(size_t i) { return "x" + std::to_string(i); }

struct EinsumCase {
    std::string equation;
    std::vector<std::vector<uint64_t>> dims;
};

const std::vector<EinsumCase> kCases = {
    {"ij,jk->ik", {{33, 17}, {17, 29}}},            // GEMM
    {"bij,bjk->bik", {{3, 9, 7}, {3, 7, 5}}},       // batched GEMM
    {"ij,ij->ij", {{6, 11}, {6, 11}}},              // pair product
    {"ij,jk,kl->il", {{8, 6}, {6, 10}, {10, 4}}},   // contraction tree
    {"ii->i", {{9, 9}}},                             // diagonal
    {"ijk->kj", {{4, 5, 6}}},                        // permutation and sum
    {"ij,ij->", {{5, 7}, {5, 7}}},                   // scalar result
    {"qij,qjk->qik", {{1, 2, 3}, {2, 3, 2}}},       // singleton broadcast
};

// The forward and every operand's gradient through Expression::einsum, against the layer's objects: Einsum::stamp,
// and StampedEinsumOperandBackward per operand. computed: each operand reaches the einsum as x * 1 (a fused stage).
void expectEinsumMatchesTheLayersPlans(const EinsumCase& c, bool computed) {
    SCOPED_TRACE(c.equation + (computed ? " (computed operands)" : ""));
    Stream stream(0);
    std::mt19937 rng(11);
    std::vector<Tensor> operands;
    std::vector<Expression> operand_expressions;
    std::unordered_map<std::string, Tensor> inputs;
    std::vector<std::string> names;
    for (size_t i = 0; i < c.dims.size(); ++i) {
        operands.push_back(gpuTensor(DataType::FP32, c.dims[i], randomValues(elementCount(c.dims[i]), rng), stream));
        const Expression x = Expression::input(operandName(i), DataType::FP32, DataType::FP32);
        operand_expressions.push_back(computed ? x * Expression::constantScalar(1.0) : x);
        inputs.emplace(operandName(i), operands.back());
        names.push_back(operandName(i));
    }

    // The layer's forward.
    std::shared_ptr<StampedEinsum> reference = Einsum(c.equation).stamp(operands, stream);
    reference->run();
    const Tensor dy = gpuTensor(DataType::FP32,
                                reference->getOutputTensor().getDimensions(),
                                randomValues(reference->getOutputTensor().getTotalNumElements(), rng),
                                stream);

    FusedEquation forward =
        FusedEquation::compile(Expression::outputs({{"y", Expression::einsum(c.equation, operand_expressions)}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward(names, std::string("dy"));
    std::unordered_map<std::string, Tensor> pair_inputs = inputs;
    pair_inputs.emplace("dy", dy);
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair(pair_inputs, stream);
    forwardPlan.run();
    backwardPlan.run();

    const std::vector<std::string> kinds = forwardPlan.stageKindNames();
    EXPECT_EQ(std::count(kinds.begin(), kinds.end(), "Einsum"), 1);
    EXPECT_EQ(bytes(forwardPlan.output("y"), stream), bytes(reference->getOutputTensor(), stream)) << "forward";

    // The layer's backward, operand by operand.
    std::vector<std::vector<uint64_t>> dims;
    for (const Tensor& operand : operands) dims.push_back(operand.getDimensions());
    const EinsumLayerBackwardPlan plan = EinsumBackwardPlanner::parseAndPlan(c.equation, dims);
    const std::vector<std::string> backward_kinds = backwardPlan.stageKindNames();
    EXPECT_EQ(static_cast<size_t>(std::count(backward_kinds.begin(), backward_kinds.end(), "EinsumBackward")), operands.size());
    for (uint32_t i = 0; i < operands.size(); ++i) {
        SCOPED_TRACE("operand " + std::to_string(i));
        Tensor expected(gpuPlacement, operands[i].getDescriptor());
        StampedEinsumOperandBackward::stamp(plan, i, std::nullopt, dy, operands, expected, stream)->runOn(stream);
        EXPECT_EQ(bytes(backwardPlan.output(operandName(i) + "_grad"), stream), bytes(expected, stream));
    }
}

}  // namespace

TEST(ExpressionEinsum, ForwardAndGradientsAreTheLayersPlansOverInputs) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    for (const EinsumCase& c : kCases) {
        expectEinsumMatchesTheLayersPlans(c, false);
    }
}

TEST(ExpressionEinsum, ForwardAndGradientsAreTheLayersPlansOverComputedOperands) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    for (const EinsumCase& c : kCases) {
        expectEinsumMatchesTheLayersPlans(c, true);
    }
}

// The same operand passed twice: two gradient terms, summed.
TEST(ExpressionEinsum, AnOperandPassedTwiceGetsBothGradientTerms) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    std::mt19937 rng(5);
    const std::vector<float> x_values = randomValues(4 * 6, rng);
    const std::vector<float> dy_values = randomValues(4 * 4, rng);
    const Tensor x = gpuTensor(DataType::FP32, {4, 6}, x_values, stream);
    const Tensor dy = gpuTensor(DataType::FP32, {4, 4}, dy_values, stream);
    const Expression xe = Expression::input("x", DataType::FP32, DataType::FP32);
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", Expression::einsum("ik,jk->ij", {xe, xe})}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, std::string("dy"));
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
    forwardPlan.run();
    backwardPlan.run();
    // y = x x^T: dx = (dy + dy^T) x.
    const std::vector<float> dx = floats(backwardPlan.output("x_grad"), stream);
    for (uint64_t i = 0; i < 4; ++i) {
        for (uint64_t k = 0; k < 6; ++k) {
            float expected = 0.0f;
            for (uint64_t j = 0; j < 4; ++j) {
                expected += (dy_values[i * 4 + j] + dy_values[j * 4 + i]) * x_values[j * 6 + k];
            }
            EXPECT_EQ(dx[i * 6 + k], expected) << i << ", " << k;
        }
    }
}

// Expression work around the einsum: y = einsum(a, b) * 0.5 + c, the einsum its own stage between fused ones.
TEST(ExpressionEinsum, ExpressionWorkAroundTheEinsumRunsAroundItsStage) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    std::mt19937 rng(7);
    const Tensor a = gpuTensor(DataType::FP32, {12, 8}, randomValues(12 * 8, rng), stream);
    const Tensor b = gpuTensor(DataType::FP32, {8, 10}, randomValues(8 * 10, rng), stream);
    const std::vector<float> c_values = randomValues(12 * 10, rng);
    const Tensor c = gpuTensor(DataType::FP32, {12, 10}, c_values, stream);
    const Expression ae = Expression::input("a", DataType::FP32, DataType::FP32);
    const Expression be = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression ce = Expression::input("c", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(
        Expression::outputs({{"y", Expression::einsum("ik,kj->ij", {ae, be}) * Expression::constantScalar(0.5) + ce}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"a", a}, {"b", b}, {"c", c}}, stream);
    plan.run();

    std::shared_ptr<StampedEinsum> reference = Einsum("ik,kj->ij").stamp({a, b}, stream);
    reference->run();
    const std::vector<float> product = floats(reference->getOutputTensor(), stream);
    const std::vector<float> y = floats(plan.output("y"), stream);
    ASSERT_EQ(y.size(), product.size());
    for (size_t i = 0; i < y.size(); ++i) {
        EXPECT_EQ(y[i], product[i] * 0.5f + c_values[i]) << i;
    }
}

// Operands of different dtypes are promoted (FP16 and FP32: FP32), the stage converting the FP16 one; a result asked
// for in BF16 is the FP32 result converted.
TEST(ExpressionEinsum, MixedOperandDTypesArePromotedAndAnOutputDTypeConvertsTheResult) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    std::mt19937 rng(9);
    const std::vector<float> a_values = randomValues(16 * 12, rng);
    const std::vector<float> b_values = randomValues(12 * 20, rng);
    const Tensor a16 = gpuTensor(DataType::FP16, {16, 12}, a_values, stream);
    const Tensor a32 = gpuTensor(DataType::FP32, {16, 12}, a_values, stream);
    const Tensor b = gpuTensor(DataType::FP32, {12, 20}, b_values, stream);
    std::shared_ptr<StampedEinsum> reference = Einsum("ik,kj->ij").stamp({a32, b}, stream);
    reference->run();
    const std::vector<float> expected = floats(reference->getOutputTensor(), stream);

    const Expression ae = Expression::input("a", DataType::FP16, DataType::FP16);
    const Expression be = Expression::input("b", DataType::FP32, DataType::FP32);
    {
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", Expression::einsum("ik,kj->ij", {ae, be})}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"a", a16}, {"b", b}}, stream);
        plan.run();
        EXPECT_EQ(plan.output("y").getDataType(), DataType::FP32);
        EXPECT_EQ(floats(plan.output("y"), stream), expected);
    }
    {
        FusedEquation equation = FusedEquation::compile(
            Expression::outputs({{"y", Expression::einsum("ik,kj->ij", {ae, be}, std::nullopt, DataType::BF16)}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"a", a16}, {"b", b}}, stream);
        plan.run();
        EXPECT_EQ(plan.output("y").getDataType(), DataType::BF16);
        const std::vector<float> y = floats(plan.output("y"), stream);
        ASSERT_EQ(y.size(), expected.size());
        for (size_t i = 0; i < y.size(); ++i) {
            EXPECT_EQ(y[i], __bfloat162float(__float2bfloat16_rn(expected[i]))) << i;
        }
    }
}

// An ExpressionDefinition saves the einsum (its equation and operand list) and loads it to the same result; a loaded
// einsum whose equation does not fit its operand count is refused.
TEST(ExpressionEinsum, AnExpressionDefinitionSavesAndLoadsTheEinsum) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const Outputs outputs = Expression::outputs({{"y", Expression::einsum("bi,ij->bj", {x, w}) * Expression::constantScalar(2.0)}});
    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(outputs);
    const nlohmann::json saved = definition.architectureJson();
    const ExpressionDefinition loaded = ExpressionDefinition::deserialize(saved);

    Stream stream(0);
    std::mt19937 rng(13);
    const Tensor xt = gpuTensor(DataType::FP32, {3, 4}, randomValues(12, rng), stream);
    const Tensor wt = gpuTensor(DataType::FP32, {4, 2}, randomValues(8, rng), stream);
    StampedExecutionPlan original = FusedEquation::compile(outputs.physicalOutputs(), 0).stamp({{"x", xt}, {"w", wt}}, stream);
    StampedExecutionPlan restored = FusedEquation::compile(loaded.outputs, 0).stamp({{"x", xt}, {"w", wt}}, stream);
    original.run();
    restored.run();
    EXPECT_EQ(bytes(restored.output("y"), stream), bytes(original.output("y"), stream));

    nlohmann::json mismatched = saved;
    bool changed = false;
    for (nlohmann::json& node : mismatched.at("nodes")) {
        if (node.contains("einsum_equation") && node.at("einsum_equation") == "bi,ij->bj") {
            node["einsum_equation"] = "bi,ij,jk->bk";
            changed = true;
        }
    }
    ASSERT_TRUE(changed);
    EXPECT_THROW((void)ExpressionDefinition::fromGeneratedJson(mismatched), std::exception);
}

TEST(ExpressionEinsum, RefusesAMalformedEquationAnOperandCountMismatchAndANonFp32Compute) {
    const Expression a = Expression::input("a");
    const Expression b = Expression::input("b");
    EXPECT_THROW((void)Expression::einsum("ij,jk->ik", {a}), std::invalid_argument);
    EXPECT_THROW((void)Expression::einsum("ij,jk-", {a, b}), std::invalid_argument);
    EXPECT_THROW((void)Expression::einsum("ij,jk->ik", {}), std::invalid_argument);
    EXPECT_THROW((void)Expression::einsum("ij,jk->ik", {a, b}, DataType::TF32), std::invalid_argument);
    EXPECT_THROW((void)Expression::einsum("ij,jk->ik", {a, b}, std::nullopt, DataType::FP8_E4M3), std::invalid_argument);
}

TEST(ExpressionEinsum, AnFp8OperandIsRefusedWhenTheStageCompiles) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    const Tensor a(gpuPlacement, TensorDescriptor(DataType::FP8_E4M3, {4, 3}));
    const Tensor b(gpuPlacement, TensorDescriptor(DataType::FP32, {3, 5}));
    const Expression ae = Expression::input("a", DataType::FP8_E4M3, DataType::FP8_E4M3);
    const Expression be = Expression::input("b", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", Expression::einsum("ik,kj->ij", {ae, be})}}).physicalOutputs(), 0);
    try {
        (void)equation.stamp({{"a", a}, {"b", b}}, stream);
        FAIL() << "an FP8 einsum operand was accepted";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("Cast it first"), std::string::npos) << e.what();
    }
}

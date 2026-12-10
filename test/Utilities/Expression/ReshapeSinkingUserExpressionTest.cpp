// sinkReshapesInUserExpression (ReshapeSinking.h): the reshape sinking FullyConnected, Attention and RMSNorm compile
// through, applied to expressions a user wrote that Thor compiles itself (DynamicExpression::fromExpressionDefinition,
// a Python CustomLayer whose build() returns expressions). An expression with a matmul moves its reshapes below the
// pointwise ops after them, so `matmul(...).reshape(...) + residual` or an activation after the reshape comes back onto
// the matmul's output, where the GEMM can take it. One without a matmul, or a ragged one, is compiled as written.
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ReshapeSinking.h"
#include "test/Utilities/TensorOperations/Reduction/ReductionTestSupport.h"

#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionTestSupport;

namespace {

constexpr uint64_t kBatch = 2;
constexpr uint64_t kSequence = 3;
constexpr uint64_t kInputFeatures = 4;
constexpr uint64_t kOutputFeatures = 5;

const std::vector<uint64_t> kFoldDims = {kBatch * kSequence, kOutputFeatures};
const std::vector<uint64_t> kPublicDims = {kBatch, kSequence, kOutputFeatures};

Expression x() { return Expression::input("x"); }
Expression w() { return Expression::input("w"); }
Expression residual() { return Expression::input("residual"); }

// The projection on the fold, [B*S, O].
Expression folded() { return Expression::matmul(x(), w()); }

std::unordered_map<std::string, std::vector<uint64_t>> inputDims() {
    return {{"x", {kBatch * kSequence, kInputFeatures}}, {"w", {kInputFeatures, kOutputFeatures}}, {"residual", kPublicDims}};
}

PhysicalOutputs physical(const Expression& value) { return Expression::outputs({{"y", value}}).physicalOutputs(); }

}  // namespace

TEST(ReshapeSinkingUserExpression, AnAddAfterTheReshapeOfAMatmulReturnsToTheFold) {
    const Expression written = folded().reshape(kPublicDims) + residual();
    const Expression onFold = (folded() + residual().reshape(kFoldDims)).reshape(kPublicDims);

    EXPECT_EQ(canonicalize(sinkReshapesInUserExpression(physical(written), inputDims())), canonicalize(physical(onFold)));
}

// What a Python CustomLayer's activation= appends to the expression its build() returns.
TEST(ReshapeSinkingUserExpression, AnActivationAfterTheReshapeReturnsToTheFoldToo) {
    const Expression written = (folded().reshape(kPublicDims) + residual()).gelu();
    const Expression onFold = (folded() + residual().reshape(kFoldDims)).gelu().reshape(kPublicDims);

    EXPECT_EQ(canonicalize(sinkReshapesInUserExpression(physical(written), inputDims())), canonicalize(physical(onFold)));
}

TEST(ReshapeSinkingUserExpression, AnExpressionWithoutAMatmulIsCompiledAsWritten) {
    const PhysicalOutputs written = physical(x().reshape({kBatch, kSequence, kInputFeatures}) * 2.0f + Expression::input("z"));
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {
        {"x", {kBatch * kSequence, kInputFeatures}}, {"z", {kBatch, kSequence, kInputFeatures}}};

    // The general pass would move it; the user-expression one leaves it, as there is no GEMM to gain.
    EXPECT_NE(sinkReshapesBelowPointwiseOps(written, dims).expr.get(), written.expr.get());
    EXPECT_EQ(sinkReshapesInUserExpression(written, dims).expr.get(), written.expr.get());
}

TEST(ReshapeSinkingUserExpression, ARaggedExpressionIsCompiledAsWritten) {
    const Expression offsets = Expression::input("offsets", DataType::UINT32, DataType::UINT32);
    const Expression value =
        (folded().reshape(kPublicDims) + residual()).withRaggedRuntimeExtent(offsets, kBatch, kSequence, kOutputFeatures);
    const PhysicalOutputs written = physical(value);
    std::unordered_map<std::string, std::vector<uint64_t>> dims = inputDims();
    dims["offsets"] = {kBatch + 1};

    EXPECT_EQ(sinkReshapesInUserExpression(written, dims).expr.get(), written.expr.get());
}

// End to end: a definition-based DynamicExpression compiles the moved graph and computes the written expression's
// values, tanh((x @ w).reshape([B, S, O]) + residual).
TEST(ReshapeSinkingUserExpression, ADefinitionBasedExpressionCompilesTheMovedGraph) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::vector<float> x_values(kBatch * kSequence * kInputFeatures);
    std::vector<float> w_values(kInputFeatures * kOutputFeatures);
    std::vector<float> residual_values(kBatch * kSequence * kOutputFeatures);
    for (uint64_t n = 0; n < x_values.size(); ++n) x_values[n] = static_cast<float>(static_cast<int>(n % 7) - 3) * 0.25f;
    for (uint64_t n = 0; n < w_values.size(); ++n) w_values[n] = static_cast<float>(static_cast<int>(n % 5) - 2) * 0.125f;
    for (uint64_t n = 0; n < residual_values.size(); ++n) residual_values[n] = static_cast<float>(static_cast<int>(n % 3) - 1) * 0.5f;
    const DynamicExpression::TensorMap inputs = {
        {"x", makeGpuTensor(x_values, {kBatch * kSequence, kInputFeatures}, stream)},
        {"w", makeGpuTensor(w_values, {kInputFeatures, kOutputFeatures}, stream)},
        {"residual", makeGpuTensor(residual_values, kPublicDims, stream)},
    };

    const ExpressionDefinition definition =
        ExpressionDefinition::fromOutputs(Expression::outputs({{"y", (folded().reshape(kPublicDims) + residual()).tanh()}}));
    const DynamicExpression expression = DynamicExpression::fromExpressionDefinition(definition);
    const PreparedDynamicExpression prepared = expression.prepare(inputs, {}, stream);

    const PhysicalOutputs& compiled = prepared.equation().physicalOutputs();
    const ExprNode& output = compiled.expr->nodes.at(compiled.outputs.at(0).node_idx);
    ASSERT_EQ(output.op, ExprOp::RESHAPE);
    EXPECT_EQ(compiled.expr->nodes.at(output.lhs).op, ExprOp::TANH);
    // The definition kept for serialization is the one the user wrote.
    EXPECT_EQ(canonicalize(expression.getSerializedDefinition()->outputs), canonicalize(definition.outputs));

    StampedExecutionPlan plan = prepared.stamp();
    plan.run();
    stream.synchronize();
    const Tensor y = plan.output("y");
    ASSERT_EQ(y.getDimensions(), kPublicDims);
    const std::vector<float> got = copyGpuTensorAsFloat(y, stream);
    for (uint64_t row = 0; row < kBatch * kSequence; ++row) {
        for (uint64_t col = 0; col < kOutputFeatures; ++col) {
            float sum = 0.0f;
            for (uint64_t k = 0; k < kInputFeatures; ++k) sum += x_values[row * kInputFeatures + k] * w_values[k * kOutputFeatures + col];
            const float expected = std::tanh(sum + residual_values[row * kOutputFeatures + col]);
            EXPECT_NEAR(got[row * kOutputFeatures + col], expected, 1.0e-5f) << "row " << row << " col " << col;
        }
    }
}

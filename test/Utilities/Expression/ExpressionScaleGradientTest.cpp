// Expression::scaleGradient (ExprOp::SCALE_GRADIENT): the value itself in the forward, its gradient times a scalar scale
// in the backward. Every value and product here is exact in FP32, so the kernels are held to the host exactly.

#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/AutoDiff.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_bf16.h"
#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

bool haveGpu() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

Tensor gpuTensor(DataType dtype, const std::vector<float>& values, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(dtype, {values.size()}));
    for (uint64_t i = 0; i < values.size(); ++i) {
        if (dtype == DataType::BF16) {
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(values[i]);
        } else {
            host.getMemPtr<float>()[i] = values[i];
        }
    }
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<float> hostValues(const Tensor& device, Stream& stream) {
    Tensor host = device.clone(cpuPlacement);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    for (uint64_t i = 0; i < values.size(); ++i) {
        values[i] = host.getDataType() == DataType::BF16 ? __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i])
                                                         : host.getMemPtr<float>()[i];
    }
    return values;
}

// Multiples of 1/8 in [-4, 4): exact in BF16, and their products with each other and with the scales here are exact in
// FP32.
std::vector<float> gridValues(uint64_t count, uint32_t salt) {
    std::vector<float> values(count);
    uint32_t x = salt * 2654435761U + 12345U;
    for (uint64_t i = 0; i < count; ++i) {
        x = x * 1664525U + 1013904223U;
        values[i] = static_cast<float>(static_cast<int32_t>((x >> 8) % 64U) - 32) / 8.0f;
    }
    return values;
}

}  // namespace

TEST(ExpressionScaleGradient, BuilderMakesTheOpAndAScaleOfOneIsTheValueItself) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    EXPECT_TRUE(x.scaleGradient(1.0).isSameLogicalNode(x));
    EXPECT_THROW((void)x.scaleGradient(std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW((void)x.scaleGradient(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);

    const PhysicalOutputs outputs = Expression::outputs({{"y", x.scaleGradient(-1.0)}}).physicalOutputs();
    const ExprNode& node = outputs.expr->nodes.at(outputs.outputs.front().node_idx);
    EXPECT_EQ(node.op, ExprOp::SCALE_GRADIENT);
    EXPECT_EQ(outputs.expr->nodes.at(node.rhs).op, ExprOp::SCALAR_FP);
    // The scale is part of the expression's identity.
    const PhysicalOutputs other = Expression::outputs({{"y", x.scaleGradient(-2.0)}}).physicalOutputs();
    EXPECT_NE(canonicalize(outputs), canonicalize(other));
}

// The forward keeps the value's dtype (the FP32 scale takes no part in promotion), and the op fuses into its neighbours'
// stage.
TEST(ExpressionScaleGradient, KeepsTheValuesDTypeAndFusesWithItsNeighbours) {
    const Expression x = Expression::input("x", DataType::BF16, DataType::BF16);
    const Expression r = Expression::input("r", DataType::BF16, DataType::BF16);
    const Expression s = Expression::runtimeScalar("s", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", (x * x).scaleGradient(s) + r}}).physicalOutputs();
    std::vector<DataType> inputDTypes(forward.expr->inputs.size(), DataType::BF16);
    for (const NamedInput& input : forward.expr->inputs) {
        if (input.name == "s") inputDTypes.at(input.slot) = DataType::FP32;
    }
    resolveOutputsDTypesInPlace(forward, inputDTypes);
    for (const ExprNode& node : forward.expr->nodes) {
        if (node.op == ExprOp::SCALE_GRADIENT) {
            ASSERT_TRUE(node.output_dtype.has_value());
            EXPECT_EQ(node.output_dtype.value(), DataType::BF16);
        }
    }
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(forward);
    ASSERT_EQ(stages.size(), 1U);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);
}

TEST(ExpressionScaleGradient, ATensorScaleIsRefused) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    Stream stream(0);
    const Tensor xt = gpuTensor(DataType::FP32, gridValues(8, 1), stream);
    const Tensor wt = gpuTensor(DataType::FP32, gridValues(8, 2), stream);
    // The scale's dims are known at the stamp (or at the compile, whichever infers shapes first).
    auto compileAndStamp = [&]() {
        FusedEquation equation = FusedEquation::compile(Expression::outputs({{"y", x.scaleGradient(w)}}).physicalOutputs(), 0);
        (void)equation.stamp({{"x", xt}, {"w", wt}}, stream);
    };
    EXPECT_ANY_THROW(compileAndStamp());
}

// y = scaleGradient(x * x, s) + x: the forward is x * x + x, and dx = dy * (2x * s + 1). A constant scale (-0.5, and
// -1, the gradient reversal), a runtime scalar scale, and 0 (only the + x path's gradient is left).
TEST(ExpressionScaleGradient, ForwardIsTheValueAndTheGradientIsScaled) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    constexpr uint64_t count = 4099;
    const std::vector<float> xValues = gridValues(count, 3);
    const std::vector<float> dyValues = gridValues(count, 4);
    const Tensor x = gpuTensor(DataType::FP32, xValues, stream);
    const Tensor dy = gpuTensor(DataType::FP32, dyValues, stream);
    const Expression xe = Expression::input("x", DataType::FP32, DataType::FP32);

    struct Case {
        std::string name;
        Expression scale;
        float value;
        std::unordered_map<std::string, float> scalars;
    };
    const std::vector<Case> cases = {
        {"constant -0.5", Expression(-0.5), -0.5f, {}},
        {"constant -1", Expression(-1.0), -1.0f, {}},
        {"constant 0", Expression(0.0), 0.0f, {}},
        {"runtime scalar 0.25", Expression::runtimeScalar("s", DataType::FP32, DataType::FP32), 0.25f, {{"s", 0.25f}}},
        {"runtime scalar -3", Expression::runtimeScalar("s", DataType::FP32, DataType::FP32), -3.0f, {{"s", -3.0f}}},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        FusedEquation forward =
            FusedEquation::compile(Expression::outputs({{"y", (xe * xe).scaleGradient(c.scale) + xe}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"x"}, std::string("dy"));
        auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
        forwardPlan.run(c.scalars);
        backwardPlan.run(c.scalars);
        const std::vector<float> y = hostValues(forwardPlan.output("y"), stream);
        const std::vector<float> dx = hostValues(backwardPlan.output("x_grad"), stream);
        ASSERT_EQ(dx.size(), count);
        for (uint64_t i = 0; i < count; ++i) {
            ASSERT_EQ(y[i], xValues[i] * xValues[i] + xValues[i]) << "y at " << i;
            ASSERT_EQ(dx[i], dyValues[i] * (2.0f * xValues[i] * c.value + 1.0f)) << "dx at " << i;
        }
    }
}

// In BF16: the forward is the stored value exactly, and the gradient of a bare scaleGradient is dy * s rounded once.
TEST(ExpressionScaleGradient, Bf16ForwardIsExactAndTheGradientIsTheScaledIncomingGradient) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    constexpr uint64_t count = 1031;
    const std::vector<float> xValues = gridValues(count, 5);
    const std::vector<float> dyValues = gridValues(count, 6);
    const Tensor x = gpuTensor(DataType::BF16, xValues, stream);
    const Tensor dy = gpuTensor(DataType::BF16, dyValues, stream);
    const Expression xe = Expression::input("x", DataType::BF16, DataType::BF16);
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", xe.scaleGradient(-0.5)}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, std::string("dy"));
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream);
    forwardPlan.run();
    backwardPlan.run();
    const std::vector<float> y = hostValues(forwardPlan.output("y"), stream);
    const std::vector<float> dx = hostValues(backwardPlan.output("x_grad"), stream);
    ASSERT_EQ(dx.size(), count);
    for (uint64_t i = 0; i < count; ++i) {
        ASSERT_EQ(y[i], xValues[i]) << "y at " << i;
        ASSERT_EQ(dx[i], dyValues[i] * -0.5f) << "dx at " << i;
    }
}

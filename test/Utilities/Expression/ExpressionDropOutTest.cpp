// Expression::dropout (ExprOp::DROPOUT): Thor's one dropout mask (DropOutMask.h), fused into ordinary pointwise stages.
// The kernels are held to the host reference bit for bit: every product here is either exact or a single FP32 multiply,
// which the host computes the same way.

#include "Utilities/Expression/DropOutMask.h"
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/DropOutPostOp.h"
#include "Utilities/Expression/AutoDiff.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_runtime.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

constexpr int64_t kSeed = 0x1234'5678'9ABC'DEF0LL;
constexpr int64_t kFirstSequence = 41;

bool haveGpu() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

float storedAs(DataType dtype, float x) {
    switch (dtype) {
        case DataType::BF16:
            return __bfloat162float(__float2bfloat16_rn(x));
        case DataType::FP16:
            return __half2float(__float2half_rn(x));
        default:
            return x;
    }
}

Tensor gpuTensor(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(dtype, dims));
    EXPECT_EQ(host.getTotalNumElements(), values.size());
    for (uint64_t i = 0; i < values.size(); ++i) {
        switch (dtype) {
            case DataType::BF16:
                host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(values[i]);
                break;
            case DataType::FP16:
                host.getMemPtr<half>()[i] = __float2half_rn(values[i]);
                break;
            default:
                host.getMemPtr<float>()[i] = values[i];
                break;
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
        switch (host.getDataType()) {
            case DataType::BF16:
                values[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
                break;
            case DataType::FP16:
                values[i] = __half2float(host.getMemPtr<half>()[i]);
                break;
            default:
                values[i] = host.getMemPtr<float>()[i];
                break;
        }
    }
    return values;
}

// Values exact in every dtype used: multiples of 1/16 in [-8, 8).
std::vector<float> gridValues(uint64_t count, uint32_t salt) {
    std::vector<float> values(count);
    uint32_t x = salt * 2654435761U + 12345U;
    for (uint64_t i = 0; i < count; ++i) {
        x = x * 1664525U + 1013904223U;
        values[i] = static_cast<float>(static_cast<int32_t>((x >> 8) % 256U) - 128) / 16.0f;
    }
    return values;
}

float hostDropOut(float x, uint64_t index, int64_t sequence, float probability) {
    return dropOutKeeps(index, static_cast<uint64_t>(kSeed), static_cast<uint64_t>(sequence), probability)
               ? x * dropOutKeptScale(probability)
               : 0.0f;
}

struct DropOutScalars {
    DropOutRuntimeState state{kSeed, kFirstSequence, "ExpressionDropOutTest"};
    std::unordered_map<std::string, TensorScalarBinding> bindings() {
        return {{"seed", state.seedBinding(gpuPlacement)}, {"sequence", state.sequenceBinding(gpuPlacement)}};
    }
};

Expression seedScalar() { return Expression::tensorRuntimeScalar("seed", DataType::INT64, DataType::INT64); }
Expression sequenceScalar() { return Expression::tensorRuntimeScalar("sequence", DataType::INT64, DataType::INT64); }

}  // namespace

// The host Philox is Philox4x32-10: Random123's known-answer vectors (counter = group, sequence; key = seed).
TEST(ExpressionDropOut, HostPhiloxMatchesRandom123KnownAnswers) {
    const DropOutPhiloxWords zeros = dropOutPhilox(0, 0, 0);
    EXPECT_EQ(zeros.x, 0x6627e8d5U);
    EXPECT_EQ(zeros.y, 0xe169c58dU);
    EXPECT_EQ(zeros.z, 0xbc57ac4cU);
    EXPECT_EQ(zeros.w, 0x9b00dbd8U);
    const DropOutPhiloxWords ones = dropOutPhilox(~0ULL, ~0ULL, ~0ULL);
    EXPECT_EQ(ones.x, 0x408f276dU);
    EXPECT_EQ(ones.y, 0x41c83b0eU);
    EXPECT_EQ(ones.z, 0xa20bc7c6U);
    EXPECT_EQ(ones.w, 0x6d5451fdU);
    const DropOutPhiloxWords pi = dropOutPhilox(0x85a308d3243f6a88ULL, 0x299f31d0a4093822ULL, 0x0370734413198a2eULL);
    EXPECT_EQ(pi.x, 0xd16cfe09U);
    EXPECT_EQ(pi.y, 0x94fdccebU);
    EXPECT_EQ(pi.z, 0x5001e420U);
    EXPECT_EQ(pi.w, 0x24126ea1U);
}

TEST(ExpressionDropOut, BuilderValidatesTheProbabilityAndZeroIsTheValueItself) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    EXPECT_THROW((void)x.dropout(seedScalar(), sequenceScalar(), -0.1), std::invalid_argument);
    EXPECT_THROW((void)x.dropout(seedScalar(), sequenceScalar(), 1.5), std::invalid_argument);
    EXPECT_TRUE(x.dropout(seedScalar(), sequenceScalar(), 0.0).isSameLogicalNode(x));

    const PhysicalOutputs outputs = Expression::outputs({{"y", x.dropout(seedScalar(), sequenceScalar(), 0.25)}}).physicalOutputs();
    const ExprNode& node = outputs.expr->nodes.at(outputs.outputs.front().node_idx);
    EXPECT_EQ(node.op, ExprOp::DROPOUT);
    EXPECT_DOUBLE_EQ(node.scalar_fp, 0.25);
    // The probability is part of the expression's identity.
    const PhysicalOutputs other = Expression::outputs({{"y", x.dropout(seedScalar(), sequenceScalar(), 0.5)}}).physicalOutputs();
    EXPECT_NE(canonicalize(outputs), canonicalize(other));
}

// Dropout, its producers and its consumers are one fused stage, and its gradient is the same op on the upstream
// gradient.
TEST(ExpressionDropOut, FusesWithItsNeighboursAndItsGradientIsTheSameMask) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression b = Expression::input("b", DataType::FP32, DataType::FP32);
    const Expression r = Expression::input("r", DataType::FP32, DataType::FP32);
    const Expression y = (x * Expression(2.0) + b).dropout(seedScalar(), sequenceScalar(), 0.5) + r;

    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    std::vector<DataType> inputDTypes(forward.expr->inputs.size(), DataType::FP32);
    for (const NamedInput& input : forward.expr->inputs) {
        if (input.kind == NamedInput::Kind::TensorRuntimeScalar) inputDTypes.at(input.slot) = DataType::INT64;
    }
    resolveOutputsDTypesInPlace(forward, inputDTypes);
    const std::vector<PhysicalExecutionStage> stages = planStagesForTest(forward);
    ASSERT_EQ(stages.size(), 1U);
    EXPECT_EQ(stages[0].kind, PhysicalExecutionStage::Kind::FusedKernel);

    const std::unordered_map<std::string, std::vector<uint64_t>> forwardInputDims = {{"x", {4, 6}}, {"b", {6}}, {"r", {4, 6}}};
    const PhysicalOutputs backward =
        buildSelfContainedBackwardOutputs(Expression::outputs({{"y", y}}).physicalOutputs(), {"x"}, std::nullopt, forwardInputDims);
    uint32_t dropouts = 0;
    for (const ExprNode& node : backward.expr->nodes) {
        if (node.op == ExprOp::DROPOUT) {
            ++dropouts;
            EXPECT_DOUBLE_EQ(node.scalar_fp, 0.5);
            EXPECT_EQ(backward.expr->nodes.at(node.rhs).op, ExprOp::TENSOR_RUNTIME_SCALAR);
            EXPECT_EQ(backward.expr->nodes.at(node.aux).op, ExprOp::TENSOR_RUNTIME_SCALAR);
        }
    }
    EXPECT_EQ(dropouts, 1U);
}

// The fused kernel equals the host mask bit for bit, in each storage dtype, for a count that is not a multiple of any
// packet width, over two forwards (two sequences).
TEST(ExpressionDropOut, KernelMatchesTheHostMaskBitForBit) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    constexpr uint64_t count = 4099;
    constexpr float probability = 0.3f;
    const std::vector<float> values = gridValues(count, 7);

    for (DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        DropOutScalars scalars;
        const Tensor x = gpuTensor(dtype, {count}, values, stream);
        const Expression input = Expression::input("x", dtype, dtype);
        FusedEquation equation = FusedEquation::compile(
            Expression::outputs({{"y", input.dropout(seedScalar(), sequenceScalar(), probability)}}).physicalOutputs(), 0);
        StampedExecutionPlan plan = equation.stamp({{"x", x}}, stream, scalars.bindings());

        uint64_t kept = 0;
        for (int64_t sequence : {kFirstSequence, kFirstSequence + 1}) {
            scalars.state.uploadForForward(stream);
            plan.run();
            const std::vector<float> actual = hostValues(plan.output("y"), stream);
            ASSERT_EQ(actual.size(), count);
            uint64_t mismatches = 0;
            for (uint64_t i = 0; i < count; ++i) {
                const float expected = storedAs(dtype, hostDropOut(values[i], i, sequence, probability));
                kept += dropOutKeeps(i, static_cast<uint64_t>(kSeed), static_cast<uint64_t>(sequence), probability) ? 1U : 0U;
                if (actual[i] != expected && ++mismatches <= 5) {
                    ADD_FAILURE() << "sequence " << sequence << " element " << i << ": kernel " << actual[i] << ", host " << expected;
                }
            }
            EXPECT_EQ(mismatches, 0U) << "sequence " << sequence;
        }
        // About 70% kept.
        EXPECT_GT(kept, 2U * count * 6U / 10U);
        EXPECT_LT(kept, 2U * count * 8U / 10U);
    }
}

// Fused with an affine producer and a residual consumer (p = 0.5: the scale 2 keeps every product exact), and in a
// broadcast stage.
TEST(ExpressionDropOut, FusedAffineAndResidualMatchTheHost) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    constexpr uint64_t rows = 37;
    constexpr uint64_t cols = 24;
    constexpr float probability = 0.5f;
    const std::vector<float> xValues = gridValues(rows * cols, 1);
    const std::vector<float> rValues = gridValues(rows * cols, 2);
    const std::vector<float> bValues = gridValues(cols, 3);

    DropOutScalars scalars;
    const Tensor x = gpuTensor(DataType::FP32, {rows, cols}, xValues, stream);
    const Tensor r = gpuTensor(DataType::FP32, {rows, cols}, rValues, stream);
    const Tensor b = gpuTensor(DataType::FP32, {cols}, bValues, stream);
    const Expression xe = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression re = Expression::input("r", DataType::FP32, DataType::FP32);
    const Expression be = Expression::input("b", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(
        Expression::outputs({{"y", (xe * Expression(2.0) + be).dropout(seedScalar(), sequenceScalar(), probability) + re}})
            .physicalOutputs(),
        0);
    StampedExecutionPlan plan = equation.stamp({{"x", x}, {"r", r}, {"b", b}}, stream, scalars.bindings());
    scalars.state.uploadForForward(stream);
    plan.run();

    const std::vector<float> actual = hostValues(plan.output("y"), stream);
    ASSERT_EQ(actual.size(), rows * cols);
    for (uint64_t i = 0; i < rows * cols; ++i) {
        const float affine = xValues[i] * 2.0f + bValues[i % cols];
        ASSERT_EQ(actual[i], hostDropOut(affine, i, kFirstSequence, probability) + rValues[i]) << "element " << i;
    }
}

// A dropout of a value smaller than its stage's output masks by its own index: every row of b + x drops the same
// columns of b.
TEST(ExpressionDropOut, BroadcastOperandIsMaskedByItsOwnIndex) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    constexpr uint64_t rows = 9;
    constexpr uint64_t cols = 40;
    constexpr float probability = 0.5f;
    const std::vector<float> xValues = gridValues(rows * cols, 4);
    const std::vector<float> bValues = gridValues(cols, 5);

    DropOutScalars scalars;
    const Tensor x = gpuTensor(DataType::FP32, {rows, cols}, xValues, stream);
    const Tensor b = gpuTensor(DataType::FP32, {cols}, bValues, stream);
    const Expression xe = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression be = Expression::input("b", DataType::FP32, DataType::FP32);
    FusedEquation equation = FusedEquation::compile(
        Expression::outputs({{"y", be.dropout(seedScalar(), sequenceScalar(), probability) + xe}}).physicalOutputs(), 0);
    StampedExecutionPlan plan = equation.stamp({{"x", x}, {"b", b}}, stream, scalars.bindings());
    scalars.state.uploadForForward(stream);
    plan.run();

    const std::vector<float> actual = hostValues(plan.output("y"), stream);
    ASSERT_EQ(actual.size(), rows * cols);
    for (uint64_t i = 0; i < rows * cols; ++i) {
        const uint64_t column = i % cols;
        ASSERT_EQ(actual[i], hostDropOut(bValues[column], column, kFirstSequence, probability) + xValues[i]) << "element " << i;
    }
}

// Backward regenerates the forward's mask: d/dx of dropout(x * x) is 2x times the upstream gradient, dropped and scaled
// where the forward was.
TEST(ExpressionDropOut, BackwardRegeneratesTheForwardMask) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    Stream stream(0);
    constexpr uint64_t count = 1031;
    constexpr float probability = 0.5f;
    const std::vector<float> xValues = gridValues(count, 8);
    const std::vector<float> dyValues = gridValues(count, 9);

    DropOutScalars scalars;
    const Tensor x = gpuTensor(DataType::FP32, {count}, xValues, stream);
    const Tensor dy = gpuTensor(DataType::FP32, {count}, dyValues, stream);
    const Expression xe = Expression::input("x", DataType::FP32, DataType::FP32);
    FusedEquation forward = FusedEquation::compile(
        Expression::outputs({{"y", (xe * xe).dropout(seedScalar(), sequenceScalar(), probability)}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, std::string("dy"));
    auto [forwardPlan, backwardPlan] = backward.stampForwardBackwardPair({{"x", x}, {"dy", dy}}, stream, scalars.bindings());
    scalars.state.uploadForForward(stream);
    forwardPlan.run();
    backwardPlan.run();

    const std::vector<float> y = hostValues(forwardPlan.output("y"), stream);
    const std::vector<float> dx = hostValues(backwardPlan.output("x_grad"), stream);
    ASSERT_EQ(dx.size(), count);
    uint64_t dropped = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const bool keeps = dropOutKeeps(i, static_cast<uint64_t>(kSeed), static_cast<uint64_t>(kFirstSequence), probability);
        dropped += keeps ? 0U : 1U;
        ASSERT_EQ(y[i], keeps ? xValues[i] * xValues[i] * 2.0f : 0.0f) << "y at " << i;
        ASSERT_EQ(dx[i], keeps ? dyValues[i] * 2.0f * 2.0f * xValues[i] : 0.0f) << "dx at " << i;
    }
    EXPECT_GT(dropped, count / 4U);
    EXPECT_LT(dropped, count * 3U / 4U);
}

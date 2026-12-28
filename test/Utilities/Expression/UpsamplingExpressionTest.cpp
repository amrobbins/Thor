// UPSAMPLE and UPSAMPLE_BACKWARD (Expression::upsample, Expression::upsampleTo): the ops' dims, dtypes and JSON form, how
// they plan, the lowering of one that only repeats its input to a broadcast (GeneralFormLowering.h), and both forms
// running forward and backward against the definition. The kernels alone are
// test/Utilities/TensorOperations/DeepLearning/UpsamplingKernelsTest.cpp.
#include "test/Utilities/Expression/PlanningTestSupport.h"
#include "test/Utilities/TensorOperations/DeepLearning/UpsamplingReference.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/GeneralFormLowering.h"
#include "Utilities/Expression/UpsamplingStage.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;
using namespace UpsamplingReference;

namespace {

using Kind = PhysicalExecutionStage::Kind;
using Dims = std::vector<uint64_t>;
using DimsByName = std::unordered_map<std::string, Dims>;

bool hasCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

Tensor toGpu(DataType dtype, const Dims& dims, const std::vector<float>& values, Stream& stream) {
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

// Eighths in [-1, 1]: exact in every dtype the tests use, and so are their sums.
std::vector<float> randomValues(size_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-8, 8);
    std::vector<float> values(count);
    for (float& value : values) value = static_cast<float>(dist(rng)) / 8.0F;
    return values;
}

uint64_t countOf(const Dims& dims) {
    uint64_t count = 1;
    for (const uint64_t d : dims) count *= d;
    return count;
}

// An upsampling: its input's dims [N, spatial..., C] and a factor or a size an axis. `repeats`: it only repeats its
// input, so it is a broadcast forward and a sum backward.
struct Up {
    std::string name;
    Dims input, scale, size;
    UpsamplingKind kind;
    bool align;
    bool repeats;

    [[nodiscard]] Expression of(const Expression& x) const {
        return scale.empty() ? x.upsampleTo(size, kind, align) : x.upsample(scale, kind, align);
    }
    [[nodiscard]] Dims outputDims() const {
        Dims out = input;
        for (size_t a = 0; a + 2 < input.size(); ++a)
            out[a + 1] = scale.empty() ? size[a] : input[a + 1] * scale[a];
        return out;
    }
    [[nodiscard]] UpsamplingShape shape() const {
        UpsamplingShape s;
        s.kind = kind;
        s.align_corners = align;
        s.batch = input.front();
        s.channels = input.back();
        s.rank = static_cast<uint32_t>(input.size() - 2);
        for (uint32_t a = 0; a < s.rank; ++a) {
            s.input[a] = input[a + 1];
            s.output[a] = outputDims()[a + 1];
        }
        return s;
    }
};

const std::vector<Up>& upsamplings() {
    constexpr UpsamplingKind N = UpsamplingKind::Nearest, L = UpsamplingKind::Linear;
    static const std::vector<Up> all = {
        {"nearest 2x", {2, 5, 7, 16}, {2, 2}, {}, N, false, true},
        {"nearest 1x3", {2, 5, 7, 16}, {1, 3}, {}, N, false, true},
        {"nearest 4x, 5 channels", {3, 4, 3, 5}, {4, 4}, {}, N, false, true},
        {"nearest to a size of whole factors", {2, 4, 6, 8}, {}, {8, 18}, N, false, true},
        {"nearest 2x, rank 1", {2, 19, 16}, {2}, {}, N, false, true},
        {"nearest 2x, rank 3", {2, 3, 4, 5, 8}, {2, 2, 2}, {}, N, false, true},
        {"nearest 1x2x2, rank 3", {2, 3, 4, 5, 8}, {1, 2, 2}, {}, N, false, true},
        {"nearest 1x (a copy)", {2, 5, 7, 16}, {1, 1}, {}, N, false, false},
        {"nearest 13x13 to 25x25", {2, 13, 13, 16}, {}, {25, 25}, N, false, false},
        {"nearest down and up", {2, 9, 4, 8}, {}, {5, 7}, N, false, false},
        {"linear 2x", {2, 5, 7, 16}, {2, 2}, {}, L, false, false},
        {"linear 2x, corners aligned", {2, 5, 7, 16}, {2, 2}, {}, L, true, false},
        {"linear 13x9 to 25x20, 5 channels", {2, 13, 9, 5}, {}, {25, 20}, L, false, false},
        {"linear 1x (a copy)", {2, 5, 7, 16}, {1, 1}, {}, L, false, false},
        {"linear 3x, rank 1", {2, 11, 8}, {3}, {}, L, false, false},
        {"linear 2x, rank 3", {2, 3, 4, 5, 8}, {2, 2, 2}, {}, L, false, false},
        {"linear to a size, corners aligned, rank 3", {2, 3, 4, 5, 8}, {}, {5, 4, 9}, L, true, false},
    };
    return all;
}

const Expression xInput(DataType dtype = DataType::FP32) { return Expression::input("x", dtype, dtype); }
PhysicalOutputs outputsOf(const Expression& y) { return Expression::outputs({{"y", y}}).physicalOutputs(); }

// The outputs as a compile that knows the inputs' dims plans them: each upsampling that repeats is lowered.
PhysicalOutputs loweredOutputs(const Expression& y, const DimsByName& input_dims) {
    PhysicalOutputs outputs = outputsOf(y);
    (void)lowerToGeneralFormsForTest(outputs, input_dims);
    return outputs;
}
std::vector<Kind> plannedKinds(const PhysicalOutputs& outputs) {
    std::vector<Kind> kinds;
    for (const PhysicalExecutionStage& stage : planStagesForTest(outputs)) kinds.push_back(stage.kind);
    return kinds;
}
bool hasOp(const PhysicalOutputs& outputs, ExprOp op) {
    return std::any_of(outputs.expr->nodes.begin(), outputs.expr->nodes.end(), [&](const ExprNode& node) { return node.op == op; });
}

// Exactly for a repeat and its sum; within the float arithmetic's error on the values summed, and the type's rounding,
// for a linear one.
void expectMatches(const std::vector<float>& got,
                   const std::vector<double>& want,
                   const std::vector<double>& sizes,
                   DataType dtype,
                   bool linear,
                   const std::string& what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    const double rounding = dtype == DataType::FP32 ? 0.0 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0;
    uint64_t failures = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double tolerance = linear ? rounding * std::fabs(want[i]) + 2.0e-6 * (sizes[i] + 1.0e-3) : 0.0;
        if (!(std::fabs(got[i] - want[i]) <= tolerance)) {
            if (failures++ < 4) ADD_FAILURE() << what << " at " << i << ": " << got[i] << " for " << want[i];
        }
    }
    EXPECT_EQ(failures, 0U) << what;
}

// The plan's one stage reads the one tensor and writes the other. A network fuses by this: a stage that does not say keeps
// its neighbours apart.
void expectSaysWhatItReads(const StampedExecutionPlan& plan, const Tensor& read, const Tensor& written) {
    using Access = StampedExecutionPlan::StageAccess;
    EXPECT_EQ(plan.stageReads(0, read), Access::Yes);
    EXPECT_EQ(plan.stageReads(0, written), Access::No);
    EXPECT_EQ(plan.stageWrites(0, written), Access::Yes);
    EXPECT_EQ(plan.stageWrites(0, read), Access::No);
}

}  // namespace

TEST(UpsamplingExpression, HasTheDimsOfItsFactorsOrItsSize) {
    for (const Up& up : upsamplings()) {
        SCOPED_TRACE(up.name);
        EXPECT_EQ(inferOutputDims(outputsOf(up.of(xInput())), {{"x", up.input}}).at(0), up.outputDims());
    }
    const auto dimsOf = [](const Expression& y, const Dims& input) { return inferOutputDims(outputsOf(y), {{"x", input}}).at(0); };
    // The batch and the channels are the input's, and the op needs neither to be known when it is written.
    EXPECT_EQ(dimsOf(xInput().upsample({2, 2}), {16, 32, 32, 640}), (Dims{16, 64, 64, 640}));
    EXPECT_EQ(dimsOf(xInput().upsample({2, 2}), {3, 8, 9, 1}), (Dims{3, 16, 18, 1}));
    // An input of another rank than the factors', and an output size past 64 bits.
    EXPECT_THROW((void)dimsOf(xInput().upsample({2, 2}), {4, 8, 8}), std::runtime_error);
    EXPECT_THROW((void)dimsOf(xInput().upsampleTo({9}), {4, 8, 8, 8}), std::runtime_error);
    EXPECT_THROW((void)dimsOf(xInput().upsample({std::numeric_limits<uint64_t>::max()}), {4, 8, 8}), std::runtime_error);
}

TEST(UpsamplingExpression, RefusesWhatIsNotWellFormed) {
    const Expression x = xInput();
    EXPECT_THROW((void)x.upsample({}), std::invalid_argument);
    EXPECT_THROW((void)x.upsampleTo({}), std::invalid_argument);
    EXPECT_THROW((void)x.upsample({2, 2, 2, 2}), std::invalid_argument);
    EXPECT_THROW((void)x.upsample({2, 0}), std::invalid_argument);
    EXPECT_THROW((void)x.upsampleTo({0, 8}), std::invalid_argument);
    // Corners are a linear upsampling's to align.
    EXPECT_THROW((void)x.upsample({2, 2}, UpsamplingKind::Nearest, true), std::invalid_argument);
    EXPECT_NO_THROW((void)x.upsample({2, 2}, UpsamplingKind::Linear, true));
}

TEST(UpsamplingExpression, RoundTripsThroughJsonAndItsGeometryIsPartOfItsCanonicalForm) {
    const Expression x = xInput();
    for (const Up& up : upsamplings()) {
        SCOPED_TRACE(up.name);
        const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"y", up.of(x)}}));
        const ExpressionDefinition loaded = ExpressionDefinition::deserialize(definition.architectureJson());
        EXPECT_EQ(loaded.architectureJson(), definition.architectureJson());
        EXPECT_EQ(canonicalize(loaded.outputs), canonicalize(definition.outputs));
    }
    const auto canonical = [](const Expression& y) { return canonicalize(outputsOf(y)); };
    const Expression y = x.upsample({2, 3}, UpsamplingKind::Linear);
    EXPECT_EQ(canonical(x.upsample({2, 3}, UpsamplingKind::Linear)), canonical(y));
    EXPECT_NE(canonical(x.upsample({2, 3})), canonical(y));
    EXPECT_NE(canonical(x.upsample({3, 2}, UpsamplingKind::Linear)), canonical(y));
    EXPECT_NE(canonical(x.upsample({2, 3}, UpsamplingKind::Linear, true)), canonical(y));
    EXPECT_NE(canonical(x.upsampleTo({2, 3}, UpsamplingKind::Linear)), canonical(y));
}

TEST(UpsamplingExpression, OneThatRepeatsItsInputIsPlannedAsABroadcastAndTheOthersAsTheirOwnStage) {
    EXPECT_TRUE(isExpressionCompilerStageBoundaryOp(ExprOp::UPSAMPLE));
    EXPECT_TRUE(isExpressionCompilerStageBoundaryOp(ExprOp::UPSAMPLE_BACKWARD));
    for (const Up& up : upsamplings()) {
        SCOPED_TRACE(up.name);
        const PhysicalOutputs lowered = loweredOutputs(up.of(xInput()), {{"x", up.input}});
        EXPECT_EQ(hasOp(lowered, ExprOp::UPSAMPLE), !up.repeats);
        EXPECT_EQ(hasOp(lowered, ExprOp::BROADCAST_TO), up.repeats);
        EXPECT_EQ(inferOutputDims(lowered, {{"x", up.input}}).at(0), up.outputDims());
        EXPECT_EQ(plannedKinds(lowered), std::vector<Kind>{up.repeats ? Kind::FusedKernel : Kind::Upsampling});

        // The gradient takes the same way: a sum on the reducer, or the op's own.
        const BackwardBuildResult backward =
            buildBackwardOutputsWithForwardValueRequirements(outputsOf(up.of(xInput())), {"x"}, std::string("dy"), DimsByName{{"x", up.input}});
        EXPECT_TRUE(backward.forward_value_requirements.empty());
        EXPECT_EQ(hasOp(backward.outputs, ExprOp::UPSAMPLE_BACKWARD), !up.repeats);
        EXPECT_EQ(hasOp(backward.outputs, ExprOp::REDUCE_SUM), up.repeats);
        EXPECT_EQ(inferOutputDims(backward.outputs, {{"x", up.input}, {"dy", up.outputDims()}}).at(0), up.input);
        EXPECT_EQ(plannedKinds(backward.outputs), std::vector<Kind>{up.repeats ? Kind::Reduction : Kind::Upsampling});
    }
}

TEST(UpsamplingExpression, ARepeatFusesWithWhatMakesItsInputAndWhatReadsIt) {
    const Expression x = xInput(), lateral = Expression::input("lateral", DataType::FP32, DataType::FP32);
    const DimsByName dims = {{"x", {2, 4, 5, 8}}, {"lateral", {2, 8, 10, 8}}};
    // A feature pyramid's top-down step.
    EXPECT_EQ(plannedKinds(loweredOutputs(x.upsample({2, 2}) + lateral, dims)), std::vector<Kind>{Kind::FusedKernel});
    EXPECT_EQ(plannedKinds(loweredOutputs((x * Expression(2.0)).upsample({2, 2}) + Expression(1.0), {{"x", {2, 4, 5, 8}}})),
              std::vector<Kind>{Kind::FusedKernel});
    // Given another dtype than its input's, it is still the one launch.
    const PhysicalOutputs given = resolvedForPlanningTest(loweredOutputs(x.upsample({2, 2}).withOutputDType(DataType::BF16), dims));
    EXPECT_EQ(given.expr->nodes.at(given.outputs.at(0).node_idx).output_dtype, DataType::BF16);
    EXPECT_EQ(plannedKinds(given), std::vector<Kind>{Kind::FusedKernel});
    EXPECT_EQ(plannedKinds(loweredOutputs(x.upsample({2, 2}).withOutputDType(DataType::BF16) + lateral, dims)),
              std::vector<Kind>{Kind::FusedKernel});
    // A linear one is a stage of its own between them.
    EXPECT_EQ(plannedKinds(loweredOutputs((x * Expression(2.0)).upsample({2, 2}, UpsamplingKind::Linear) + lateral, dims)),
              (std::vector<Kind>{Kind::FusedKernel, Kind::Upsampling, Kind::FusedKernel}));
}

TEST(UpsamplingExpression, LoweringRenumbersTheNodesAndTheOutputsThatNameThem) {
    const Expression x = xInput();
    const Expression first = x.upsample({2, 2}), linear = x.upsample({2, 2}, UpsamplingKind::Linear);
    const Expression second = (first + linear).upsample({3, 1});
    PhysicalOutputs outputs = Expression::outputs({{"first", first}, {"linear", linear}, {"second", second}}).physicalOutputs();
    const DimsByName dims = {{"x", {2, 4, 5, 8}}};
    ASSERT_TRUE(lowerToGeneralFormsForTest(outputs, dims));
    for (uint32_t i = 0; i < outputs.expr->nodes.size(); ++i) {
        const ExprNode& node = outputs.expr->nodes[i];
        EXPECT_TRUE(node.lhs == UINT32_MAX || node.lhs < i);
        EXPECT_TRUE(node.rhs == UINT32_MAX || node.rhs < i);
    }
    const auto opOf = [&](const std::string& name) {
        for (const NamedOutput& output : outputs.outputs) {
            if (output.name == name) return outputs.expr->nodes.at(output.node_idx).op;
        }
        throw std::runtime_error("no output " + name);
    };
    EXPECT_EQ(opOf("first"), ExprOp::RESHAPE);
    EXPECT_EQ(opOf("linear"), ExprOp::UPSAMPLE);
    EXPECT_EQ(opOf("second"), ExprOp::RESHAPE);
    const std::vector<Dims> output_dims = inferOutputDims(outputs, dims);
    for (size_t i = 0; i < outputs.outputs.size(); ++i)
        EXPECT_EQ(output_dims.at(i), outputs.outputs[i].name == "second" ? (Dims{2, 24, 10, 8}) : (Dims{2, 8, 10, 8}));

    // One whose input is a view that is not dense stays as it is: a reshape reads dense storage.
    PhysicalOutputs viewed = outputsOf(first);
    EXPECT_FALSE(lowerToGeneralFormsForTest(viewed, dims, /*operands_are_dense=*/false));
    EXPECT_TRUE(hasOp(viewed, ExprOp::UPSAMPLE));
}

TEST(UpsamplingExpression, ForwardAndBackwardMatchTheDefinition) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    std::mt19937 rng(20261226);
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        for (const Up& up : upsamplings()) {
            SCOPED_TRACE(up.name + " " + TensorDescriptor::getElementTypeName(dtype));
            const bool linear = up.kind == UpsamplingKind::Linear;
            const Dims output_dims = up.outputDims();
            const std::vector<float> x = randomValues(countOf(up.input), rng), dy = randomValues(countOf(output_dims), rng);
            const Reference reference = referenceOf(up.shape(), x, dy);
            FusedEquation forward = FusedEquation::compile(outputsOf(up.of(xInput(dtype))), 0);
            std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(dtype, up.input, x, stream)}};
            StampedExecutionPlan plan = forward.stamp(inputs, stream);
            EXPECT_EQ(plan.stageKindNames(), std::vector<std::string>{up.repeats ? "FusedKernel" : "Upsampling"});
            plan.run();
            stream.synchronize();
            const Tensor y = plan.output("y");
            EXPECT_EQ(y.getDimensions(), output_dims);
            EXPECT_EQ(y.getDataType(), dtype);
            expectSaysWhatItReads(plan, inputs.at("x"), y);
            expectMatches(fromGpu(y, stream), reference.y, reference.ySizes, dtype, linear, "y");

            // The backward reads no value of the forward.
            FusedEquation backward = forward.compileBackward({"x"}, "dy");
            EXPECT_FALSE(backward.requiresForwardExecutionForBackward());
            inputs.emplace("dy", toGpu(dtype, output_dims, dy, stream));
            StampedExecutionPlan gradient = backward.stamp(inputs, stream);
            EXPECT_EQ(gradient.stageKindNames(), std::vector<std::string>{up.repeats ? "Reduction" : "Upsampling"});
            gradient.run();
            stream.synchronize();
            const Tensor dx = gradient.output("x_grad");
            EXPECT_EQ(dx.getDimensions(), up.input);
            EXPECT_EQ(dx.getDataType(), dtype);
            expectSaysWhatItReads(gradient, inputs.at("dy"), dx);
            expectMatches(fromGpu(dx, stream), reference.dx, reference.dxSizes, dtype, linear, "dx");
        }
    }
}

TEST(UpsamplingExpression, OneEquationRunsAtEveryInputSizeAndIsLoweredByEach) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    std::mt19937 rng(7);
    // To 12x12: by whole factors from 4x6, not from 5x6, and a copy of 12x12.
    FusedEquation forward = FusedEquation::compile(outputsOf(xInput().upsampleTo({12, 12})), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");
    for (const auto& [input, repeats] : std::vector<std::pair<Dims, bool>>{
             {{2, 4, 6, 8}, true}, {{2, 5, 6, 8}, false}, {{3, 12, 12, 8}, false}, {{2, 4, 6, 8}, true}}) {
        const Up up{"to 12x12", input, {}, {12, 12}, UpsamplingKind::Nearest, false, repeats};
        const std::vector<float> x = randomValues(countOf(input), rng), dy = randomValues(countOf(up.outputDims()), rng);
        const Reference reference = referenceOf(up.shape(), x, dy);
        const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(DataType::FP32, input, x, stream)},
                                                                {"dy", toGpu(DataType::FP32, up.outputDims(), dy, stream)}};
        StampedExecutionPlan plan = forward.stamp({{"x", inputs.at("x")}}, stream);
        StampedExecutionPlan gradient = backward.stamp(inputs, stream);
        EXPECT_EQ(plan.stageKindNames(), std::vector<std::string>{repeats ? "FusedKernel" : "Upsampling"});
        EXPECT_EQ(gradient.stageKindNames(), std::vector<std::string>{repeats ? "Reduction" : "Upsampling"});
        plan.run();
        gradient.run();
        stream.synchronize();
        expectMatches(fromGpu(plan.output("y"), stream), reference.y, reference.ySizes, DataType::FP32, false, "y");
        expectMatches(fromGpu(gradient.output("x_grad"), stream), reference.dx, reference.dxSizes, DataType::FP32, false, "dx");
    }
}

TEST(UpsamplingExpression, BetweenOtherOpsMatchesTheDefinition) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    std::mt19937 rng(77);
    // y = z z with z = upsample(1.5 x) + lateral: the gradient reads z, a value the forward keeps past the lowering.
    for (const UpsamplingKind kind : {UpsamplingKind::Nearest, UpsamplingKind::Linear}) {
        const Up up{"2x", {2, 4, 5, 8}, {2, 2}, {}, kind, false, kind == UpsamplingKind::Nearest};
        SCOPED_TRACE(up.repeats ? "nearest" : "linear");
        const Dims output_dims = up.outputDims();
        const std::vector<float> x = randomValues(countOf(up.input), rng), lateral = randomValues(countOf(output_dims), rng);
        const std::vector<float> dy = randomValues(countOf(output_dims), rng);
        std::vector<float> scaled = x;
        for (float& value : scaled) value *= 1.5F;
        std::vector<double> z = referenceOf(up.shape(), scaled, dy).y, y(z.size());
        std::vector<float> dz(z.size());
        for (size_t i = 0; i < z.size(); ++i) {
            z[i] += lateral[i];
            y[i] = z[i] * z[i];
            dz[i] = static_cast<float>(2.0 * z[i] * dy[i]);
        }
        std::vector<double> dx = referenceOf(up.shape(), scaled, dz).dx;
        for (double& value : dx) value *= 1.5;
        const Expression merged =
            up.of(xInput() * Expression(1.5)) + Expression::input("lateral", DataType::FP32, DataType::FP32);
        FusedEquation forward = FusedEquation::compile(outputsOf(merged * merged), 0);
        FusedEquation backward = forward.compileBackward({"x"}, "dy");
        const std::unordered_map<std::string, Tensor> inputs = {{"x", toGpu(DataType::FP32, up.input, x, stream)},
                                                                {"lateral", toGpu(DataType::FP32, output_dims, lateral, stream)},
                                                                {"dy", toGpu(DataType::FP32, output_dims, dy, stream)}};
        std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(inputs, stream);
        pair.first.run();
        pair.second.run();
        stream.synchronize();
        const auto expectNear = [](const std::vector<float>& got, const std::vector<double>& want, const char* what) {
            ASSERT_EQ(got.size(), want.size());
            for (size_t i = 0; i < got.size(); ++i)
                ASSERT_NEAR(got[i], want[i], 2.0e-5 * (1.0 + std::fabs(want[i]))) << what << " at " << i;
        };
        expectNear(fromGpu(pair.first.output("y"), stream), y, "y");
        expectNear(fromGpu(pair.second.output("x_grad"), stream), dx, "dx");
    }
}

TEST(UpsamplingExpression, ItsResultTakesTheDTypeItIsGiven) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    std::mt19937 rng(5);
    for (const Up& up : {upsamplings()[0], upsamplings()[8], upsamplings()[10]}) {
        SCOPED_TRACE(up.name);
        const std::vector<float> x = randomValues(countOf(up.input), rng);
        const Reference reference = referenceOf(up.shape(), x, std::vector<float>(countOf(up.outputDims()), 0.0F));
        for (const auto& [in_dtype, out_dtype] : std::vector<std::pair<DataType, DataType>>{
                 {DataType::BF16, DataType::FP32}, {DataType::FP32, DataType::BF16}, {DataType::FP16, DataType::BF16}}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(in_dtype) + " to " + TensorDescriptor::getElementTypeName(out_dtype));
            FusedEquation forward = FusedEquation::compile(outputsOf(up.of(xInput(in_dtype)).withOutputDType(out_dtype)), 0);
            StampedExecutionPlan plan = forward.stamp({{"x", toGpu(in_dtype, up.input, x, stream)}}, stream);
            plan.run();
            stream.synchronize();
            EXPECT_EQ(plan.output("y").getDataType(), out_dtype);
            expectMatches(
                fromGpu(plan.output("y"), stream), reference.y, reference.ySizes, out_dtype, up.kind == UpsamplingKind::Linear, "y");
        }
    }
    // Types the kernels do not hold are refused when the stage is compiled.
    EXPECT_THROW((void)FusedEquation::compile(outputsOf(xInput(DataType::INT32).upsample({2, 2}, UpsamplingKind::Linear)), 0)
                     .stamp({{"x", Tensor(gpuPlacement, TensorDescriptor(DataType::INT32, {2, 4, 5, 8}))}}, stream),
                 std::runtime_error);
}

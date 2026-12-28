// A joined reduction (Utilities/TensorOperations/Reduction/Joined/JoinedReduction.h): which problems one pass covers and as
// what shape, the slot a thread takes, where the planner takes it, and, on a device, its values against the definition at
// random shapes over every operation and dtype, as the pass of a reducer's stamp, and fused with kernels on both sides. The seed is random unless THOR_JOINED_REDUCTION_SEED is set; every failure names it.

#include "test/Utilities/TensorOperations/Reduction/ReductionTestSupport.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/StitchedKernels.h"
#include "Utilities/TensorOperations/Reduction/Joined/JoinedReduction.h"
#include "Utilities/TensorOperations/Reduction/Planner/DenseReductionPlanner.h"
#include "Utilities/TensorOperations/Reduction/Planner/DenseReductionPlanning.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionInternal;
using namespace ThorImplementation::ReductionTestSupport;
using Joined::JoinedReductionKernel;
using Joined::JoinedShape;

namespace {

DenseReductionProblem problemOf(const std::vector<uint64_t>& dims, const std::vector<uint32_t>& axes) {
    return makeInitialDenseReductionProblem(dims, axes, DenseReductionAggregateKind::Value, DenseReductionOutputSpec{});
}

// Every value of the output from the definition, in double: `dims` reduced over `axes`.
std::vector<double> reference(const std::vector<float>& input, const std::vector<uint64_t>& dims, const std::vector<uint32_t>& axes, ReductionOp op) {
    uint64_t outputs = 1, factor = 1;
    std::vector<uint64_t> stride(dims.size(), 0);  // in the output; 0 along a reduced axis
    for (size_t axis = dims.size(); axis-- > 0;) {
        if (std::find(axes.begin(), axes.end(), axis) != axes.end()) {
            factor *= dims[axis];
            continue;
        }
        stride[axis] = outputs;
        outputs *= dims[axis];
    }
    const bool least = op == ReductionOp::Min, most = op == ReductionOp::Max;
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> out(outputs, op == ReductionOp::Product ? 1.0 : least ? infinity : most ? -infinity : 0.0);
    for (uint64_t i = 0; i < input.size(); ++i) {
        uint64_t rest = i, to = 0;
        for (size_t axis = dims.size(); axis-- > 0;) {
            to += rest % dims[axis] * stride[axis];
            rest /= dims[axis];
        }
        const double x = input[i];
        double& y = out[to];
        switch (op) {
            case ReductionOp::Sum:
            case ReductionOp::Mean: y += x; break;
            case ReductionOp::L1Norm: y += std::fabs(x); break;
            case ReductionOp::L2Norm:
            case ReductionOp::SumSquares: y += x * x; break;
            case ReductionOp::Product: y *= x; break;
            case ReductionOp::Min: y = std::min(y, x); break;
            case ReductionOp::Max: y = std::max(y, x); break;
        }
    }
    for (double& y : out) {
        if (op == ReductionOp::Mean) y /= static_cast<double>(factor);
        if (op == ReductionOp::L2Norm) y = std::sqrt(y);
    }
    return out;
}

constexpr std::array<ReductionOp, 8> kOperations = {ReductionOp::Sum, ReductionOp::Min, ReductionOp::Max, ReductionOp::Product,
                                                    ReductionOp::Mean, ReductionOp::L1Norm, ReductionOp::L2Norm, ReductionOp::SumSquares};
constexpr std::array<DataType, 5> kDTypes = {DataType::FP32, DataType::BF16, DataType::FP16, DataType::FP8_E4M3, DataType::FP8_E5M2};

struct Drawn {
    std::vector<uint64_t> dims;
    std::vector<uint32_t> axes;
};

// One to three reduced axes with a kept axis after each and, half the time, one before the first.
Drawn draw(std::mt19937_64& random) {
    const auto of = [&](std::initializer_list<uint64_t> values) { return *(values.begin() + random() % values.size()); };
    Drawn drawn;
    if (random() % 2 == 0) drawn.dims.push_back(of({2, 3, 5}));
    const size_t runs = 1 + random() % 3;
    for (size_t run = 0; run < runs; ++run) {
        drawn.axes.push_back(static_cast<uint32_t>(drawn.dims.size()));
        drawn.dims.push_back(of({2, 2, 3, 4, 8, 9}));
        if (run + 1 < runs) drawn.dims.push_back(of({2, 3, 5, 7}));
    }
    drawn.dims.push_back(of({1, 2, 3, 4, 8, 12, 16, 48, 100}));
    if (drawn.dims.back() == 1) drawn.dims.back() = 6;
    return drawn;
}

}  // namespace

TEST(JoinedReduction, AProblemsRunsAreTheShapesLastOnes) {
    const JoinedShape two = Joined::joinedShapeOf(problemOf({16, 56, 2, 28, 4, 256}, {2, 4}));
    EXPECT_EQ(two, (JoinedShape{{1, 16 * 56, 28}, {1, 2, 4}, 256}));
    EXPECT_EQ(two.factor(), 8u);
    EXPECT_EQ(two.inputElements(), 16u * 56 * 2 * 28 * 4 * 256);
    EXPECT_EQ(two.outputElements(), 16u * 56 * 28 * 256);
    // Neighbouring axes are one run, and an axis of 1 is none.
    EXPECT_EQ(Joined::joinedShapeOf(problemOf({3, 2, 2, 5, 1, 7, 4, 8, 9}, {1, 2, 4, 6})), (JoinedShape{{1, 3, 35}, {1, 4, 4}, 72}));
    // The first axis reduced: nothing is kept before it.
    EXPECT_EQ(Joined::joinedShapeOf(problemOf({2, 5, 3, 7, 4, 8}, {0, 2, 4})), (JoinedShape{{1, 5, 7}, {2, 3, 4}, 8}));
    EXPECT_EQ(Joined::joinedShapeOf(problemOf({6, 2, 8}, {1})), (JoinedShape{{1, 1, 6}, {1, 1, 2}, 8}));
}

TEST(JoinedReduction, SaysWhatItDoesNotCover) {
    EXPECT_EQ(Joined::whyNotJoined(problemOf({4, 2, 4, 2, 4}, {1, 3})), "");
    EXPECT_NE(Joined::whyNotJoined(problemOf({4, 2, 4, 2}, {1, 3})), "");                    // the last axis
    EXPECT_NE(Joined::whyNotJoined(problemOf({2, 3, 2, 3, 2, 3, 2, 3}, {0, 2, 4, 6})), "");  // four runs
    EXPECT_EQ(Joined::whyNotJoined(problemOf({64, 3, 64, 3}, {0, 2})), "");
    EXPECT_NE(Joined::whyNotJoined(problemOf({64, 3, 65, 3}, {0, 2})), "");  // over the largest factor
    DenseReductionOutputSpec index;
    index.produce_index = true;
    EXPECT_NE(Joined::whyNotJoined(makeInitialDenseReductionProblem({4, 2, 4}, {1}, DenseReductionAggregateKind::Arg, index)), "");
    EXPECT_THROW((void)Joined::joinedShapeOf(problemOf({4, 2, 4, 2}, {1, 3})), std::invalid_argument);
}

TEST(JoinedReduction, RowsAreAddedUpInShards) {
    constexpr uint32_t kMultiprocessors = 170;
    for (const auto& [outer, rows, inner] : {std::array<uint64_t, 3>{1, 32 * 224 * 224, 64}, {1, 32 * 28 * 28, 512}, {8, 2048, 2048}, {1, 48000, 512}}) {
        const std::optional<Joined::RowsInShards> shape = Joined::rowsInShards(outer, rows, inner, DataType::BF16, 4, kMultiprocessors);
        ASSERT_TRUE(shape.has_value());
        EXPECT_EQ(shape->pass.inputElements(), outer * rows * inner);
        EXPECT_EQ(shape->pass.outputElements(), shape->partialElements());
        EXPECT_EQ(shape->partialElements(), outer * shape->shards * inner);
        EXPECT_GE(shape->shards, 2u);
        EXPECT_GE(shape->pass.factor(), Joined::kLeastRowsAtOnce);
        EXPECT_LE(shape->pass.factor(), Joined::kMostFactor);
        EXPECT_GE(shape->partialElements() / 4, kMultiprocessors * 256u);  // a thread a slot
    }
    EXPECT_FALSE(Joined::rowsInShards(1, 1024, 64, DataType::BF16, 4, kMultiprocessors).has_value());     // too small
    EXPECT_FALSE(Joined::rowsInShards(1, 1000003, 512, DataType::BF16, 4, kMultiprocessors).has_value());  // a prime number of rows
}

TEST(JoinedReduction, ASlotIsTheMostThatFits) {
    using D = DataType;
    EXPECT_EQ(Joined::joinedSlotElements(256, D::BF16, 16, D::BF16, 16), 8u);
    EXPECT_EQ(Joined::joinedSlotElements(256, D::FP32, 16, D::FP32, 16), 4u);
    EXPECT_EQ(Joined::joinedSlotElements(256, D::FP8_E4M3, 16, D::FP8_E4M3, 16), 16u);
    EXPECT_EQ(Joined::joinedSlotElements(256, D::BF16, 16, D::FP32, 16), 4u);  // 16 bytes of the wider
    EXPECT_EQ(Joined::joinedSlotElements(100, D::BF16, 16, D::BF16, 16), 4u);  // whole slots of the last axis
    EXPECT_EQ(Joined::joinedSlotElements(3, D::FP8_E5M2, 16, D::FP8_E5M2, 16), 1u);
    EXPECT_EQ(Joined::joinedSlotElements(256, D::BF16, 8, D::BF16, 16), 4u);  // as aligned as the tensor
    EXPECT_EQ(Joined::joinedSlotElements(256, D::BF16, 2, D::BF16, 16), 1u);
}

// The bytes the rule is asked about: of the input and the output, and of the smallest tensor that one pass would leave.
bool faster(const std::vector<uint64_t>& dims, const std::vector<uint32_t>& axes, DataType dtype) {
    uint64_t inputs = 1, factor = 1, largest = 1;
    for (const uint64_t dim : dims) inputs *= dim;
    for (const uint32_t axis : axes) {
        factor *= dims[axis];
        largest = std::max(largest, dims[axis]);
    }
    const uint64_t bytes = TensorDescriptor(dtype, {inputs}).getArraySizeInBytes();
    return Joined::joinedIsFaster(factor, bytes + bytes / factor, inputs / largest * 4);
}

// Cases of thor_joined_reduction_benchmark on an RTX 5090, and how many times as fast as a pass a run it was.
TEST(JoinedReduction, IsTakenWhereItWasFaster) {
    using D = DataType;
    EXPECT_TRUE(faster({16, 56, 2, 56, 2, 256}, {2, 4}, D::BF16));               // 2.42
    EXPECT_TRUE(faster({16, 56, 2, 56, 2, 256}, {2, 4}, D::FP32));               // 1.73
    EXPECT_TRUE(faster({16, 56, 2, 56, 2, 256}, {2, 4}, D::FP8_E4M3));           // 3.76
    EXPECT_TRUE(faster({16, 8, 2, 28, 2, 28, 2, 128}, {2, 4, 6}, D::FP8_E4M3));  // 6.53
    EXPECT_TRUE(faster({16, 512, 2, 512, 2, 3}, {2, 4}, D::BF16));               // 2.75
    EXPECT_TRUE(faster({16, 14, 8, 14, 8, 256}, {2, 4}, D::FP32));               // 1.08
    EXPECT_TRUE(faster({1, 56, 2, 56, 2, 256}, {2, 4}, D::FP8_E4M3));            // 2.33, 4 MB
    EXPECT_TRUE(faster({4, 4, 4, 14, 4, 14, 4, 256}, {2, 4, 6}, D::FP32));       // 1.29
    EXPECT_TRUE(faster({1, 28, 2, 28, 2, 256}, {2, 4}, D::BF16));                // 1.72, 2 MB
    EXPECT_TRUE(faster({1, 28, 2, 28, 2, 256}, {2, 4}, D::FP8_E4M3));            // 2.05, 1 MB
    // Two steps a thread, from 0.2 MB.
    EXPECT_TRUE(faster({1, 14, 4, 14, 4, 256}, {2, 4}, D::BF16));     // 1.27, 1.7 MB
    EXPECT_TRUE(faster({1, 7, 4, 7, 4, 256}, {2, 4}, D::FP32));       // 1.40, 0.9 MB
    EXPECT_TRUE(faster({1, 7, 4, 7, 4, 256}, {2, 4}, D::BF16));       // 1.45, 0.4 MB
    EXPECT_TRUE(faster({1, 7, 4, 7, 4, 256}, {2, 4}, D::FP8_E4M3));   // 1.16, 0.2 MB
    // Nothing between to save.
    EXPECT_FALSE(faster({16, 14, 128, 28, 2, 64}, {2, 4}, D::FP8_E4M3));  // 0.94
    EXPECT_FALSE(faster({16, 28, 2, 14, 128, 64}, {2, 4}, D::BF16));      // 0.99
    // Too few outputs under a large factor.
    EXPECT_FALSE(faster({4, 16, 16, 16, 1024}, {1, 3}, D::BF16));      // 0.80
    EXPECT_FALSE(faster({16, 7, 16, 7, 16, 256}, {2, 4}, D::FP8_E4M3));  // 0.82
    EXPECT_FALSE(faster({4, 32, 16, 32, 256}, {1, 3}, D::FP32));       // 0.43
    EXPECT_FALSE(faster({4, 64, 4, 64, 256}, {1, 3}, D::BF16));        // 0.05
    // More steps under 2 MiB each, and one under 128 KiB in all.
    EXPECT_FALSE(faster({1, 7, 8, 7, 8, 256}, {2, 4}, D::BF16));
    EXPECT_FALSE(faster({1, 7, 2, 7, 2, 256}, {2, 4}, D::BF16));
}

TEST(JoinedReduction, ThePlannerTakesItAsTheWholePlan) {
    DenseReductionPlannerContext context;  // no selectors: a site would throw
    context.rk.original_input_dtype = DataType::BF16;
    DenseReductionOutputSpec output;
    output.value_dtype = DataType::BF16;
    const DenseReductionProblem problem = makeInitialDenseReductionProblem({16, 56, 2, 28, 4, 256}, {2, 4}, DenseReductionAggregateKind::Value, output);
    const DenseReductionPlan plan = planDenseReduction(problem, context);
    ASSERT_EQ(plan.steps.size(), 1u);
    const DenseReductionCandidate& pass = plan.steps[0].selected_candidate;
    EXPECT_EQ(pass.family, DenseReducerFamily::Joined);
    EXPECT_FALSE(hasDenseReductionSites(plan.final_problem));
    EXPECT_EQ(pass.next_bytes, 16u * 56 * 28 * 256 * 2);  // the output's dtype
    EXPECT_EQ(deriveDensePassRole(problem, pass.next_problem), DensePassRole::Complete);
    const auto* const joined = dynamic_cast<const Joined::JoinedPhysicalPlan*>(pass.physical_plan.get());
    ASSERT_NE(joined, nullptr);
    EXPECT_EQ(joined->name(), "joined:2x4");
    EXPECT_EQ(joined->input_dimensions, (std::vector<uint64_t>{16 * 56, 2, 28, 4, 256}));
    EXPECT_EQ(joined->reduction_axes, (std::vector<uint32_t>{1, 3}));
    EXPECT_EQ(joined->input_dtype, DataType::BF16);
    EXPECT_EQ(joined->kernel, nullptr);  // a plan compiles nothing
    EXPECT_NE(formatDenseReductionPlanDiagnostics(plan).find("joined:2x4"), std::string::npos);
}

TEST(JoinedReduction, ItIsOfTwoOrMoreRunsAndOfValues) {
    const auto proposed = [](const DenseReductionProblem& problem) { return Joined::proposeJoinedPass(problem, DataType::FP32, uint64_t{1} << 40).has_value(); };
    EXPECT_TRUE(proposed(problemOf({64, 56, 2, 56, 2, 64}, {2, 4})));
    EXPECT_FALSE(proposed(problemOf({64, 56, 2, 56, 2, 64}, {2})));
    EXPECT_FALSE(proposed(problemOf({64, 56, 2, 56, 128}, {2, 4})));  // the last axis
    DenseReductionOutputSpec index;
    index.produce_index = true;
    EXPECT_FALSE(proposed(makeInitialDenseReductionProblem({64, 56, 2, 56, 2, 64}, {2, 4}, DenseReductionAggregateKind::Arg, index)));
    DenseReductionOutputSpec wide;
    wide.value_dtype = DataType::FP64;
    EXPECT_FALSE(proposed(makeInitialDenseReductionProblem({64, 56, 2, 56, 2, 64}, {2, 4}, DenseReductionAggregateKind::Value, wide)));
}

TEST(JoinedReduction, RandomShapesOfEveryOperationAndDType) {
    REQUIRE_CUDA_DEVICE();
    const char* const set = std::getenv("THOR_JOINED_REDUCTION_SEED");
    const uint64_t seed = set != nullptr ? std::strtoull(set, nullptr, 10) : std::random_device{}();
    std::cout << "[ joined reduction ] THOR_JOINED_REDUCTION_SEED=" << seed << std::endl;
    std::mt19937_64 random(seed);
    Stream stream(0);
    // Every operation, and every input dtype several times; every other case to FP32, every fourth off alignment.
    for (size_t index = 0; index < 24; ++index) {
        const ReductionOp op = kOperations[index % kOperations.size()];
        const DataType input_dtype = kDTypes[index % kDTypes.size()], output_dtype = random() % 2 == 0 ? input_dtype : DataType::FP32;
        const Drawn drawn = draw(random);
        const uint64_t elements = std::accumulate(drawn.dims.begin(), drawn.dims.end(), uint64_t{1}, std::multiplies<>());
        const uint64_t offset = index % 4 == 3 ? 1 + random() % 5 : 0;
        const float output_scale = random() % 2 == 0 ? 1.0f : 0.5f;
        std::ostringstream what;
        what << "THOR_JOINED_REDUCTION_SEED=" << seed << " case " << index << ": operation " << static_cast<int>(op) << ", " << TensorDescriptor::getElementTypeName(input_dtype) << " to "
             << TensorDescriptor::getElementTypeName(output_dtype) << ", offset " << offset << ", dims";
        for (const uint64_t dim : drawn.dims) what << " " << dim;
        what << ", axes";
        for (const uint32_t axis : drawn.axes) what << " " << axis;
        SCOPED_TRACE(what.str());

        // Eighths in [-1, 1], exact in every dtype. A product's are powers of two near 1, so that it stays in range.
        std::vector<float> stored(offset + elements);
        for (float& value : stored) value = op == ReductionOp::Product ? (random() % 2 == 0 ? 1.0f : -1.0f) * (random() % 16 == 0 ? 2.0f : 1.0f) : static_cast<float>(static_cast<int>(random() % 17) - 8) / 8.0f;
        const Tensor storage = makeGpuTensor(stored, {offset + elements}, stream, input_dtype);
        const uint64_t element_bytes = storage.getArraySizeInBytes() / stored.size();
        const StridedSpan input = StridedSpan(storage).bytesAs(offset * element_bytes, input_dtype, drawn.dims);

        const JoinedShape shape = Joined::joinedShapeOf(problemOf(drawn.dims, drawn.axes));
        const JoinedReductionKernel kernel(shape, makeValueReductionStageSemantics(op, ReductionStageRole::Complete, shape.factor()), input_dtype, output_dtype, 0,
                                           static_cast<uint32_t>(input.alignmentBytes(16)));
        const Tensor output = makeGpuTensor(std::vector<float>(shape.outputElements(), -77.0f), {shape.outputElements()}, stream, output_dtype);
        kernel.launch(input, output, output_scale, stream);

        std::vector<double> want = reference(std::vector<float>(stored.begin() + static_cast<int64_t>(offset), stored.end()), drawn.dims, drawn.axes, op);
        // What the dtype keeps of the FP32 result, by a store of it.
        std::vector<float> scaled(want.size());
        for (size_t i = 0; i < want.size(); ++i) scaled[i] = static_cast<float>(want[i] * output_scale);
        const std::vector<float> expected = copyGpuTensorAsFloat(makeGpuTensor(scaled, {scaled.size()}, stream, output_dtype), stream);
        const std::vector<float> got = copyGpuTensorAsFloat(output, stream);
        ASSERT_EQ(got.size(), expected.size());
        // Sums of eighths and products of powers of two are exact in FP32; a mean and a root are rounded once, which can
        // turn one tie of a narrow dtype.
        const bool exact = op != ReductionOp::Mean && op != ReductionOp::L2Norm;
        const float step = output_dtype == DataType::FP32 ? 1e-6f : output_dtype == DataType::BF16 ? 1.0f / 128 : output_dtype == DataType::FP16 ? 1.0f / 1024 : output_dtype == DataType::FP8_E4M3 ? 1.0f / 8 : 1.0f / 4;
        size_t differ = 0;
        for (size_t i = 0; i < got.size(); ++i) differ += (exact ? got[i] == expected[i] : std::fabs(got[i] - expected[i]) <= step * std::fabs(expected[i]) + 1e-7f) ? 0 : 1;
        EXPECT_EQ(differ, 0u) << "of " << got.size();
    }
}

// scale: m = a b, b a value a channel of the input's; the reduction of m to s; and gate: z = s w + c, c a value a channel of
// the output's. Both tensors' last axes are the shape's, but the output's channels are `channels`.
std::vector<FusableKernel> scaledReducedGated(const JoinedShape& shape, ReductionOp op, DataType dtype, DataType reduced_dtype, uint64_t channels) {
    using KernelStitcher::PortAccess;
    const uint64_t inputs = shape.inputElements(), outputs = shape.outputElements();
    std::vector<FusableKernel> sequence(3);
    KernelStitcher::KernelSource &scale = sequence[0].source, &gate = sequence[2].source;
    scale.label = "scale";
    scale.value = "{m} = {a} * {b};";
    scale.channels = shape.inner;
    scale.inputs = {{"a", "a", dtype, PortAccess::Elementwise, inputs}, {"b", "b", DataType::FP32, PortAccess::Channel, shape.inner}};
    scale.outputs = {{"m", "m", dtype, PortAccess::Elementwise, inputs}};
    sequence[1] = Joined::fusableJoinedReduction(shape, makeValueReductionStageSemantics(op, ReductionStageRole::Complete, shape.factor()), dtype, reduced_dtype, "m", "s", 0.5f);
    gate.label = "gate";
    gate.value = "{z} = {s} * {w} + {c};";
    gate.channels = channels;
    gate.inputs = {{"s", "s", reduced_dtype, PortAccess::Elementwise, outputs}, {"w", "w", dtype, PortAccess::Elementwise, outputs}, {"c", "c", DataType::FP32, PortAccess::Channel, channels}};
    gate.outputs = {{"z", "z", DataType::FP32, PortAccess::Elementwise, outputs}};
    return sequence;
}

TEST(JoinedReduction, ItTakesKernelsOnBothSides) {
    const JoinedShape shape = Joined::joinedShapeOf(problemOf({2, 12, 2, 6, 3, 4, 96}, {2, 4}));
    ASSERT_EQ(shape.inner, 4u * 96);
    const std::vector<FusableKernel> sequence = scaledReducedGated(shape, ReductionOp::Sum, DataType::BF16, DataType::BF16, /*channels=*/96);
    const std::vector<KernelStitcher::KernelSource> sources = {sequence[0].source, sequence[1].source, sequence[2].source};
    EXPECT_EQ(KernelStitcher::groupSequence(sources, KernelStitcher::Grouping::Fused).size(), 1u);
    const KernelStitcher::StitchedKernel kernel = KernelStitcher::stitch(sources, {});
    EXPECT_EQ(kernel.owner, 1);
    EXPECT_EQ(kernel.elements_per_slot, 8u);
    EXPECT_EQ(kernel.elements, shape.outputElements());
    // What is between is no tensor, and each side counts its own channels.
    size_t tensors = 0;
    for (const auto& argument : kernel.arguments) {
        if (argument.is_scalar || argument.absent) continue;
        ++tensors;
        EXPECT_NE(argument.name, "m");
        EXPECT_NE(argument.name, "s");
    }
    EXPECT_EQ(tensors, 5u);  // a, b, w, c and z
    EXPECT_NE(kernel.source.find("% 384ull"), std::string::npos) << kernel.source;
    EXPECT_NE(kernel.source.find("% 96ull"), std::string::npos) << kernel.source;
    EXPECT_EQ(kernel.source.find("@stitch"), std::string::npos);
    // The launch: a thread a slot of the output, whatever is fused.
    const FusableLaunch launch = sequence[1].launch(DirectConv1dKernel{});
    EXPECT_EQ(launch.blocks, (shape.outputElements() / 8 + 255) / 256);
    EXPECT_EQ(std::get<unsigned long long>(launch.scalars.at(0)), shape.outputElements() / 8);
    // A slot of 8 would cross rows of 12 channels: said before anything is stitched.
    const std::vector<FusableKernel> crossing = scaledReducedGated(shape, ReductionOp::Sum, DataType::BF16, DataType::BF16, /*channels=*/12);
    EXPECT_NE(KernelStitcher::whyNotFused({crossing[0].source, crossing[1].source}, crossing[2].source), "");
    // In FP8 a slot is 8 elements, the stitcher's most, where the kernel by itself takes 16.
    EXPECT_EQ(scaledReducedGated(shape, ReductionOp::Sum, DataType::FP8_E4M3, DataType::FP32, 96)[1].source.elements_per_slot, 4u);
    EXPECT_EQ(scaledReducedGated(shape, ReductionOp::Sum, DataType::FP8_E4M3, DataType::FP8_E4M3, 96)[1].source.elements_per_slot, 8u);
}

TEST(JoinedReduction, FusedItIsWhatTheKernelsComputeInTurn) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    std::mt19937_64 random(2542);
    const std::vector<Drawn> shapes = {{{4, 9, 2, 7, 2, 64}, {2, 4}}, {{3, 2, 5, 3, 3, 4, 24}, {1, 3, 5}}, {{2, 11, 3, 5, 4, 3}, {2, 4}}};
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP8_E4M3})
        for (const ReductionOp op : {ReductionOp::Sum, ReductionOp::Max, ReductionOp::Mean})
            for (const Drawn& drawn : shapes) {
                const JoinedShape shape = Joined::joinedShapeOf(problemOf(drawn.dims, drawn.axes));
                SCOPED_TRACE(std::string(TensorDescriptor::getElementTypeName(dtype)) + ", operation " + std::to_string(static_cast<int>(op)) + ", inner " + std::to_string(shape.inner) +
                             ", factor " + std::to_string(shape.factor()));
                const std::vector<FusableKernel> sequence = scaledReducedGated(shape, op, dtype, DataType::FP32, shape.inner);
                // Few bits each, so that no product and no sum is rounded.
                const auto values = [&](uint64_t count, std::initializer_list<float> of) {
                    std::vector<float> made(count);
                    for (float& value : made) value = *(of.begin() + random() % of.size());
                    return made;
                };
                const std::vector<float> a = values(shape.inputElements(), {-1.0f, -0.5f, 0.0f, 0.25f, 0.75f, 1.0f}), b = values(shape.inner, {0.5f, 1.0f, 2.0f}),
                                         w = values(shape.outputElements(), {-1.0f, 0.5f, 1.0f}), c = values(shape.inner, {0.0f, 1.0f, -2.0f});
                std::vector<float> scaled(a.size());
                for (size_t i = 0; i < a.size(); ++i) scaled[i] = a[i] * b[i % shape.inner];
                const std::vector<double> reduced = reference(scaled, drawn.dims, drawn.axes, op);
                std::unordered_map<std::string, Tensor> tensors;
                tensors.emplace("a", makeGpuTensor(a, {a.size()}, stream, dtype));
                tensors.emplace("b", makeGpuTensor(b, {b.size()}, stream));
                tensors.emplace("w", makeGpuTensor(w, {w.size()}, stream, dtype));
                tensors.emplace("c", makeGpuTensor(c, {c.size()}, stream));
                tensors.emplace("m", makeGpuTensor(std::vector<float>(a.size(), 0.0f), {a.size()}, stream, dtype));
                tensors.emplace("s", makeGpuTensor(std::vector<float>(w.size(), 0.0f), {w.size()}, stream));
                for (const KernelStitcher::Grouping grouping : {KernelStitcher::Grouping::Separate, KernelStitcher::Grouping::Fused}) {
                    tensors.insert_or_assign("z", makeGpuTensor(std::vector<float>(w.size(), std::numeric_limits<float>::quiet_NaN()), {w.size()}, stream));
                    const StitchedKernels kernels(sequence, {}, grouping, /*at_limit=*/false, stream);
                    EXPECT_EQ(kernels.kernels().size(), grouping == KernelStitcher::Grouping::Separate ? 3u : 1u);
                    kernels.run(tensors, stream);
                    const std::vector<float> got = copyGpuTensorAsFloat(tensors.at("z"), stream);
                    size_t differ = 0;
                    for (size_t i = 0; i < got.size(); ++i) differ += std::fabs(got[i] - (0.5 * reduced[i] * w[i] + c[i % shape.inner])) <= 1e-5 ? 0 : 1;
                    EXPECT_EQ(differ, 0u) << "of " << got.size() << ", grouping " << static_cast<int>(grouping);
                }
            }
}

// A NaN anywhere among an output's inputs is its extremum.
TEST(JoinedReduction, AnExtremumOfANaNIsNaN) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> dims = {3, 2, 5, 2, 8};
    std::vector<float> values(3 * 2 * 5 * 2 * 8);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 13) - 6.0f;
    values[((1 * 2 + 1) * 5 + 3) * 2 * 8 + 1 * 8 + 6] = std::numeric_limits<float>::quiet_NaN();
    const size_t poisoned = (1 * 5 + 3) * 8 + 6;
    for (const DataType dtype : {DataType::FP32, DataType::BF16}) {
        const Tensor input = makeGpuTensor(values, dims, stream, dtype);
        for (const ReductionOp op : {ReductionOp::Min, ReductionOp::Max}) {
            const JoinedShape shape = Joined::joinedShapeOf(problemOf(dims, {1, 3}));
            const JoinedReductionKernel kernel(shape, makeValueReductionStageSemantics(op, ReductionStageRole::Complete, shape.factor()), dtype, dtype, 0);
            const Tensor output = makeGpuTensor(std::vector<float>(shape.outputElements(), 0.0f), {shape.outputElements()}, stream, dtype);
            kernel.launch(input, output, 1.0f, stream);
            const std::vector<float> got = copyGpuTensorAsFloat(output, stream);
            for (size_t i = 0; i < got.size(); ++i) EXPECT_EQ(std::isnan(got[i]), i == poisoned) << i;
        }
    }
}

TEST(JoinedReduction, ALaunchRefusesOtherTensors) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const JoinedShape shape = Joined::joinedShapeOf(problemOf({3, 2, 5, 2, 8}, {1, 3}));
    const JoinedReductionKernel kernel(shape, makeValueReductionStageSemantics(ReductionOp::Sum, ReductionStageRole::Complete, shape.factor()), DataType::BF16, DataType::BF16, 0);
    const Tensor input = makeGpuTensor(std::vector<float>(488, 1.0f), {488}, stream, DataType::BF16);
    const Tensor output = makeGpuTensor(std::vector<float>(120, 0.0f), {120}, stream, DataType::BF16);
    const auto at = [&](uint64_t element, uint64_t elements) { return StridedSpan(input).bytesAs(element * 2, DataType::BF16, {elements}); };
    EXPECT_NO_THROW(kernel.launch(at(0, 480), output, 1.0f, stream));
    EXPECT_THROW(kernel.launch(at(0, 488), output, 1.0f, stream), std::invalid_argument);  // more elements
    EXPECT_THROW(kernel.launch(at(1, 480), output, 1.0f, stream), std::invalid_argument);  // off the slots
    EXPECT_THROW(kernel.launch(at(0, 480), makeGpuTensor(std::vector<float>(120, 0.0f), {120}, stream), 1.0f, stream), std::invalid_argument);  // another dtype
    stream.synchronize();
}

// A stamped reducer of every operation runs it as its one pass, without workspace, off alignment too. Of four runs one is
// reduced first, and the joined pass takes the other three from the FP32 tensor between.
TEST(JoinedReduction, AReducersStampRunsIt) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        Drawn drawn;
        std::vector<std::string> passes;  // the start of each's name
    };
    const std::vector<Case> cases = {{{{4, 28, 2, 28, 2, 128}, {2, 4}}, {"joined:2x2"}},
                                     {{{2, 6, 2, 12, 3, 24, 2, 96}, {2, 4, 6}}, {"joined:2x3x2"}},
                                     {{{2, 12, 2, 10, 2, 8, 2, 96}, {0, 2, 4, 6}}, {"", "joined:"}}};
    std::mt19937_64 random(2536);
    for (size_t index = 0; index < kOperations.size(); ++index) {
        const ReductionOp op = kOperations[index];
        for (const Case& c : cases) {
            const uint64_t elements = std::accumulate(c.drawn.dims.begin(), c.drawn.dims.end(), uint64_t{1}, std::multiplies<>());
            const DataType dtype = index % 2 == 0 ? DataType::BF16 : DataType::FP32;
            const uint64_t offset = index % 3 == 2 ? 1 : 0;
            SCOPED_TRACE("operation " + std::to_string(static_cast<int>(op)) + ", " + std::to_string(c.drawn.dims.size()) + " axes, offset " + std::to_string(offset));
            std::vector<float> stored(offset + elements);
            for (float& value : stored) value = op == ReductionOp::Product ? (random() % 2 == 0 ? 1.0f : -1.0f) : static_cast<float>(static_cast<int>(random() % 17) - 8) / 8.0f;
            const Tensor storage = makeGpuTensor(stored, {offset + elements}, stream, dtype);
            const StridedSpan input = StridedSpan(storage).bytesAs(offset * storage.getArraySizeInBytes() / stored.size(), dtype, c.drawn.dims);
            const Reducer reducer(op, c.drawn.axes, DataType::FP32, 0.5f);
            const auto stamped = reducer.stamp(input, stream);
            const std::vector<DensePhysicalPassDiagnostic> passes = stamped->getDensePhysicalPassDiagnostics();
            ASSERT_EQ(passes.size(), c.passes.size());
            for (size_t i = 0; i < passes.size(); ++i) EXPECT_EQ(passes[i].family.rfind(c.passes[i], 0), 0u) << passes[i].family;
            EXPECT_EQ(stamped->getWorkspaceSizeInBytes() == 0, passes.size() == 1);
            EXPECT_EQ(reducer.queryWorkspaceSizeInBytes(TensorDescriptor(dtype, c.drawn.dims), stream), stamped->getWorkspaceSizeInBytes());
            stamped->run();
            stream.synchronize();
            const std::vector<double> want = reference(std::vector<float>(stored.begin() + static_cast<int64_t>(offset), stored.end()), c.drawn.dims, c.drawn.axes, op);
            const std::vector<float> got = copyGpuTensorAsFloat(stamped->getOutputTensor(), stream);
            ASSERT_EQ(got.size(), want.size());
            size_t differ = 0;
            for (size_t i = 0; i < got.size(); ++i) differ += std::fabs(got[i] - 0.5 * want[i]) <= 1e-6 * std::fabs(want[i]) ? 0 : 1;
            EXPECT_EQ(differ, 0u) << "of " << got.size();
        }
    }
}

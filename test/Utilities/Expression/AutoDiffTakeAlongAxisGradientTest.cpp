// TAKE_ALONG_AXIS's gradient (AutoDiffVjp.cpp, shapeVjp): for out[o, j, i] = source[o, indices[o, j, i], i], the
// source's gradient is TAKE_ALONG_AXIS_BACKWARD of the incoming gradient and the forward's indices, with the source's
// length on the gather axis; the indices get none. The graph is checked without a GPU; with one, a backward compiled
// from the forward (FusedEquation::compileBackward) is stamped and run against a CPU reference.
#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "test/Utilities/TensorOperations/Reduction/ReductionTestSupport.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionTestSupport;

namespace {

using DimsMap = std::unordered_map<std::string, std::vector<uint64_t>>;

// The forward's root input dtypes: FP32, and UINT32 for the named index inputs.
void resolveForwardDTypes(PhysicalOutputs& forward, const std::vector<std::string>& index_inputs) {
    std::vector<DataType> dtypes(forward.expr->numInputs(), DataType::FP32);
    for (const NamedInput& input : forward.expr->inputs) {
        if (std::find(index_inputs.begin(), index_inputs.end(), input.name) != index_inputs.end()) {
            dtypes.at(input.slot) = DataType::UINT32;
        }
    }
    resolveOutputsDTypesInPlace(forward, dtypes);
}

// The one TAKE_ALONG_AXIS_BACKWARD node of a backward graph.
const ExprNode& onlyTakeAlongAxisBackward(const PhysicalOutputs& backward) {
    const ExprNode* found = nullptr;
    for (const ExprNode& node : backward.expr->nodes) {
        if (node.op == ExprOp::TAKE_ALONG_AXIS_BACKWARD) {
            if (found != nullptr) {
                throw std::runtime_error("test expected one take_along_axis_backward node");
            }
            found = &node;
        }
    }
    if (found == nullptr) {
        throw std::runtime_error("test expected a take_along_axis_backward node");
    }
    return *found;
}

std::string inputNameOf(const PhysicalOutputs& outputs, const ExprNode& node) {
    for (const NamedInput& input : outputs.expr->inputs) {
        if (node.op == ExprOp::INPUT && input.slot == node.input_slot) {
            return input.name;
        }
    }
    return {};
}

bool hasOutputNamed(const PhysicalOutputs& outputs, const std::string& name) {
    return std::any_of(outputs.outputs.begin(), outputs.outputs.end(), [&](const NamedOutput& output) { return output.name == name; });
}

// result[o, k, i] = the sum, in j order, of grad[o, j, i] over the j with indices[o, j, i] == k.
std::vector<float> referenceSourceGradient(const std::vector<float>& grad,
                                           const std::vector<uint64_t>& indices,
                                           const std::vector<uint64_t>& indices_dims,
                                           uint64_t axis,
                                           uint64_t source_length) {
    uint64_t outer = 1;
    uint64_t inner = 1;
    for (uint64_t d = 0; d < indices_dims.size(); ++d) {
        if (d < axis) {
            outer *= indices_dims[d];
        } else if (d > axis) {
            inner *= indices_dims[d];
        }
    }
    const uint64_t count = indices_dims[axis];
    std::vector<float> result(outer * source_length * inner, 0.0f);
    for (uint64_t o = 0; o < outer; ++o) {
        for (uint64_t j = 0; j < count; ++j) {
            for (uint64_t i = 0; i < inner; ++i) {
                const uint64_t entry = (o * count + j) * inner + i;
                if (indices[entry] < source_length) {
                    result[(o * source_length + indices[entry]) * inner + i] += grad[entry];
                }
            }
        }
    }
    return result;
}

// Indices with repeats, positions no index names, and one in ten out of range (which the forward reads as 0).
std::vector<uint64_t> testIndices(uint64_t count, uint64_t source_length, uint32_t seed) {
    std::vector<uint64_t> indices(count);
    for (uint64_t n = 0; n < count; ++n) {
        uint64_t mixed = (n + 1) * 0x9E3779B97F4A7C15ULL + seed;
        mixed = (mixed ^ (mixed >> 31)) * 0xBF58476D1CE4E5B9ULL;
        mixed ^= mixed >> 29;
        indices[n] = mixed % 10 == 0 ? source_length + mixed % 3 : (mixed >> 8) % source_length;
    }
    return indices;
}

std::vector<float> testValues(uint64_t count, float scale, int offset) {
    std::vector<float> values(count);
    for (uint64_t n = 0; n < count; ++n) {
        values[n] = static_cast<float>(static_cast<int>((n * 7 + static_cast<uint64_t>(offset)) % 13) - 6) * scale + 0.25f;
    }
    return values;
}

uint64_t product(const std::vector<uint64_t>& dims) {
    uint64_t result = 1;
    for (const uint64_t dim : dims) result *= dim;
    return result;
}

// Equal, or within relative_tolerance of the expected value's magnitude (plus one).
void expectSame(const std::vector<float>& got, const std::vector<float>& expected, float relative_tolerance = 0.0f) {
    ASSERT_EQ(got.size(), expected.size());
    for (uint64_t n = 0; n < expected.size(); ++n) {
        ASSERT_NEAR(got[n], expected[n], relative_tolerance * (1.0f + std::abs(expected[n]))) << "element " << n;
    }
}

}  // namespace

TEST(AutoDiffTakeAlongAxisGradient, TheSourcesGradientIsTheBackwardOfTheGradientAndTheForwardsIndices) {
    struct Case {
        int64_t axis;
        std::vector<uint64_t> source_dims;
        std::vector<uint64_t> indices_dims;
        std::vector<uint64_t> expected_axes;
        uint64_t expected_length;
    };
    const std::vector<Case> cases = {
        {1, {4, 8}, {4, 3}, {1}, 8},
        {-1, {2, 5, 6}, {2, 5, 3}, {UINT64_MAX}, 6},
        {0, {7, 2}, {4, 2}, {0}, 7},
    };
    for (const Case& test_case : cases) {
        SCOPED_TRACE("axis " + std::to_string(test_case.axis));
        const Expression source = Expression::input("source", DataType::FP32, DataType::FP32);
        PhysicalOutputs forward =
            Expression::outputs({{"y", source.takeAlongAxis(Expression::input("indices"), test_case.axis)}}).physicalOutputs();
        resolveForwardDTypes(forward, {"indices"});

        const DimsMap dims = {{"source", test_case.source_dims}, {"indices", test_case.indices_dims}};
        const PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"source"}, std::optional<std::string>{"dy"}, dims);
        ASSERT_TRUE(hasOutputNamed(backward, "source_grad"));
        const ExprNode& node = onlyTakeAlongAxisBackward(backward);
        EXPECT_EQ(node.reduction_axes, test_case.expected_axes);
        EXPECT_EQ(node.take_along_axis_source_length, test_case.expected_length);
        EXPECT_EQ(inputNameOf(backward, backward.expr->nodes.at(node.lhs)), "dy");
        EXPECT_EQ(inputNameOf(backward, backward.expr->nodes.at(node.rhs)), "indices");
    }
}

// The template FusedEquation::compileBackward builds before shapes are known keeps the node (with no length yet), so the
// backward's inputs include the indices; the stamped backward is rebuilt with the length.
TEST(AutoDiffTakeAlongAxisGradient, TheShapeDeferredTemplateReadsTheIndices) {
    const Expression source = Expression::input("source", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", source.takeAlongAxis(Expression::input("indices"), 1)}}).physicalOutputs();
    resolveForwardDTypes(forward, {"indices"});

    const PhysicalOutputs backward_template =
        buildDeferredShapeBackwardOutputsTemplate(forward, {"source"}, std::optional<std::string>{"dy"}, false);
    const ExprNode& node = onlyTakeAlongAxisBackward(backward_template);
    EXPECT_EQ(node.take_along_axis_source_length, 0U);
    EXPECT_EQ(inputNameOf(backward_template, backward_template.expr->nodes.at(node.rhs)), "indices");
}

// Indices the forward computes (here the argmax along the gathered axis, which makes y the row max) are read from the
// real forward: the backward lists them as a forward value it needs.
TEST(AutoDiffTakeAlongAxisGradient, ComputedIndicesAreReadFromTheForward) {
    const Expression source = Expression::input("source", DataType::FP32, DataType::FP32);
    const Expression winners = source.argmax({1});
    PhysicalOutputs forward = Expression::outputs({{"y", source.takeAlongAxis(winners, 1)}}).physicalOutputs();
    resolveForwardDTypes(forward, {});

    const BackwardBuildResult result = buildBackwardOutputsWithForwardValueRequirements(
        forward, {"source"}, std::optional<std::string>{"dy"}, DimsMap{{"source", {4, 8}}});
    const ExprNode& node = onlyTakeAlongAxisBackward(result.outputs);
    EXPECT_EQ(node.take_along_axis_source_length, 8U);

    uint32_t argmax_node = UINT32_MAX;
    for (uint32_t i = 0; i < forward.expr->nodes.size(); ++i) {
        if (forward.expr->nodes[i].op == ExprOp::REDUCE_ARGMAX) argmax_node = i;
    }
    ASSERT_NE(argmax_node, UINT32_MAX);
    const bool reads_winners = std::any_of(result.forward_value_requirements.begin(),
                                           result.forward_value_requirements.end(),
                                           [&](const ForwardValueRequirement& requirement) {
                                               return requirement.forward_node_index == argmax_node;
                                           });
    EXPECT_TRUE(reads_winners);
}

// A second derivative, through the TAKE_ALONG_AXIS_BACKWARD the first one built, is still refused by name. The first
// backward keeps every forward input among its own, source included though it reads nothing from it, and the second
// build's dims pass needs dims for each of its inputs.
TEST(AutoDiffTakeAlongAxisGradient, ASecondDerivativeIsStillRefused) {
    const Expression source = Expression::input("source", DataType::FP32, DataType::FP32);
    PhysicalOutputs forward = Expression::outputs({{"y", source.takeAlongAxis(Expression::input("indices"), 1)}}).physicalOutputs();
    resolveForwardDTypes(forward, {"indices"});
    PhysicalOutputs backward =
        buildSelfContainedBackwardOutputs(forward, {"source"}, std::optional<std::string>{"dy"}, DimsMap{{"source", {4, 8}}, {"indices", {4, 3}}});
    resolveForwardDTypes(backward, {"indices"});
    try {
        const DimsMap dims = {{"source", {4, 8}}, {"indices", {4, 3}}, {"dy", {4, 3}}};
        (void)buildSelfContainedBackwardOutputs(backward, {"dy"}, std::optional<std::string>{"ddy"}, dims);
        ADD_FAILURE() << "Expected the second derivative to be refused.";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("second derivatives through take_along_axis_backward"), std::string::npos) << e.what();
    }
}

// The backward compiled from the forward, stamped and run: the last axis, a middle axis and the first, FP32 and BF16,
// both index types, with repeated and out-of-range indices, on each of the kernel's three paths.
TEST(AutoDiffTakeAlongAxisGradient, TheCompiledBackwardMatchesTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        int64_t axis;
        uint64_t normalized_axis;
        std::vector<uint64_t> source_dims;
        std::vector<uint64_t> indices_dims;
        DataType dtype;
        DataType index_dtype;
    };
    const std::vector<Case> cases = {
        {-1, 1, {6, 11}, {6, 5}, DataType::FP32, DataType::UINT32},
        {1, 1, {4, 6, 7}, {4, 3, 7}, DataType::BF16, DataType::UINT64},
        {0, 0, {4, 9}, {5, 9}, DataType::FP32, DataType::UINT64},
        // Long index axes of results large enough for the kernel's fiber walk (TakeAlongAxisBackwardKernel.h), with
        // fibers too long for block sums: the BF16 one, along a middle axis, runs it with the stage's scratch.
        {-1, 1, {128, 16384}, {128, 24}, DataType::FP32, DataType::UINT32},
        {1, 1, {16, 16384, 8}, {16, 16, 8}, DataType::BF16, DataType::UINT32},
        // A long index axis over fibers that fit: the kernel's block sums, which need no scratch. On the last axis
        // (many fibers a block, and one), and along a middle axis with an inner of whole lines.
        {-1, 1, {4096, 256}, {4096, 24}, DataType::BF16, DataType::UINT64},
        {-1, 1, {128, 8192}, {128, 24}, DataType::FP32, DataType::UINT32},
        {1, 1, {16, 128, 512}, {16, 16, 512}, DataType::BF16, DataType::UINT32},
    };
    uint32_t seed = 0;
    for (const Case& test_case : cases) {
        SCOPED_TRACE("axis " + std::to_string(test_case.axis) + " " + TensorDescriptor::getElementTypeName(test_case.dtype));
        const uint64_t source_length = test_case.source_dims[test_case.normalized_axis];
        const uint64_t entries = product(test_case.indices_dims);
        const std::vector<uint64_t> index_values = testIndices(entries, source_length, ++seed);
        Tensor source = makeGpuTensor(testValues(product(test_case.source_dims), 0.5f, 1), test_case.source_dims, stream, test_case.dtype);
        Tensor indices = makeGpuUnsignedTensor(index_values, test_case.indices_dims, stream, test_case.index_dtype);
        Tensor dy = makeGpuTensor(testValues(entries, 0.25f, 5), test_case.indices_dims, stream, test_case.dtype);

        const Expression source_input = Expression::input("source", test_case.dtype, test_case.dtype);
        FusedEquation forward = FusedEquation::compile(
            Expression::outputs({{"y", source_input.takeAlongAxis(Expression::input("indices"), test_case.axis)}}).physicalOutputs(), 0);
        FusedEquation backward = forward.compileBackward({"source"}, "dy");
        StampedExecutionPlan plan = backward.stamp({{"source", source}, {"indices", indices}, {"dy", dy}}, stream);
        plan.run();
        stream.synchronize();

        ASSERT_EQ(plan.output("source_grad").getDimensions(), test_case.source_dims);
        EXPECT_EQ(plan.output("source_grad").getDataType(), test_case.dtype);
        const std::vector<float> reference = referenceSourceGradient(
            copyGpuTensorAsFloat(dy, stream), index_values, test_case.indices_dims, test_case.normalized_axis, source_length);
        expectSame(copyGpuTensorAsFloat(plan.output("source_grad"), stream),
                   copyGpuTensorAsFloat(makeGpuTensor(reference, test_case.source_dims, stream, test_case.dtype), stream));
    }
}

// The chain rule through a computed source and a scaled gather: y = 3 * (x * x).take_along_axis(indices, 1), so
// dx = 2x * take_along_axis_backward(3 dy, indices).
TEST(AutoDiffTakeAlongAxisGradient, TheChainRuleRunsThroughAComputedSource) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> source_dims = {5, 8};
    const std::vector<uint64_t> indices_dims = {5, 4};
    const std::vector<float> x_values = testValues(40, 0.5f, 2);
    const std::vector<float> dy_values = testValues(20, 0.25f, 3);
    const std::vector<uint64_t> index_values = testIndices(20, 8, 77);
    Tensor x = makeGpuTensor(x_values, source_dims, stream);
    Tensor indices = makeGpuUnsignedTensor(index_values, indices_dims, stream);
    Tensor dy = makeGpuTensor(dy_values, indices_dims, stream);

    const Expression x_input = Expression::input("x", DataType::FP32, DataType::FP32);
    FusedEquation forward = FusedEquation::compile(
        Expression::outputs({{"y", (x_input * x_input).takeAlongAxis(Expression::input("indices"), 1) * 3.0f}}).physicalOutputs(), 0);
    FusedEquation backward = forward.compileBackward({"x"}, "dy");
    StampedExecutionPlan plan = backward.stamp({{"x", x}, {"indices", indices}, {"dy", dy}}, stream);
    plan.run();
    stream.synchronize();

    std::vector<float> scaled_dy = dy_values;
    for (float& value : scaled_dy) value *= 3.0f;
    std::vector<float> expected = referenceSourceGradient(scaled_dy, index_values, indices_dims, 1, 8);
    for (uint64_t n = 0; n < expected.size(); ++n) expected[n] *= 2.0f * x_values[n];
    expectSame(copyGpuTensorAsFloat(plan.output("x_grad"), stream), expected, 1.0e-5f);
}

// TAKE_ALONG_AXIS_BACKWARD as an execution stage: an expression holding the op is planned, compiled, stamped and run, and
// its result is the CPU reference's. AutoDiff builds the op as TAKE_ALONG_AXIS's gradient
// (AutoDiffTakeAlongAxisGradientTest.cpp); to reach the stage alone, each expression here is built with a forward
// take_along_axis whose node is turned into the backward. The
// kernel alone is TakeAlongAxisBackwardKernelTest.cpp; the op's rules and planning are TakeAlongAxisBackwardOpTest.cpp.
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "test/Utilities/TensorOperations/Reduction/ReductionTestSupport.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionTestSupport;

namespace {

// outputs with its one TAKE_ALONG_AXIS node turned into TAKE_ALONG_AXIS_BACKWARD of the given source length.
PhysicalOutputs asBackward(PhysicalOutputs outputs, uint64_t source_length) {
    uint32_t found = 0;
    for (ExprNode& node : outputs.expr->nodes) {
        if (node.op == ExprOp::TAKE_ALONG_AXIS) {
            node.op = ExprOp::TAKE_ALONG_AXIS_BACKWARD;
            node.take_along_axis_source_length = source_length;
            ++found;
        }
    }
    if (found != 1) {
        throw std::runtime_error("test expected exactly one take_along_axis node");
    }
    return outputs;
}

// result[o, k, i] = the sum, in j order, of grad[o, j, i] over the j with indices[o, j, i] == k, for a gather on
// `axis` of indices_dims.
std::vector<float> referenceGradient(const std::vector<float>& grad,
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

// Indices with repeats, elements no index names, and one in ten out of range.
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

std::vector<float> testGradients(uint64_t count) {
    std::vector<float> grads(count);
    for (uint64_t n = 0; n < count; ++n) {
        grads[n] = static_cast<float>(static_cast<int>(n % 13) - 6) * 0.5f + 0.25f;
    }
    return grads;
}

uint64_t product(const std::vector<uint64_t>& dims) {
    uint64_t result = 1;
    for (const uint64_t dim : dims) result *= dim;
    return result;
}

uint64_t countNamed(const std::vector<std::string>& names, const std::string& name) {
    return static_cast<uint64_t>(std::count(names.begin(), names.end(), name));
}

void expectSame(const std::vector<float>& got, const std::vector<float>& expected) {
    ASSERT_EQ(got.size(), expected.size());
    for (uint64_t n = 0; n < expected.size(); ++n) {
        ASSERT_EQ(got[n], expected[n]) << "element " << n;
    }
}

}  // namespace

// The op alone is one stage, for a gather on the last axis, a middle axis and the first, in FP32 and BF16 with both
// index types. The result has the gradient's dtype.
TEST(TakeAlongAxisBackwardStage, RunsAsOneStageAndMatchesTheReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        std::vector<uint64_t> indices_dims;
        int64_t axis;
        uint64_t normalized_axis;
        uint64_t source_length;
        DataType grad_dtype;
        DataType index_dtype;
    };
    const std::vector<Case> cases = {
        {{6, 5}, -1, 1, 11, DataType::FP32, DataType::UINT32},
        {{4, 3, 7}, 1, 1, 6, DataType::BF16, DataType::UINT64},
        {{5, 9}, 0, 0, 4, DataType::FP16, DataType::UINT32},
        {{2, 3, 4, 5}, 2, 2, 3, DataType::FP32, DataType::UINT64},
    };
    uint32_t seed = 0;
    for (const Case& test_case : cases) {
        SCOPED_TRACE("rank " + std::to_string(test_case.indices_dims.size()) + " axis " + std::to_string(test_case.axis) + " " +
                     TensorDescriptor::getElementTypeName(test_case.grad_dtype));
        const uint64_t entries = product(test_case.indices_dims);
        const std::vector<uint64_t> index_values = testIndices(entries, test_case.source_length, ++seed);
        Tensor grad = makeGpuTensor(testGradients(entries), test_case.indices_dims, stream, test_case.grad_dtype);
        Tensor indices = makeGpuUnsignedTensor(index_values, test_case.indices_dims, stream, test_case.index_dtype);
        std::vector<uint64_t> result_dims = test_case.indices_dims;
        result_dims[test_case.normalized_axis] = test_case.source_length;

        const PhysicalOutputs outputs = asBackward(
            Expression::outputs({{"dx", Expression::input("grad").takeAlongAxis(Expression::input("indices"), test_case.axis)}})
                .physicalOutputs(),
            test_case.source_length);
        FusedEquation equation = FusedEquation::compile(outputs, 0);
        const std::unordered_map<std::string, Tensor> inputs = {{"grad", grad}, {"indices", indices}};
        EXPECT_EQ(equation.getOutputShapes(inputs).at("dx"), result_dims);

        StampedExecutionPlan plan = equation.stamp(inputs, stream);
        EXPECT_EQ(plan.stageKindNames(), std::vector<std::string>{"TakeAlongAxisBackward"});
        ASSERT_EQ(plan.output("dx").getDimensions(), result_dims);
        EXPECT_EQ(plan.output("dx").getDataType(), test_case.grad_dtype);
        plan.run();
        stream.synchronize();

        const std::vector<float> reference = referenceGradient(
            copyGpuTensorAsFloat(grad, stream), index_values, test_case.indices_dims, test_case.normalized_axis, test_case.source_length);
        expectSame(copyGpuTensorAsFloat(plan.output("dx"), stream),
                   copyGpuTensorAsFloat(makeGpuTensor(reference, result_dims, stream, test_case.grad_dtype), stream));
    }
}

// The gradient comes from a fused stage and the result goes into one: take_along_axis_backward(grad * 2, indices) + 1.
TEST(TakeAlongAxisBackwardStage, TakesAComputedGradientAndFeedsAFusedStage) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> indices_dims = {4, 3, 7};
    const std::vector<uint64_t> result_dims = {4, 6, 7};
    const std::vector<float> grad_values = testGradients(84);
    const std::vector<uint64_t> index_values = testIndices(84, 6, 31);
    Tensor grad = makeGpuTensor(grad_values, indices_dims, stream);
    Tensor indices = makeGpuUnsignedTensor(index_values, indices_dims, stream);

    const Expression grad_input = Expression::input("grad", DataType::FP32, DataType::FP32);
    const PhysicalOutputs outputs = asBackward(
        Expression::outputs({{"dx", (grad_input * 2.0f).takeAlongAxis(Expression::input("indices"), 1) + 1.0f}}).physicalOutputs(), 6);
    FusedEquation equation = FusedEquation::compile(outputs, 0);
    StampedExecutionPlan plan = equation.stamp({{"grad", grad}, {"indices", indices}}, stream);
    EXPECT_EQ(countNamed(plan.stageKindNames(), "TakeAlongAxisBackward"), 1U);
    ASSERT_EQ(plan.output("dx").getDimensions(), result_dims);
    plan.run();
    stream.synchronize();

    std::vector<float> doubled = grad_values;
    for (float& value : doubled) value *= 2.0f;
    std::vector<float> expected = referenceGradient(doubled, index_values, indices_dims, 1, 6);
    for (float& value : expected) value += 1.0f;
    expectSame(copyGpuTensorAsFloat(plan.output("dx"), stream), expected);
}

// A caller's output tensor is written in place, and a second run with new inputs in the same tensors gives the new
// result: nothing of the first run is left in an element no index names.
TEST(TakeAlongAxisBackwardStage, WritesAPreallocatedOutputAndRerunsOnNewValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> indices_dims = {8, 4};
    const std::vector<uint64_t> result_dims = {8, 9};
    std::vector<uint64_t> index_values = testIndices(32, 9, 5);
    Tensor grad = makeGpuTensor(testGradients(32), indices_dims, stream);
    Tensor indices = makeGpuUnsignedTensor(index_values, indices_dims, stream);
    Tensor result = makeGpuTensor(std::vector<float>(72, 3.0f), result_dims, stream);

    const PhysicalOutputs outputs = asBackward(
        Expression::outputs({{"dx", Expression::input("grad").takeAlongAxis(Expression::input("indices"), 1)}}).physicalOutputs(), 9);
    FusedEquation equation = FusedEquation::compile(outputs, 0);
    StampedExecutionPlan plan = equation.stamp({{"grad", grad}, {"indices", indices}}, stream, {}, {{"dx", result}});
    EXPECT_EQ(plan.output("dx").getMemPtr<void>(), result.getMemPtr<void>());
    plan.run();
    stream.synchronize();
    expectSame(copyGpuTensorAsFloat(result, stream), referenceGradient(testGradients(32), index_values, indices_dims, 1, 9));

    index_values = testIndices(32, 9, 6);
    overwriteGpuUnsignedTensor(indices, index_values, stream);
    plan.run();
    stream.synchronize();
    expectSame(copyGpuTensorAsFloat(result, stream), referenceGradient(testGradients(32), index_values, indices_dims, 1, 9));
}

// A gradient that is not in the indices' dims is refused when the stage's output dims are resolved.
TEST(TakeAlongAxisBackwardStage, RefusesAGradientNotInTheIndicesDims) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor grad = makeGpuTensor(testGradients(24), {8, 3}, stream);
    Tensor indices = makeGpuUnsignedTensor(testIndices(32, 9, 5), {8, 4}, stream);
    const PhysicalOutputs outputs = asBackward(
        Expression::outputs({{"dx", Expression::input("grad").takeAlongAxis(Expression::input("indices"), 1)}}).physicalOutputs(), 9);
    FusedEquation equation = FusedEquation::compile(outputs, 0);
    EXPECT_THROW((void)equation.stamp({{"grad", grad}, {"indices", indices}}, stream), std::runtime_error);
}

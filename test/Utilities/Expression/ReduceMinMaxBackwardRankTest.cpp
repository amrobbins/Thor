#include "Utilities/Expression/ReduceMinMaxBackwardKernel.h"
#include "Utilities/TensorOperations/Reduction/SegmentedReducer.h"
#include "test/Utilities/TensorOperations/Reduction/ReductionTestSupport.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionTestSupport;

TEST(ExpressionReduction, ReduceMinMaxBackwardSupportsRankBeyondEight) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<uint64_t> dimensions{2, 1, 2, 1, 2, 1, 2, 1, 2};
    Tensor grad_output = makeGpuTensor({3.0f, 5.0f}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, stream);
    Tensor indices = makeGpuUnsignedTensor({15U, 15U}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, stream);
    Tensor grad_input = makeGpuTensor(std::vector<float>(32, 0.0f), dimensions, stream);

    const ReduceMinMaxBackwardScatterPlan plan = prepareReduceMinMaxBackwardScatter(
        dimensions, {0, 2, 4, 6}, {}, grad_input.getPlacement(), stream);
    EXPECT_EQ(plan.input_rank, 9U);
    EXPECT_EQ(plan.reduction_rank, 4U);
    EXPECT_EQ(plan.output_numel, 2U);

    launchReduceMinMaxBackwardScatter(grad_output.getMemPtr(),
                                      static_cast<const uint32_t*>(indices.getMemPtr()),
                                      grad_input.getMemPtr(),
                                      plan,
                                      DataType::FP32,
                                      DataType::FP32,
                                      stream.getStream());
    stream.synchronize();

    std::vector<float> expected(32, 0.0f);
    expected[30] = 3.0f;
    expected[31] = 5.0f;
    expectFloatVectorNear(copyGpuTensorAsFloat(grad_input, stream), expected);
}

// More outputs than the launch's 4096 blocks of 256 threads cover in one pass: every output's gradient reaches its
// winner, past output 2^20 too (the scatter grid-strides).
TEST(ExpressionReduction, ReduceMinMaxBackwardScattersPastTheGridsFirstPass) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t rows = (1ULL << 21) + 37;
    constexpr uint64_t width = 3;
    std::vector<float> grads(rows);
    std::vector<uint64_t> winners(rows);
    for (uint64_t r = 0; r < rows; ++r) {
        grads[r] = static_cast<float>(r % 1021 + 1);
        winners[r] = (r * 7) % width;
    }
    Tensor grad_output = makeGpuTensor(grads, {rows, 1}, stream);
    Tensor indices = makeGpuUnsignedTensor(winners, {rows, 1}, stream);
    Tensor grad_input = makeGpuTensor(std::vector<float>(rows * width, 0.0f), {rows, width}, stream);

    const ReduceMinMaxBackwardScatterPlan plan =
        prepareReduceMinMaxBackwardScatter({rows, width}, {1}, {}, grad_input.getPlacement(), stream);
    EXPECT_EQ(plan.output_numel, rows);
    launchReduceMinMaxBackwardScatter(grad_output.getMemPtr(),
                                      static_cast<const uint32_t*>(indices.getMemPtr()),
                                      grad_input.getMemPtr(),
                                      plan,
                                      DataType::FP32,
                                      DataType::FP32,
                                      stream.getStream());
    stream.synchronize();

    const std::vector<float> got = copyGpuTensorAsFloat(grad_input, stream);
    uint64_t wrong = 0;
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < width; ++c) {
            const float expected = c == winners[r] ? grads[r] : 0.0f;
            if (got[r * width + c] != expected && wrong++ < 8)
                ADD_FAILURE() << "row " << r << " column " << c << ": got " << got[r * width + c] << ", expected " << expected;
        }
    }
    EXPECT_EQ(wrong, 0U);
}

namespace {

struct FusedCase {
    std::vector<uint64_t> dimensions;
    std::vector<uint64_t> axes;
    bool single_run;
};

uint64_t product(const std::vector<uint64_t>& values) {
    uint64_t result = 1;
    for (const uint64_t value : values) result *= value;
    return result;
}

}  // namespace

// The one-pass gradient equals zeroing then scattering, for every layout of one reduced run (trailing, leading, middle,
// several adjacent axes, axes of extent 1 between), element counts that leave a tail packet, and every gradient type.
// Reduced axes in two runs are not fused.
TEST(ExpressionReduction, ReduceMinMaxBackwardOnePassMatchesZeroThenScatter) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<FusedCase> cases = {
        {{37, 5}, {1}, true},          // [outer, K]
        {{5, 37}, {0}, true},          // [K, inner]
        {{7, 5, 11}, {1}, true},       // [outer, K, inner]
        {{3, 4, 5, 7}, {1, 2}, true},  // two adjacent reduced axes
        {{3, 1, 5, 1, 7}, {2, 3}, true},
        {{6, 1, 9}, {0, 2}, true},     // an axis of extent 1 between two reduced axes
        {{1001}, {0}, true},           // one output
        {{13, 3}, {0, 1}, true},       // every axis
        {{4, 5, 6}, {0, 2}, false},    // two runs
        {{2, 3, 4, 5}, {1, 3}, false},
    };
    for (const FusedCase& test_case : cases) {
        std::vector<uint64_t> output_dimensions = test_case.dimensions;
        for (const uint64_t axis : test_case.axes) output_dimensions[axis] = 1;
        const uint64_t input_numel = product(test_case.dimensions);
        const uint64_t output_numel = product(output_dimensions);
        const uint64_t reduction_size = input_numel / output_numel;

        std::vector<float> grads(output_numel);
        std::vector<uint64_t> winners(output_numel);
        for (uint64_t i = 0; i < output_numel; ++i) {
            grads[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.5f + 0.25f;  // never 0, in any type
            winners[i] = (i * 2654435761ULL + 3) % reduction_size;
        }
        Tensor indices = makeGpuUnsignedTensor(winners, output_dimensions, stream);

        for (const DataType grad_dtype : {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
            for (const DataType output_dtype : {DataType::FP32, DataType::FP16, DataType::FP8_E5M2}) {
                SCOPED_TRACE("dims[0]=" + std::to_string(test_case.dimensions[0]) + " rank=" +
                             std::to_string(test_case.dimensions.size()) + " axes=" + std::to_string(test_case.axes.size()) + " " +
                             TensorDescriptor::getElementTypeName(grad_dtype) + " to " +
                             TensorDescriptor::getElementTypeName(output_dtype));
                Tensor grad_output = makeGpuTensor(grads, output_dimensions, stream, grad_dtype);
                // Poison where the one pass writes; zeros where the scatter does (its caller zeroes).
                Tensor fused = makeGpuTensor(std::vector<float>(input_numel, 3.0f), test_case.dimensions, stream, output_dtype);
                Tensor scattered = makeGpuTensor(std::vector<float>(input_numel, 0.0f), test_case.dimensions, stream, output_dtype);

                const ReduceMinMaxBackwardScatterPlan plan =
                    prepareReduceMinMaxBackwardScatter(test_case.dimensions, test_case.axes, {}, fused.getPlacement(), stream);
                EXPECT_EQ(plan.input_numel, input_numel);
                EXPECT_EQ(plan.output_numel, output_numel);
                EXPECT_EQ(plan.reduction_size, reduction_size);
                ASSERT_EQ(reduceMinMaxBackwardCanFuse(plan, fused.getMemPtr()), test_case.single_run);

                launchReduceMinMaxBackwardScatter(grad_output.getMemPtr(),
                                                  static_cast<const uint32_t*>(indices.getMemPtr()),
                                                  scattered.getMemPtr(),
                                                  plan,
                                                  grad_dtype,
                                                  output_dtype,
                                                  stream.getStream());
                if (!test_case.single_run) {
                    EXPECT_THROW(launchReduceMinMaxBackwardFused(grad_output.getMemPtr(),
                                                                 static_cast<const uint32_t*>(indices.getMemPtr()),
                                                                 fused.getMemPtr(),
                                                                 plan,
                                                                 grad_dtype,
                                                                 output_dtype,
                                                                 stream.getStream()),
                                 std::runtime_error);
                    stream.synchronize();
                    continue;
                }
                launchReduceMinMaxBackwardFused(grad_output.getMemPtr(),
                                                static_cast<const uint32_t*>(indices.getMemPtr()),
                                                fused.getMemPtr(),
                                                plan,
                                                grad_dtype,
                                                output_dtype,
                                                stream.getStream());
                stream.synchronize();
                const std::vector<float> expected = copyGpuTensorAsFloat(scattered, stream);
                const std::vector<float> got = copyGpuTensorAsFloat(fused, stream);
                ASSERT_EQ(got.size(), expected.size());
                uint64_t nonzero = 0;
                for (uint64_t i = 0; i < input_numel; ++i) {
                    ASSERT_EQ(got[i], expected[i]) << "element " << i;
                    nonzero += expected[i] != 0.0f;
                }
                EXPECT_EQ(nonzero, output_numel);
            }
        }
    }
}

// A gradient that does not start on a 16-byte boundary is not fused (the pass stores 16-byte packets).
TEST(ExpressionReduction, ReduceMinMaxBackwardOnePassNeedsA16ByteBoundary) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor grad_input = makeGpuTensor(std::vector<float>(40, 0.0f), {8, 5}, stream);
    const ReduceMinMaxBackwardScatterPlan plan = prepareReduceMinMaxBackwardScatter({8, 5}, {1}, {}, grad_input.getPlacement(), stream);
    EXPECT_TRUE(reduceMinMaxBackwardCanFuse(plan, grad_input.getMemPtr()));
    EXPECT_FALSE(reduceMinMaxBackwardCanFuse(plan, grad_input.getMemPtr<float>() + 1));
}

// More elements than one grid pass of the old scatter covered, through the one-pass kernel: 2^21 + 37 rows of 3.
TEST(ExpressionReduction, ReduceMinMaxBackwardOnePassCoversALargeGradient) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t rows = (1ULL << 21) + 37;
    constexpr uint64_t width = 3;
    std::vector<float> grads(rows);
    std::vector<uint64_t> winners(rows);
    for (uint64_t r = 0; r < rows; ++r) {
        grads[r] = static_cast<float>(r % 1021 + 1);
        winners[r] = (r * 7) % width;
    }
    Tensor grad_output = makeGpuTensor(grads, {rows, 1}, stream);
    Tensor indices = makeGpuUnsignedTensor(winners, {rows, 1}, stream);
    Tensor grad_input = makeGpuTensor(std::vector<float>(rows * width, -1.0f), {rows, width}, stream);
    const ReduceMinMaxBackwardScatterPlan plan =
        prepareReduceMinMaxBackwardScatter({rows, width}, {1}, {}, grad_input.getPlacement(), stream);
    launchReduceMinMaxBackwardFused(grad_output.getMemPtr(),
                                    static_cast<const uint32_t*>(indices.getMemPtr()),
                                    grad_input.getMemPtr(),
                                    plan,
                                    DataType::FP32,
                                    DataType::FP32,
                                    stream.getStream());
    stream.synchronize();
    const std::vector<float> got = copyGpuTensorAsFloat(grad_input, stream);
    uint64_t wrong = 0;
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < width; ++c) {
            const float expected = c == winners[r] ? grads[r] : 0.0f;
            if (got[r * width + c] != expected && wrong++ < 8)
                ADD_FAILURE() << "row " << r << " column " << c << ": got " << got[r * width + c] << ", expected " << expected;
        }
    }
    EXPECT_EQ(wrong, 0U);
}

namespace {

// Segment lengths with empty segments, one-row segments, long ones and a run of empty segments longer than the
// one-pass kernel's linear step.
std::vector<uint64_t> raggedTestOffsets(uint64_t segments, uint32_t seed) {
    std::vector<uint64_t> offsets{0};
    for (uint64_t b = 0; b < segments; ++b) {
        const uint32_t mixed = static_cast<uint32_t>((b + 1) * 2654435761U + seed * 40503U);
        uint64_t length = 0;
        if (b >= segments / 2 && b < segments / 2 + 9) {
            length = 0;
        } else if (mixed % 7 == 0) {
            length = 0;
        } else if (mixed % 7 == 1) {
            length = 1;
        } else {
            length = 1 + (mixed >> 8) % 23;
        }
        offsets.push_back(offsets.back() + length);
    }
    return offsets;
}

}  // namespace

// The forward's values from SegmentedArgReducer's winners equal SegmentedReducer min / max bit for bit (empty segments
// included), for every input and output type the gather takes and for scalar and vector values. The data has no zeros
// (the -0 / +0 tie is where the two may differ) and no NaN.
TEST(ExpressionReduction, SegmentedMinMaxValuesFromWinnersMatchTheValueReduction) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const uint64_t d : {1ULL, 3ULL, 8ULL, 20ULL}) {
        const uint64_t segments = 41;
        const std::vector<uint64_t> offsets_host = raggedTestOffsets(segments, static_cast<uint32_t>(d));
        const uint64_t rows = offsets_host.back() + 5;  // reserved capacity past offsets[B]
        std::vector<float> values(rows * d);
        for (uint64_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(static_cast<int>((i * 37) % 29) - 14) * 0.5f + 0.25f;
        }
        Tensor offsets = makeGpuUnsignedTensor(offsets_host, {segments + 1}, stream, DataType::UINT32);
        const std::vector<uint64_t> input_dims = d == 1 ? std::vector<uint64_t>{rows} : std::vector<uint64_t>{rows, d};
        for (const DataType input_dtype :
             {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
            Tensor input = makeGpuTensor(values, input_dims, stream, input_dtype);
            for (const DataType output_dtype : {input_dtype, DataType::FP32}) {
                for (const bool minimum : {true, false}) {
                    SCOPED_TRACE("D=" + std::to_string(d) + " " + TensorDescriptor::getElementTypeName(input_dtype) + " to " +
                                 TensorDescriptor::getElementTypeName(output_dtype) + (minimum ? " min" : " max"));
                    ASSERT_TRUE(segmentedMinMaxWinnerValuesSupported(input_dtype, output_dtype));
                    std::shared_ptr<StampedSegmentedReducer> value_reduction =
                        SegmentedReducer(minimum ? ReductionOp::Min : ReductionOp::Max, output_dtype).stamp(input, offsets, stream);
                    std::shared_ptr<StampedSegmentedArgReducer> arg_reduction =
                        SegmentedArgReducer(minimum ? ArgReductionOp::ArgMin : ArgReductionOp::ArgMax, DataType::UINT32)
                            .stamp(input, offsets, stream);
                    const Tensor expected_output = value_reduction->getOutputTensor();
                    Tensor gathered = makeGpuTensor(std::vector<float>(expected_output.getTotalNumElements(), 3.0f),
                                                    expected_output.getDimensions(),
                                                    stream,
                                                    output_dtype);
                    value_reduction->run();
                    arg_reduction->run();
                    const Tensor indices = arg_reduction->getIndexOutputTensor();
                    launchSegmentedMinMaxWinnerValues(input.getMemPtr(),
                                                      input_dtype,
                                                      indices.getMemPtr(),
                                                      indices.getDataType(),
                                                      gathered.getMemPtr(),
                                                      output_dtype,
                                                      gathered.getTotalNumElements(),
                                                      minimum,
                                                      stream.getStream());
                    stream.synchronize();
                    const std::vector<float> expected = copyGpuTensorAsFloat(expected_output, stream);
                    const std::vector<float> got = copyGpuTensorAsFloat(gathered, stream);
                    ASSERT_EQ(got.size(), expected.size());
                    for (size_t i = 0; i < got.size(); ++i) {
                        ASSERT_EQ(got[i], expected[i]) << "output " << i;
                    }
                }
            }
        }
    }
}

// The segmented one-pass gradient equals zeroing the active prefix then scattering, element for element, with the
// reserved capacity past offsets[B] untouched, for every gradient, index and offset type and scalar and vector values.
TEST(ExpressionReduction, SegmentedReduceMinMaxBackwardOnePassMatchesZeroThenScatter) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    // What the capacity holds before the launches. No gradient can round to it: they are at most 2.75 in magnitude, which
    // the narrowest format, E5M2, rounds to 3 (a tie, to even), so 3 would count written elements as untouched.
    constexpr float kUntouched = 7.0f;
    for (const uint64_t d : {1ULL, 2ULL, 3ULL, 8ULL, 17ULL}) {
        const uint64_t segments = 53;
        const std::vector<uint64_t> offsets_host = raggedTestOffsets(segments, static_cast<uint32_t>(7 * d));
        const uint64_t capacity_rows = offsets_host.back() + 9;
        std::vector<float> grads(segments * d);
        std::vector<uint64_t> winners(segments * d);
        for (uint64_t b = 0; b < segments; ++b) {
            const uint64_t length = offsets_host[b + 1] - offsets_host[b];
            for (uint64_t c = 0; c < d; ++c) {
                const uint64_t i = b * d + c;
                grads[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.5f + 0.25f;  // never 0
                winners[i] = length == 0 ? std::numeric_limits<uint64_t>::max()
                                         : (offsets_host[b] + (i * 7 + 3) % length) * d + c;
            }
        }
        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            std::vector<uint64_t> winners_typed = winners;
            if (index_dtype == DataType::UINT32) {
                for (uint64_t& w : winners_typed) {
                    if (w == std::numeric_limits<uint64_t>::max()) w = std::numeric_limits<uint32_t>::max();
                }
            }
            Tensor indices = makeGpuUnsignedTensor(winners_typed, {segments, d}, stream, index_dtype);
            for (const DataType offset_dtype : {DataType::UINT32, DataType::UINT64}) {
                Tensor offsets = makeGpuUnsignedTensor(offsets_host, {segments + 1}, stream, offset_dtype);
                for (const DataType grad_dtype :
                     {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                    SCOPED_TRACE("D=" + std::to_string(d) + " " + TensorDescriptor::getElementTypeName(grad_dtype) + " " +
                                 TensorDescriptor::getElementTypeName(index_dtype) + " indices, " +
                                 TensorDescriptor::getElementTypeName(offset_dtype) + " offsets");
                    Tensor grad_output = makeGpuTensor(grads, {segments, d}, stream, grad_dtype);
                    Tensor fused = makeGpuTensor(std::vector<float>(capacity_rows * d, kUntouched), {capacity_rows, d}, stream, grad_dtype);
                    Tensor scattered =
                        makeGpuTensor(std::vector<float>(capacity_rows * d, kUntouched), {capacity_rows, d}, stream, grad_dtype);
                    ASSERT_TRUE(segmentedReduceMinMaxBackwardCanFuse(fused.getMemPtr(), grad_dtype));

                    launchSegmentedReduceMinMaxBackwardActivePrefixZero(offsets.getMemPtr(), offset_dtype, segments,
                                                                        scattered.getMemPtr(), scattered.getTotalNumElements(),
                                                                        d, grad_dtype, stream.getStream());
                    launchSegmentedReduceMinMaxBackwardScatter(grad_output.getMemPtr(), indices.getMemPtr(), index_dtype,
                                                               scattered.getMemPtr(), grad_output.getTotalNumElements(),
                                                               scattered.getTotalNumElements(), grad_dtype, grad_dtype,
                                                               stream.getStream());
                    launchSegmentedReduceMinMaxBackwardFused(grad_output.getMemPtr(), indices.getMemPtr(), index_dtype,
                                                             offsets.getMemPtr(), offset_dtype, segments, fused.getMemPtr(),
                                                             capacity_rows, d, grad_dtype, stream.getStream());
                    stream.synchronize();
                    const std::vector<float> expected = copyGpuTensorAsFloat(scattered, stream);
                    const std::vector<float> got = copyGpuTensorAsFloat(fused, stream);
                    ASSERT_EQ(got.size(), expected.size());
                    uint64_t untouched = 0;
                    for (uint64_t i = 0; i < got.size(); ++i) {
                        ASSERT_EQ(got[i], expected[i]) << "element " << i;
                        untouched += expected[i] == kUntouched;
                    }
                    EXPECT_EQ(untouched, (capacity_rows - offsets_host.back()) * d) << "the reserved capacity past offsets[B]";
                }
            }
        }
    }
}

// A segmented gradient off a 16-byte boundary, or of a non-float type, is not fused.
TEST(ExpressionReduction, SegmentedReduceMinMaxBackwardOnePassNeedsA16ByteBoundary) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor grad_input = makeGpuTensor(std::vector<float>(40, 0.0f), {8, 5}, stream);
    EXPECT_TRUE(segmentedReduceMinMaxBackwardCanFuse(grad_input.getMemPtr(), DataType::FP32));
    EXPECT_FALSE(segmentedReduceMinMaxBackwardCanFuse(grad_input.getMemPtr<float>() + 1, DataType::FP32));
    EXPECT_FALSE(segmentedReduceMinMaxBackwardCanFuse(grad_input.getMemPtr(), DataType::INT32));
}

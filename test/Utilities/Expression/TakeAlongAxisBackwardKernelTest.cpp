// launchTakeAlongAxisBackward (TakeAlongAxisBackwardKernel.h): TAKE_ALONG_AXIS's gradient with respect to its input,
// against a CPU reference. grad_source[o, k, i] is the sum, in j order, of grad[o, j, i] over the j whose index is k.
// Its two paths (Compare for short index axes, FiberWalk for long ones) are held to the same bits.
#include "Utilities/Expression/TakeAlongAxisBackwardKernel.h"
#include "test/Utilities/TensorOperations/Reduction/ReductionTestSupport.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionTestSupport;

namespace {

struct GatherCase {
    std::vector<uint64_t> indices_dims;
    uint64_t axis;
    uint64_t source_length;
};

std::vector<uint64_t> resultDims(const GatherCase& gather) {
    std::vector<uint64_t> dims = gather.indices_dims;
    dims[gather.axis] = gather.source_length;
    return dims;
}

// The reference: in (o, j, i) order, so each destination's sum is in j order, in FP32 from +0.
std::vector<float> referenceGradient(const std::vector<float>& grad,
                                     const std::vector<uint64_t>& indices,
                                     const TakeAlongAxisBackwardGeometry& geometry) {
    std::vector<float> result(geometry.output_numel, 0.0f);
    for (uint64_t o = 0; o < geometry.outer; ++o) {
        for (uint64_t j = 0; j < geometry.index_count; ++j) {
            for (uint64_t i = 0; i < geometry.inner; ++i) {
                const uint64_t entry = (o * geometry.index_count + j) * geometry.inner + i;
                if (indices[entry] < geometry.source_length) {
                    result[(o * geometry.source_length + indices[entry]) * geometry.inner + i] += grad[entry];
                }
            }
        }
    }
    return result;
}

// Indices with repeats within a fiber, elements no index names, and indices that are out of range: just past the end,
// the type's largest value and, for UINT64, a value whose low 32 bits are in range.
std::vector<uint64_t> testIndices(uint64_t count, uint64_t source_length, DataType index_dtype, uint32_t seed) {
    std::vector<uint64_t> indices(count);
    for (uint64_t n = 0; n < count; ++n) {
        uint64_t mixed = (n + 1) * 0x9E3779B97F4A7C15ULL + seed;
        mixed = (mixed ^ (mixed >> 31)) * 0xBF58476D1CE4E5B9ULL;
        mixed ^= mixed >> 29;
        const uint64_t in_range = (mixed >> 8) % source_length;
        switch (mixed % 10) {
            case 0:
                indices[n] = source_length;
                break;
            case 1:
                indices[n] = index_dtype == DataType::UINT64 ? std::numeric_limits<uint64_t>::max()
                                                             : std::numeric_limits<uint32_t>::max();
                break;
            case 2:
                indices[n] = index_dtype == DataType::UINT64 ? (uint64_t{1} << 32) + in_range : in_range;
                break;
            default:
                indices[n] = in_range;
                break;
        }
    }
    return indices;
}

std::vector<float> testGradients(uint64_t count) {
    std::vector<float> grads(count);
    for (uint64_t n = 0; n < count; ++n) {
        grads[n] = static_cast<float>(static_cast<int>(n % 13) - 6) * 0.5f + 0.25f;  // never 0, in any type
    }
    return grads;
}

const std::vector<GatherCase>& gatherCases() {
    static const std::vector<GatherCase> cases = {
        {{37, 5}, 1, 11},       // a last-axis gather: inner 1, elements no index names
        {{37, 5}, 1, 3},        // fewer source elements than indices: every fiber repeats
        {{5, 37}, 0, 4},        // the leading axis: one fiber, inner 37
        {{7, 5, 11}, 1, 6},     // [outer, J, inner]
        {{3, 4, 5, 7}, 2, 9},   // outer of two axes
        {{3, 4, 5, 2}, 2, 9},   // inner shorter than a thread's packet
        {{1001}, 0, 17},        // rank 1
        {{13, 3}, 1, 1},        // a source axis of length 1
        {{2, 1, 3}, 1, 50},     // one index a fiber, as a min/max winner
    };
    return cases;
}

std::string describe(const GatherCase& gather, DataType grad_dtype, DataType result_dtype, DataType index_dtype) {
    std::string text = "indices [";
    for (size_t d = 0; d < gather.indices_dims.size(); ++d) {
        text += (d == 0 ? "" : ", ") + std::to_string(gather.indices_dims[d]);
    }
    return text + "] axis " + std::to_string(gather.axis) + " source length " + std::to_string(gather.source_length) + ", " +
           TensorDescriptor::getElementTypeName(grad_dtype) + " to " + TensorDescriptor::getElementTypeName(result_dtype) + ", " +
           TensorDescriptor::getElementTypeName(index_dtype) + " indices";
}

// Gradients that make a narrow result's repeated elements hard: exact zeros of both signs, pairs that cancel, values
// that round to zero in the narrower types, and ordinary ones.
std::vector<float> awkwardGradients(uint64_t count, uint32_t seed) {
    static const float values[] = {0.0f,   -0.0f,    1.5f,      -1.5f,      1.5f,    -1.5f,    0.25f,
                                   -0.25f, 1.0e-30f, -1.0e-30f, 1.0e-3f,    -1.0e-3f, 3.0f,    -7.0f};
    std::vector<float> grads(count);
    for (uint64_t n = 0; n < count; ++n) {
        uint64_t mixed = (n + 7) * 0xD6E8FEB86659FD93ULL + seed;
        mixed ^= mixed >> 32;
        grads[n] = values[mixed % (sizeof(values) / sizeof(values[0]))];
    }
    return grads;
}

// Indices that repeat heavily: a few elements of each fiber take every entry, so sums cancel and elements are named
// many times.
std::vector<uint64_t> crowdedIndices(uint64_t count, uint64_t source_length, uint32_t seed) {
    std::vector<uint64_t> indices(count);
    for (uint64_t n = 0; n < count; ++n) {
        uint64_t mixed = (n + 3) * 0x9E3779B97F4A7C15ULL + seed;
        mixed ^= mixed >> 29;
        indices[n] = mixed % (1 + source_length / 4);
    }
    return indices;
}

// Equal to the bit: the same values and the same signs of zero.
void expectSameBits(const std::vector<float>& got, const std::vector<float>& expected) {
    ASSERT_EQ(got.size(), expected.size());
    for (uint64_t n = 0; n < expected.size(); ++n) {
        ASSERT_EQ(std::memcmp(&got[n], &expected[n], sizeof(float)), 0)
            << "element " << n << ": got " << got[n] << ", expected " << expected[n];
    }
}

// The scratch a launch of these arguments needs where it is asked (inside a forced-path scope, if there is one).
std::optional<Tensor> scratchFor(const TakeAlongAxisBackwardGeometry& geometry, DataType result_dtype, Stream& stream) {
    const uint64_t words = takeAlongAxisBackwardScratchBytes(geometry, result_dtype) / sizeof(float);
    if (words == 0) {
        return std::nullopt;
    }
    return makeGpuTensor(std::vector<float>(words, 7.0f), {words}, stream);
}

void* pointerOf(std::optional<Tensor>& scratch) { return scratch.has_value() ? scratch->getMemPtr() : nullptr; }

// One launch on a forced path, the result read back as FP32.
std::vector<float> gradientOnPath(TakeAlongAxisBackwardPath path,
                                  const Tensor& grad,
                                  const Tensor& indices,
                                  const std::vector<uint64_t>& result_dims,
                                  DataType result_dtype,
                                  const TakeAlongAxisBackwardGeometry& geometry,
                                  Stream& stream) {
    Tensor result = makeGpuTensor(std::vector<float>(geometry.output_numel, 3.0f), result_dims, stream, result_dtype);
    {
        const detail::ScopedTakeAlongAxisBackwardPath forced(path);
        std::optional<Tensor> scratch = scratchFor(geometry, result_dtype, stream);
        launchTakeAlongAxisBackward(grad.getMemPtr(),
                                    grad.getDataType(),
                                    indices.getMemPtr(),
                                    indices.getDataType(),
                                    result.getMemPtr(),
                                    result_dtype,
                                    geometry,
                                    pointerOf(scratch),
                                    stream.getStream());
        stream.synchronize();
    }
    stream.synchronize();
    return copyGpuTensorAsFloat(result, stream);
}

// The reference converted to the result's storage type, read back as FP32.
std::vector<float> asStored(const std::vector<float>& values, const std::vector<uint64_t>& dims, DataType dtype, Stream& stream) {
    return copyGpuTensorAsFloat(makeGpuTensor(values, dims, stream, dtype), stream);
}

}  // namespace

TEST(TakeAlongAxisBackwardKernel, GeometryFoldsTheAxesAroundTheGatherAxis) {
    const TakeAlongAxisBackwardGeometry middle = takeAlongAxisBackwardGeometry({3, 4, 5, 7}, 2, 9);
    EXPECT_EQ(middle.outer, 12U);
    EXPECT_EQ(middle.index_count, 5U);
    EXPECT_EQ(middle.source_length, 9U);
    EXPECT_EQ(middle.inner, 7U);
    EXPECT_EQ(middle.output_numel, 12U * 9U * 7U);

    const TakeAlongAxisBackwardGeometry last = takeAlongAxisBackwardGeometry({37, 5}, 1, 11);
    EXPECT_EQ(last.outer, 37U);
    EXPECT_EQ(last.inner, 1U);
    const TakeAlongAxisBackwardGeometry rank1 = takeAlongAxisBackwardGeometry({1001}, 0, 17);
    EXPECT_EQ(rank1.outer, 1U);
    EXPECT_EQ(rank1.inner, 1U);
    EXPECT_EQ(rank1.output_numel, 17U);

    EXPECT_THROW((void)takeAlongAxisBackwardGeometry({3, 4}, 2, 5), std::runtime_error);
    EXPECT_THROW((void)takeAlongAxisBackwardGeometry({3, 4}, std::numeric_limits<uint64_t>::max(), 5), std::runtime_error);
    EXPECT_THROW((void)takeAlongAxisBackwardGeometry({3, 4}, 1, 0), std::runtime_error);
    EXPECT_THROW((void)takeAlongAxisBackwardGeometry({3, 0}, 0, 5), std::runtime_error);
    EXPECT_THROW((void)takeAlongAxisBackwardGeometry({uint64_t{1} << 40, 2}, 1, uint64_t{1} << 40), std::runtime_error);
}

// Refused before anything is launched: no device needed.
TEST(TakeAlongAxisBackwardKernel, RefusesOtherDtypesAndAGeometryItDidNotMake) {
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry({4, 3}, 1, 5);
    const auto launch = [&](DataType grad_dtype, DataType index_dtype, DataType result_dtype, const TakeAlongAxisBackwardGeometry& g) {
        launchTakeAlongAxisBackward(nullptr, grad_dtype, nullptr, index_dtype, nullptr, result_dtype, g, nullptr, nullptr);
    };
    EXPECT_THROW(launch(DataType::FP32, DataType::INT32, DataType::FP32, geometry), std::runtime_error);
    EXPECT_THROW(launch(DataType::FP32, DataType::UINT16, DataType::FP32, geometry), std::runtime_error);
    EXPECT_THROW(launch(DataType::UINT32, DataType::UINT32, DataType::FP32, geometry), std::runtime_error);
    EXPECT_THROW(launch(DataType::FP32, DataType::UINT32, DataType::INT32, geometry), std::runtime_error);

    EXPECT_THROW(launch(DataType::FP32, DataType::UINT32, DataType::FP32, TakeAlongAxisBackwardGeometry{}), std::runtime_error);
    TakeAlongAxisBackwardGeometry edited = geometry;
    edited.output_numel += 1;
    EXPECT_THROW(launch(DataType::FP32, DataType::UINT32, DataType::FP32, edited), std::runtime_error);
}

// Every layout (last axis, leading axis, middle, an inner shorter than a packet, rank 1), element counts that leave a
// tail packet, every gradient type into FP32 / BF16 / FP8 results (4, 8 and 16 elements a thread), both index types.
// The result starts poisoned: every element is written, the ones no index names as zero.
TEST(TakeAlongAxisBackwardKernel, MatchesTheReferenceForEveryLayoutAndType) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    uint32_t seed = 0;
    for (const GatherCase& gather : gatherCases()) {
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = geometry.outer * geometry.index_count * geometry.inner;
        const std::vector<uint64_t> result_dims = resultDims(gather);

        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            const std::vector<uint64_t> index_values = testIndices(entries, gather.source_length, index_dtype, ++seed);
            Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);

            for (const DataType grad_dtype : {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                Tensor grad = makeGpuTensor(testGradients(entries), gather.indices_dims, stream, grad_dtype);
                const std::vector<float> reference = referenceGradient(copyGpuTensorAsFloat(grad, stream), index_values, geometry);

                for (const DataType result_dtype : {DataType::FP32, DataType::BF16, DataType::FP8_E4M3}) {
                    SCOPED_TRACE(describe(gather, grad_dtype, result_dtype, index_dtype));
                    Tensor result = makeGpuTensor(std::vector<float>(geometry.output_numel, 3.0f), result_dims, stream, result_dtype);
                    launchTakeAlongAxisBackward(grad.getMemPtr(),
                                                grad_dtype,
                                                indices.getMemPtr(),
                                                index_dtype,
                                                result.getMemPtr(),
                                                result_dtype,
                                                geometry,
                                                nullptr,
                                                stream.getStream());
                    stream.synchronize();

                    const std::vector<float> expected = asStored(reference, result_dims, result_dtype, stream);
                    const std::vector<float> got = copyGpuTensorAsFloat(result, stream);
                    ASSERT_EQ(got.size(), expected.size());
                    uint64_t nonzero = 0;
                    for (uint64_t n = 0; n < geometry.output_numel; ++n) {
                        ASSERT_EQ(got[n], expected[n]) << "element " << n;
                        nonzero += expected[n] != 0.0f;
                    }
                    EXPECT_GT(nonzero, 0U);
                }
            }
        }
    }
}

// Repeated indices add in j order, in FP32: (1e8 + 1) - 1e8 is 0 there, and (1e8 - 1e8) + 1 is 1.
TEST(TakeAlongAxisBackwardKernel, RepeatedIndicesAddInIndexOrder) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry({2, 3}, 1, 2);
    Tensor grad = makeGpuTensor({1.0e8f, 1.0f, -1.0e8f, 1.0e8f, -1.0e8f, 1.0f}, {2, 3}, stream);
    Tensor indices = makeGpuUnsignedTensor({1, 1, 1, 0, 0, 0}, {2, 3}, stream);
    Tensor result = makeGpuTensor(std::vector<float>(4, 3.0f), {2, 2}, stream);
    for (int run = 0; run < 3; ++run) {
        launchTakeAlongAxisBackward(grad.getMemPtr(),
                                    DataType::FP32,
                                    indices.getMemPtr(),
                                    DataType::UINT32,
                                    result.getMemPtr(),
                                    DataType::FP32,
                                    geometry,
                                    nullptr,
                                    stream.getStream());
        stream.synchronize();
        expectFloatVectorNear(copyGpuTensorAsFloat(result, stream), {0.0f, 0.0f, 1.0f, 0.0f});
    }
}

// A result that does not start on a 16-byte boundary is stored an element at a time: the same values, and nothing
// either side of it is written.
TEST(TakeAlongAxisBackwardKernel, AResultOffA16ByteBoundaryGetsTheSameValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const GatherCase gather{{8, 3}, 1, 6};
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
    const std::vector<uint64_t> index_values = testIndices(24, 6, DataType::UINT32, 7);
    Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream);

    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP8_E4M3}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        Tensor grad = makeGpuTensor(testGradients(24), gather.indices_dims, stream, dtype);
        const std::vector<float> reference =
            asStored(referenceGradient(copyGpuTensorAsFloat(grad, stream), index_values, geometry), {8, 6}, dtype, stream);

        // 48 result elements, starting one element into a 50-element tensor.
        Tensor padded = makeGpuTensor(std::vector<float>(50, 3.0f), {50}, stream, dtype);
        const uint64_t element_bytes = TensorDescriptor::getArraySizeInBytes(1, dtype);
        void* offset_result = static_cast<uint8_t*>(padded.getMemPtr()) + element_bytes;
        ASSERT_NE(reinterpret_cast<uintptr_t>(offset_result) % 16, 0U);
        launchTakeAlongAxisBackward(
            grad.getMemPtr(), dtype, indices.getMemPtr(), DataType::UINT32, offset_result, dtype, geometry, nullptr, stream.getStream());
        stream.synchronize();

        const std::vector<float> got = copyGpuTensorAsFloat(padded, stream);
        EXPECT_EQ(got.front(), 3.0f);
        EXPECT_EQ(got.back(), 3.0f);
        for (uint64_t n = 0; n < 48; ++n) {
            ASSERT_EQ(got[n + 1], reference[n]) << "element " << n;
        }
    }
}

// A gradient of more than 2^32 elements decodes each thread's position in 64 bits. That path gives the same bits as the
// 32-bit one on gradients both can address.
TEST(TakeAlongAxisBackwardKernel, WidePositionsGiveTheSameResult) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    uint32_t seed = 100;
    for (const GatherCase& gather : gatherCases()) {
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = geometry.outer * geometry.index_count * geometry.inner;
        const std::vector<uint64_t> result_dims = resultDims(gather);
        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            SCOPED_TRACE(describe(gather, DataType::BF16, DataType::BF16, index_dtype));
            const std::vector<uint64_t> index_values = testIndices(entries, gather.source_length, index_dtype, ++seed);
            Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);
            Tensor grad = makeGpuTensor(testGradients(entries), gather.indices_dims, stream, DataType::BF16);
            Tensor narrow = makeGpuTensor(std::vector<float>(geometry.output_numel, 3.0f), result_dims, stream, DataType::BF16);
            Tensor wide = makeGpuTensor(std::vector<float>(geometry.output_numel, 5.0f), result_dims, stream, DataType::BF16);
            launchTakeAlongAxisBackward(grad.getMemPtr(),
                                        DataType::BF16,
                                        indices.getMemPtr(),
                                        index_dtype,
                                        narrow.getMemPtr(),
                                        DataType::BF16,
                                        geometry,
                                        nullptr,
                                        stream.getStream());
            detail::launchTakeAlongAxisBackwardWithWidePositionsForTests(grad.getMemPtr(),
                                                                         DataType::BF16,
                                                                         indices.getMemPtr(),
                                                                         index_dtype,
                                                                         wide.getMemPtr(),
                                                                         DataType::BF16,
                                                                         geometry,
                                                                         nullptr,
                                                                         stream.getStream());
            stream.synchronize();
            const std::vector<float> expected = copyGpuTensorAsFloat(narrow, stream);
            const std::vector<float> got = copyGpuTensorAsFloat(wide, stream);
            for (uint64_t n = 0; n < geometry.output_numel; ++n) {
                ASSERT_EQ(got[n], expected[n]) << "element " << n;
            }
        }
    }
}

// More than one block's worth of fibers: 2^21 + 37 fibers of a top-2 gather from 3, so 6.3M result elements.
TEST(TakeAlongAxisBackwardKernel, CoversALargeGradient) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    constexpr uint64_t fibers = (1ULL << 21) + 37;
    const GatherCase gather{{fibers, 2}, 1, 3};
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
    std::vector<float> grads(fibers * 2);
    std::vector<uint64_t> index_values(fibers * 2);
    for (uint64_t f = 0; f < fibers; ++f) {
        grads[f * 2] = static_cast<float>(f % 1021 + 1);
        grads[f * 2 + 1] = static_cast<float>(f % 509 + 2);
        index_values[f * 2] = (f * 7) % 3;
        index_values[f * 2 + 1] = (f * 5) % 4;  // 3 is out of range; some repeat the first
    }
    Tensor grad = makeGpuTensor(grads, gather.indices_dims, stream);
    Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream);
    Tensor result = makeGpuTensor(std::vector<float>(geometry.output_numel, -1.0f), {fibers, 3}, stream);
    launchTakeAlongAxisBackward(grad.getMemPtr(),
                                DataType::FP32,
                                indices.getMemPtr(),
                                DataType::UINT32,
                                result.getMemPtr(),
                                DataType::FP32,
                                geometry,
                                nullptr,
                                stream.getStream());
    stream.synchronize();

    const std::vector<float> expected = referenceGradient(grads, index_values, geometry);
    const std::vector<float> got = copyGpuTensorAsFloat(result, stream);
    uint64_t wrong = 0;
    for (uint64_t n = 0; n < geometry.output_numel; ++n) {
        if (got[n] != expected[n] && wrong++ < 8) {
            ADD_FAILURE() << "element " << n << ": got " << got[n] << ", expected " << expected[n];
        }
    }
    EXPECT_EQ(wrong, 0U);
}

// describeTakeAlongAxisBackwardLaunch (for the fused-kernel census): the launch the same arguments get, nothing launched.
TEST(TakeAlongAxisBackwardKernel, DescribeReportsTheLaunchWithoutLaunching) {
    REQUIRE_CUDA_DEVICE();
    // A BF16 result of 4 x 1000 elements: 8 per thread, so 500 threads, 2 blocks of 256.
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry({4, 3}, 1, 1000);
    void* const aligned = reinterpret_cast<void*>(uintptr_t{4096});
    void* const misaligned = reinterpret_cast<void*>(uintptr_t{4098});

    const TakeAlongAxisBackwardLaunchReport report =
        describeTakeAlongAxisBackwardLaunch(DataType::BF16, DataType::UINT32, aligned, DataType::BF16, geometry);
    EXPECT_EQ(report.path, TakeAlongAxisBackwardPath::Compare);
    EXPECT_EQ(report.grid_x, 2U);
    EXPECT_EQ(report.zero_fill_grid_x, 0U);
    EXPECT_EQ(report.block_x, 256U);
    EXPECT_EQ(report.elements_per_thread, 8U);
    EXPECT_TRUE(report.narrow_positions);
    EXPECT_TRUE(report.packet_stores);
    EXPECT_GT(report.registers_per_thread, 0);

    EXPECT_FALSE(describeTakeAlongAxisBackwardLaunch(DataType::BF16, DataType::UINT32, misaligned, DataType::BF16, geometry)
                     .packet_stores);
    // An FP32 result: 4 per thread.
    EXPECT_EQ(describeTakeAlongAxisBackwardLaunch(DataType::BF16, DataType::UINT64, aligned, DataType::FP32, geometry)
                  .elements_per_thread,
              4U);
    EXPECT_THROW((void)describeTakeAlongAxisBackwardLaunch(DataType::BF16, DataType::INT32, aligned, DataType::BF16, geometry),
                 std::runtime_error);
}

// The choice between the paths, on the census's shapes and at each bound (logs 93, 95 and 96).
TEST(TakeAlongAxisBackwardKernel, ChoosesAPathByTheIndexAxisTheResultAndTheFiberLength) {
    const auto choice = [](const std::vector<uint64_t>& indices_dims, uint64_t axis, uint64_t source_length, DataType result_dtype) {
        return chooseTakeAlongAxisBackwardPath(takeAlongAxisBackwardGeometry(indices_dims, axis, source_length), result_dtype);
    };
    const TakeAlongAxisBackwardPath compare = TakeAlongAxisBackwardPath::Compare;
    const TakeAlongAxisBackwardPath walk = TakeAlongAxisBackwardPath::FiberWalk;
    const TakeAlongAxisBackwardPath block = TakeAlongAxisBackwardPath::BlockSums;
    // Short index axes: a label pick, a router's top-2 of 64, last-token pooling.
    EXPECT_EQ(choice({4096, 1}, 1, 32000, DataType::BF16), compare);
    EXPECT_EQ(choice({104832, 2}, 1, 64, DataType::FP32), compare);
    EXPECT_EQ(choice({128, 1, 512}, 1, 819, DataType::BF16), compare);
    // Long ones on the last axis, fibers of up to 1024 elements: a router's top-8 of 64, a gather by a permutation.
    EXPECT_EQ(choice({104832, 8}, 1, 64, DataType::FP32), block);
    EXPECT_EQ(choice({8192, 256}, 1, 256, DataType::FP32), block);
    EXPECT_EQ(choice({8192, 1024}, 1, 1024, DataType::FP32), block);
    EXPECT_EQ(choice({8192, 1024}, 1, 1024, DataType::BF16), block);
    // And every fiber a block holds, up to 12288, by any number of indices. Longer fibers walk.
    EXPECT_EQ(choice({8192, 1024}, 1, 1025, DataType::FP32), block);
    EXPECT_EQ(choice({16384, 256}, 1, 2048, DataType::FP32), block);
    EXPECT_EQ(choice({1024, 8}, 1, 4096, DataType::FP32), block);
    EXPECT_EQ(choice({2048, 1024}, 1, 6145, DataType::FP32), block);
    EXPECT_EQ(choice({1024, 64}, 1, 12288, DataType::FP32), block);
    EXPECT_EQ(choice({1024, 1024}, 1, 12288, DataType::FP32), block);
    EXPECT_EQ(choice({4096, 1024}, 1, 12288, DataType::BF16), block);
    EXPECT_EQ(choice({1024, 1024}, 1, 12289, DataType::FP32), walk);
    EXPECT_EQ(choice({1024, 64}, 1, 12289, DataType::FP32), walk);
    // Along another axis (keeping 64 tokens of 819), with an inner of at least a 64-byte line of the result:
    // BlockSums in at most 32 tiles, by any number of indices. A tile is 12288 / 32 rows of a BF16 result, 12288 / 16
    // of FP32, 12288 / 64 of FP8: every BF16 or FP32 fiber that fits a block's shared memory, half of the FP8 ones.
    EXPECT_EQ(choice({128, 64, 512}, 1, 819, DataType::BF16), block);
    EXPECT_EQ(choice({64, 32, 512}, 1, 256, DataType::BF16), block);
    EXPECT_EQ(choice({32, 64, 512}, 1, 2048, DataType::BF16), block);
    EXPECT_EQ(choice({16, 1024, 512}, 1, 4225, DataType::BF16), block);
    EXPECT_EQ(choice({16, 1024, 512}, 1, 12288, DataType::BF16), block);
    EXPECT_EQ(choice({16, 1024, 512}, 1, 12289, DataType::BF16), walk);
    EXPECT_EQ(choice({16, 1024, 512}, 1, 12288, DataType::FP32), block);
    EXPECT_EQ(choice({16, 1024, 512}, 1, 12289, DataType::FP32), walk);
    EXPECT_EQ(choice({64, 200, 512}, 1, 6144, DataType::FP8_E4M3), block);
    EXPECT_EQ(choice({64, 200, 512}, 1, 6145, DataType::FP8_E4M3), walk);
    EXPECT_EQ(choice({1024, 64, 32}, 1, 512, DataType::BF16), block);
    EXPECT_EQ(choice({1024, 64, 16}, 1, 512, DataType::FP32), block);
    // With a shorter inner: where a block owns at least 2 fibers and 512 elements, in rows that are whole 16-byte
    // stores or the whole inner. 8 fibers of BF16, a store, fit a block up to 1536 elements long. The rest walk.
    EXPECT_EQ(choice({2048, 32, 16}, 1, 256, DataType::BF16), block);
    EXPECT_EQ(choice({4096, 32, 8}, 1, 256, DataType::BF16), block);
    EXPECT_EQ(choice({8192, 32, 4}, 1, 256, DataType::BF16), block);
    EXPECT_EQ(choice({16384, 32, 2}, 1, 256, DataType::BF16), block);
    EXPECT_EQ(choice({16384, 32, 2}, 1, 255, DataType::BF16), walk);
    EXPECT_EQ(choice({8192, 32, 3}, 1, 512, DataType::BF16), block);
    EXPECT_EQ(choice({1024, 64, 24}, 1, 819, DataType::BF16), block);
    EXPECT_EQ(choice({1024, 64, 24}, 1, 1536, DataType::BF16), block);
    EXPECT_EQ(choice({1024, 64, 24}, 1, 1537, DataType::BF16), walk);
    EXPECT_EQ(choice({1024, 64, 31}, 1, 512, DataType::BF16), block);
    EXPECT_EQ(choice({1024, 64, 2}, 1, 2048, DataType::FP32), block);
    EXPECT_EQ(choice({1024, 64, 2}, 1, 8192, DataType::FP32), walk);
    // An FP8 result's 16-byte store is 16 fibers: 12 of an inner of 24 would be stored an element at a time.
    EXPECT_EQ(choice({1024, 64, 24}, 1, 512, DataType::FP8_E4M3), block);
    EXPECT_EQ(choice({1024, 64, 24}, 1, 1024, DataType::FP8_E4M3), walk);
    // The leading axis of a matrix is such a gather, with one outer position.
    EXPECT_EQ(choice({64, 4096}, 0, 256, DataType::FP32), block);
    // The bounds with Compare: 4 indices, 64 source elements, 512 of their product, 2^20 result elements.
    EXPECT_EQ(choice({8192, 4}, 1, 128, DataType::FP32), block);
    EXPECT_EQ(choice({8192, 3}, 1, 256, DataType::FP32), compare);
    EXPECT_EQ(choice({16384, 8}, 1, 64, DataType::FP32), block);
    EXPECT_EQ(choice({16384, 8}, 1, 63, DataType::FP32), compare);
    EXPECT_EQ(choice({16384, 4}, 1, 64, DataType::FP32), compare);
    EXPECT_EQ(choice({16383, 8}, 1, 64, DataType::FP32), compare);
    // A smaller result leaves Compare when its fibers are long (2^14 of the product), down to 2^16 elements.
    EXPECT_EQ(choice({1024, 64}, 1, 256, DataType::FP32), block);
    EXPECT_EQ(choice({256, 64}, 1, 256, DataType::FP32), block);
    EXPECT_EQ(choice({255, 64}, 1, 256, DataType::FP32), compare);
    EXPECT_EQ(choice({1024, 63}, 1, 256, DataType::FP32), compare);
    EXPECT_EQ(choice({4096, 8}, 1, 64, DataType::FP32), compare);
    EXPECT_EQ(choice({32, 4, 512}, 1, 4096, DataType::BF16), block);
    EXPECT_EQ(choice({32, 4, 512}, 1, 16384, DataType::BF16), walk);
    // A narrower result walks only while an entry number fits an element: 65535 entries in 16 bits, 255 in 8.
    // BlockSums has no such bound.
    EXPECT_EQ(choice({16, 65535}, 1, 65536, DataType::BF16), walk);
    EXPECT_EQ(choice({16, 65536}, 1, 65536, DataType::BF16), compare);
    EXPECT_EQ(choice({16, 65536}, 1, 65536, DataType::FP32), walk);
    EXPECT_EQ(choice({512, 255}, 1, 16384, DataType::FP8_E4M3), walk);
    EXPECT_EQ(choice({512, 256}, 1, 16384, DataType::FP8_E4M3), compare);
    EXPECT_EQ(choice({512, 256}, 1, 8192, DataType::FP8_E4M3), block);
    // BlockSums keeps its sums in FP32, so its index axis may be any length for any result (of 2^16 elements or more,
    // as above: a [16, 1024] result is Compare's however long its index axis).
    EXPECT_EQ(choice({4096, 512}, 1, 256, DataType::BF16), block);
    EXPECT_EQ(choice({4096, 256}, 1, 256, DataType::FP8_E4M3), block);
    EXPECT_EQ(choice({64, 70000}, 1, 1024, DataType::BF16), block);
    EXPECT_EQ(choice({16, 70000}, 1, 1024, DataType::BF16), compare);
    EXPECT_EQ(choice({64, 300, 512}, 1, 256, DataType::FP8_E4M3), block);

    // The scratch is four bytes an entry, for a walk into a narrower result only.
    const TakeAlongAxisBackwardGeometry tokens = takeAlongAxisBackwardGeometry({32, 64, 512}, 1, 16384);
    EXPECT_EQ(takeAlongAxisBackwardScratchBytes(tokens, DataType::BF16), 32U * 64U * 512U * 4U);
    EXPECT_EQ(takeAlongAxisBackwardScratchBytes(tokens, DataType::FP32), 0U);
    EXPECT_EQ(takeAlongAxisBackwardScratchBytes(takeAlongAxisBackwardGeometry({128, 64, 512}, 1, 819), DataType::BF16), 0U);
    EXPECT_EQ(takeAlongAxisBackwardScratchBytes(takeAlongAxisBackwardGeometry({128, 1, 512}, 1, 819), DataType::BF16), 0U);
    EXPECT_EQ(takeAlongAxisBackwardScratchBytes(takeAlongAxisBackwardGeometry({8192, 1024}, 1, 1024), DataType::BF16), 0U);
}

// Every layout and type on both paths: the FiberWalk gives the Compare path's bits, signs of zero included, for
// ordinary gradients and indices and for the awkward ones (zeros, cancelling repeats, values that round to zero).
// (The rank-1 case's 1001 entries do not fit an FP8 element, so that pairing runs Compare twice.)
TEST(TakeAlongAxisBackwardKernel, TheFiberWalkGivesTheComparePathsBits) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    uint32_t seed = 500;
    for (const GatherCase& gather : gatherCases()) {
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = geometry.outer * geometry.index_count * geometry.inner;
        const std::vector<uint64_t> result_dims = resultDims(gather);

        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            for (const bool awkward : {false, true}) {
                const std::vector<uint64_t> index_values = awkward ? crowdedIndices(entries, gather.source_length, ++seed)
                                                                   : testIndices(entries, gather.source_length, index_dtype, ++seed);
                const std::vector<float> grad_values = awkward ? awkwardGradients(entries, seed) : testGradients(entries);
                Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);

                for (const DataType grad_dtype : {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                    Tensor grad = makeGpuTensor(grad_values, gather.indices_dims, stream, grad_dtype);
                    for (const DataType result_dtype : {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3}) {
                        SCOPED_TRACE(describe(gather, grad_dtype, result_dtype, index_dtype) + (awkward ? ", awkward" : ""));
                        const std::vector<float> compared = gradientOnPath(
                            TakeAlongAxisBackwardPath::Compare, grad, indices, result_dims, result_dtype, geometry, stream);
                        const std::vector<float> walked = gradientOnPath(
                            TakeAlongAxisBackwardPath::FiberWalk, grad, indices, result_dims, result_dtype, geometry, stream);
                        expectSameBits(walked, compared);
                    }
                }
            }
        }
    }
}

// The walk sums a repeated element in j order too, in place for FP32 and in its FP32 scratch for BF16:
// (1e8 + 1) - 1e8 is 0 in FP32, and (1e8 - 1e8) + 1 is 1.
TEST(TakeAlongAxisBackwardKernel, TheFiberWalkAddsRepeatedIndicesInIndexOrder) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry({2, 3}, 1, 2);
    Tensor indices = makeGpuUnsignedTensor({1, 1, 1, 0, 0, 0}, {2, 3}, stream);
    Tensor grad = makeGpuTensor({1.0e8f, 1.0f, -1.0e8f, 1.0e8f, -1.0e8f, 1.0f}, {2, 3}, stream);
    for (int run = 0; run < 3; ++run) {
        expectSameBits(gradientOnPath(TakeAlongAxisBackwardPath::FiberWalk, grad, indices, {2, 2}, DataType::FP32, geometry, stream),
                       {0.0f, 0.0f, 1.0f, 0.0f});
    }
    // BF16: 256 + 1 is not a BF16 value, so adding into the element would lose the 1; summed in FP32, (256 + 1) - 256 is 1.
    Tensor narrow_grad = makeGpuTensor({256.0f, 1.0f, -256.0f, 256.0f, -256.0f, 0.0f}, {2, 3}, stream, DataType::BF16);
    expectSameBits(gradientOnPath(TakeAlongAxisBackwardPath::FiberWalk, narrow_grad, indices, {2, 2}, DataType::BF16, geometry, stream),
                   {0.0f, 1.0f, 0.0f, 0.0f});
}

// The walk on a result off a 16-byte boundary (zeroed an element at a time) and with 64-bit positions, in the
// finishing launch too: the Compare path's bits, and nothing either side of the result written.
TEST(TakeAlongAxisBackwardKernel, TheFiberWalkOffA16ByteBoundaryAndWithWidePositions) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const GatherCase gather{{4, 6, 3}, 1, 5};
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
    const std::vector<uint64_t> index_values = testIndices(72, 5, DataType::UINT64, 11);
    Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, DataType::UINT64);

    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP8_E4M3}) {
        SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype));
        Tensor grad = makeGpuTensor(awkwardGradients(72, 5), gather.indices_dims, stream, dtype);
        const std::vector<float> compared =
            gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, {4, 5, 3}, dtype, geometry, stream);

        // 60 result elements, starting one element into a 62-element tensor.
        Tensor padded = makeGpuTensor(std::vector<float>(62, 3.0f), {62}, stream, dtype);
        const uint64_t element_bytes = TensorDescriptor::getArraySizeInBytes(1, dtype);
        void* offset_result = static_cast<uint8_t*>(padded.getMemPtr()) + element_bytes;
        ASSERT_NE(reinterpret_cast<uintptr_t>(offset_result) % 16, 0U);
        {
            const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::FiberWalk);
            std::optional<Tensor> scratch = scratchFor(geometry, dtype, stream);
            EXPECT_EQ(scratch.has_value(), dtype != DataType::FP32);
            detail::launchTakeAlongAxisBackwardWithWidePositionsForTests(grad.getMemPtr(),
                                                                         dtype,
                                                                         indices.getMemPtr(),
                                                                         DataType::UINT64,
                                                                         offset_result,
                                                                         dtype,
                                                                         geometry,
                                                                         pointerOf(scratch),
                                                                         stream.getStream());
            stream.synchronize();
        }

        const std::vector<float> got = copyGpuTensorAsFloat(padded, stream);
        EXPECT_EQ(got.front(), 3.0f);
        EXPECT_EQ(got.back(), 3.0f);
        expectSameBits(std::vector<float>(got.begin() + 1, got.end() - 1), compared);
    }
}

// Shapes the launch takes the FiberWalk for by itself: a last-axis gather of 16 from 16384 (a fiber longer than a
// block's shared memory), and the same along the middle axis of a BF16 [16, 16384, 8]. Against the reference and the
// Compare path, with more than one block of fibers.
TEST(TakeAlongAxisBackwardKernel, ALongIndexAxisTakesTheFiberWalk) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        GatherCase gather;
        DataType dtype;
    };
    const std::vector<Case> cases = {
        {{{128, 16}, 1, 16384}, DataType::FP32},
        {{{16, 16, 8}, 1, 16384}, DataType::BF16},
    };
    uint32_t seed = 900;
    for (const Case& test_case : cases) {
        const GatherCase& gather = test_case.gather;
        SCOPED_TRACE(describe(gather, test_case.dtype, test_case.dtype, DataType::UINT32));
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = geometry.outer * geometry.index_count * geometry.inner;
        const std::vector<uint64_t> result_dims = resultDims(gather);
        const std::vector<uint64_t> index_values = testIndices(entries, gather.source_length, DataType::UINT32, ++seed);
        Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream);
        Tensor grad = makeGpuTensor(testGradients(entries), gather.indices_dims, stream, test_case.dtype);
        Tensor result = makeGpuTensor(std::vector<float>(geometry.output_numel, 3.0f), result_dims, stream, test_case.dtype);

        const TakeAlongAxisBackwardLaunchReport report = describeTakeAlongAxisBackwardLaunch(
            test_case.dtype, DataType::UINT32, result.getMemPtr(), test_case.dtype, geometry);
        EXPECT_EQ(report.path, TakeAlongAxisBackwardPath::FiberWalk);
        // Few fibers (128 each): the walk goes out a warp a block.
        EXPECT_EQ(report.block_x, 32U);
        EXPECT_EQ(report.grid_x, static_cast<uint32_t>((geometry.outer * geometry.inner + 31) / 32));
        EXPECT_GT(report.zero_fill_grid_x, 0U);
        // An FP32 result sums in place; a narrower one has four bytes of scratch an entry and a finishing launch.
        const bool narrow = test_case.dtype != DataType::FP32;
        EXPECT_EQ(report.scratch_bytes, narrow ? entries * sizeof(float) : 0U);
        EXPECT_EQ(report.finish_grid_x, narrow ? static_cast<uint32_t>((entries / 4 + 255) / 256) : 0U);

        std::optional<Tensor> scratch = scratchFor(geometry, test_case.dtype, stream);
        EXPECT_EQ(scratch.has_value(), narrow);
        launchTakeAlongAxisBackward(grad.getMemPtr(),
                                    test_case.dtype,
                                    indices.getMemPtr(),
                                    DataType::UINT32,
                                    result.getMemPtr(),
                                    test_case.dtype,
                                    geometry,
                                    pointerOf(scratch),
                                    stream.getStream());
        stream.synchronize();
        const std::vector<float> got = copyGpuTensorAsFloat(result, stream);
        const std::vector<float> reference =
            asStored(referenceGradient(copyGpuTensorAsFloat(grad, stream), index_values, geometry), result_dims, test_case.dtype, stream);
        expectSameBits(got, reference);
        expectSameBits(
            got, gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, result_dims, test_case.dtype, geometry, stream));
    }
}

// A narrower result's walk costs one step an entry however the indices repeat: every entry of each fiber naming one
// element, 300 entries a fiber (more than an FP8 element could number, so BF16), against the reference. The sum of 300
// gradients is not what adding them into a BF16 element one at a time would give.
TEST(TakeAlongAxisBackwardKernel, TheFiberWalkSumsAnElementNamedByEveryEntry) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const GatherCase gather{{40, 300}, 1, 7};
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
    std::vector<uint64_t> index_values(40 * 300);
    for (uint64_t n = 0; n < index_values.size(); ++n) {
        index_values[n] = (n / 300) % 7;  // fiber f names element f % 7, 300 times
    }
    Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream);
    Tensor grad = makeGpuTensor(std::vector<float>(40 * 300, 0.5f), gather.indices_dims, stream, DataType::BF16);

    const std::vector<float> walked =
        gradientOnPath(TakeAlongAxisBackwardPath::FiberWalk, grad, indices, {40, 7}, DataType::BF16, geometry, stream);
    for (uint64_t f = 0; f < 40; ++f) {
        for (uint64_t k = 0; k < 7; ++k) {
            ASSERT_EQ(walked[f * 7 + k], k == f % 7 ? 150.0f : 0.0f) << "fiber " << f << " element " << k;
        }
    }
    expectSameBits(walked, gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, {40, 7}, DataType::BF16, geometry, stream));
}

// The walk's block size: a warp a block under 65,536 fibers, so few fibers are spread over the device, and 256 threads
// from there.
TEST(TakeAlongAxisBackwardKernel, AWalkOfFewFibersUsesSmallBlocks) {
    REQUIRE_CUDA_DEVICE();
    void* const aligned = reinterpret_cast<void*>(uintptr_t{4096});
    struct Case {
        uint64_t fibers;
        uint32_t block_x;
        uint32_t grid_x;
    };
    // [fibers, 16384] gathered by 8 on the last axis: one fiber a row, longer than a BlockSums block's shared memory.
    for (const Case& test_case : {Case{8192, 32, 256}, Case{65535, 32, 2048}, Case{65536, 256, 256}, Case{1000000, 256, 3907}}) {
        SCOPED_TRACE(std::to_string(test_case.fibers) + " fibers");
        const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry({test_case.fibers, 8}, 1, 16384);
        const TakeAlongAxisBackwardLaunchReport report =
            describeTakeAlongAxisBackwardLaunch(DataType::FP32, DataType::UINT32, aligned, DataType::FP32, geometry);
        ASSERT_EQ(report.path, TakeAlongAxisBackwardPath::FiberWalk);
        EXPECT_EQ(report.block_x, test_case.block_x);
        EXPECT_EQ(report.grid_x, test_case.grid_x);
        EXPECT_TRUE(report.packet_entries);  // a last-axis gather
    }
    // Along a middle axis a thread's entries are not consecutive: one at a time.
    const TakeAlongAxisBackwardGeometry middle = takeAlongAxisBackwardGeometry({16, 16, 512}, 1, 128);
    EXPECT_FALSE(describeTakeAlongAxisBackwardLaunch(DataType::BF16, DataType::UINT32, aligned, DataType::BF16, middle).packet_entries);
}

// A last-axis walk reads its entries four at a time when the gradient and the indices start on 16-byte boundaries,
// and one at a time when they do not: the same bits either way, and the Compare path's. Fibers of 11 entries start on
// every packet phase, so there are heads of 0 to 3 entries, whole packets and tails; the indices repeat within packets.
TEST(TakeAlongAxisBackwardKernel, TheFiberWalkReadsFourEntriesALoadOrOneAtATime) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const GatherCase gather{{50, 11}, 1, 9};
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
    const uint64_t entries = 50 * 11;
    for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
        const std::vector<uint64_t> index_values = crowdedIndices(entries, 9, index_dtype == DataType::UINT32 ? 21 : 22);
        // One element longer, so the same values can also start one element in.
        std::vector<uint64_t> shifted_indices(entries + 1, 0);
        std::copy(index_values.begin(), index_values.end(), shifted_indices.begin() + 1);
        Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);
        Tensor offset_indices = makeGpuUnsignedTensor(shifted_indices, {entries + 1}, stream, index_dtype);

        for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP8_E4M3}) {
            SCOPED_TRACE(describe(gather, dtype, dtype, index_dtype));
            const std::vector<float> grad_values = awkwardGradients(entries, 31);
            std::vector<float> shifted_grads(entries + 1, 0.0f);
            std::copy(grad_values.begin(), grad_values.end(), shifted_grads.begin() + 1);
            Tensor grad = makeGpuTensor(grad_values, gather.indices_dims, stream, dtype);
            Tensor offset_grad = makeGpuTensor(shifted_grads, {entries + 1}, stream, dtype);

            const std::vector<float> compared =
                gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, {50, 9}, dtype, geometry, stream);
            expectSameBits(gradientOnPath(TakeAlongAxisBackwardPath::FiberWalk, grad, indices, {50, 9}, dtype, geometry, stream), compared);

            // The same values from one element into their tensors, which is off a 16-byte boundary.
            const void* grad_pointer =
                static_cast<const uint8_t*>(offset_grad.getMemPtr()) + TensorDescriptor::getArraySizeInBytes(1, dtype);
            const void* indices_pointer =
                static_cast<const uint8_t*>(offset_indices.getMemPtr()) + TensorDescriptor::getArraySizeInBytes(1, index_dtype);
            ASSERT_NE(reinterpret_cast<uintptr_t>(grad_pointer) % 16, 0U);
            ASSERT_NE(reinterpret_cast<uintptr_t>(indices_pointer) % 16, 0U);
            Tensor result = makeGpuTensor(std::vector<float>(geometry.output_numel, 3.0f), {50, 9}, stream, dtype);
            {
                const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::FiberWalk);
                std::optional<Tensor> scratch = scratchFor(geometry, dtype, stream);
                launchTakeAlongAxisBackward(grad_pointer,
                                            dtype,
                                            indices_pointer,
                                            index_dtype,
                                            result.getMemPtr(),
                                            dtype,
                                            geometry,
                                            pointerOf(scratch),
                                            stream.getStream());
                stream.synchronize();
            }
            expectSameBits(copyGpuTensorAsFloat(result, stream), compared);
        }
    }
}

// Last-axis gathers for the BlockSums path. The launch gives a block 12288 / source_length fibers, at most 128:
// one block; three blocks of 122 fibers, the last short, whose 12200 elements end off an FP8 result's 16-byte packets;
// four of 12; four of 15 fibers of 819, an odd count of elements, so every block after the first starts off every
// type's packets; a single fiber; fibers longer than their index axis and shorter. Index axes of 23, 77 and 1001 are
// walked in batches (32 entries, 16 of 64-bit indices), then packets of four, then one at a time; 77 is odd, so
// fibers start on every packet phase.
const std::vector<GatherCase>& lastAxisCases() {
    static const std::vector<GatherCase> cases = {
        {{37, 5}, 1, 11}, {{37, 5}, 1, 3}, {{300, 7}, 1, 100}, {{40, 9}, 1, 1000}, {{50, 5}, 1, 819},
        {{1001}, 0, 17},  {{13, 3}, 1, 1}, {{3, 2}, 1, 12288}, {{140, 23}, 1, 6},   {{150, 77}, 1, 40},
    };
    return cases;
}

// Every type on BlockSums against Compare, to the bit, signs of zero included: ordinary gradients and indices (some
// out of range) and the awkward ones (zeros, cancelling repeats, values that round to zero).
TEST(TakeAlongAxisBackwardKernel, BlockSumsGiveTheComparePathsBits) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    uint32_t seed = 1500;
    for (const GatherCase& gather : lastAxisCases()) {
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        ASSERT_EQ(geometry.inner, 1U);
        const uint64_t entries = geometry.outer * geometry.index_count;
        const std::vector<uint64_t> result_dims = resultDims(gather);

        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            for (const bool awkward : {false, true}) {
                const std::vector<uint64_t> index_values = awkward ? crowdedIndices(entries, gather.source_length, ++seed)
                                                                   : testIndices(entries, gather.source_length, index_dtype, ++seed);
                const std::vector<float> grad_values = awkward ? awkwardGradients(entries, seed) : testGradients(entries);
                Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);

                for (const DataType grad_dtype : {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                    Tensor grad = makeGpuTensor(grad_values, gather.indices_dims, stream, grad_dtype);
                    for (const DataType result_dtype :
                         {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                        SCOPED_TRACE(describe(gather, grad_dtype, result_dtype, index_dtype) + (awkward ? ", awkward" : ""));
                        {
                            const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::BlockSums);
                            ASSERT_EQ(describeTakeAlongAxisBackwardLaunch(grad_dtype, index_dtype, grad.getMemPtr(), result_dtype, geometry).path,
                                      TakeAlongAxisBackwardPath::BlockSums);
                        }
                        const std::vector<float> compared = gradientOnPath(
                            TakeAlongAxisBackwardPath::Compare, grad, indices, result_dims, result_dtype, geometry, stream);
                        const std::vector<float> summed = gradientOnPath(
                            TakeAlongAxisBackwardPath::BlockSums, grad, indices, result_dims, result_dtype, geometry, stream);
                        expectSameBits(summed, compared);
                    }
                }
            }
        }
    }
}

// BlockSums adds a repeated element in j order, in FP32 whatever the result's type: (1e8 + 1) - 1e8 is 0 in FP32 and
// (1e8 - 1e8) + 1 is 1; in BF16, (256 + 1) - 256 is 1 only if the 1 is not lost to a BF16 running sum. And an index axis
// of 256, more entries than the FiberWalk could number in an FP8 element: 256 gradients of 0.25 to one element are 64.
TEST(TakeAlongAxisBackwardKernel, BlockSumsAddRepeatedIndicesInIndexOrderForAnyIndexAxis) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const TakeAlongAxisBackwardGeometry geometry = takeAlongAxisBackwardGeometry({2, 3}, 1, 2);
    Tensor indices = makeGpuUnsignedTensor({1, 1, 1, 0, 0, 0}, {2, 3}, stream);
    Tensor grad = makeGpuTensor({1.0e8f, 1.0f, -1.0e8f, 1.0e8f, -1.0e8f, 1.0f}, {2, 3}, stream);
    for (int run = 0; run < 3; ++run) {
        expectSameBits(gradientOnPath(TakeAlongAxisBackwardPath::BlockSums, grad, indices, {2, 2}, DataType::FP32, geometry, stream),
                       {0.0f, 0.0f, 1.0f, 0.0f});
    }
    Tensor narrow_grad = makeGpuTensor({256.0f, 1.0f, -256.0f, 256.0f, -256.0f, 0.0f}, {2, 3}, stream, DataType::BF16);
    expectSameBits(gradientOnPath(TakeAlongAxisBackwardPath::BlockSums, narrow_grad, indices, {2, 2}, DataType::BF16, geometry, stream),
                   {0.0f, 1.0f, 0.0f, 0.0f});

    const GatherCase crowded{{40, 256}, 1, 7};
    const TakeAlongAxisBackwardGeometry crowded_geometry =
        takeAlongAxisBackwardGeometry(crowded.indices_dims, crowded.axis, crowded.source_length);
    std::vector<uint64_t> index_values(40 * 256);
    for (uint64_t n = 0; n < index_values.size(); ++n) {
        index_values[n] = (n / 256) % 7;  // fiber f names element f % 7, 256 times
    }
    Tensor crowded_indices = makeGpuUnsignedTensor(index_values, crowded.indices_dims, stream);
    Tensor crowded_grad = makeGpuTensor(std::vector<float>(40 * 256, 0.25f), crowded.indices_dims, stream, DataType::FP8_E4M3);
    const std::vector<float> summed = gradientOnPath(
        TakeAlongAxisBackwardPath::BlockSums, crowded_grad, crowded_indices, {40, 7}, DataType::FP8_E4M3, crowded_geometry, stream);
    for (uint64_t f = 0; f < 40; ++f) {
        for (uint64_t k = 0; k < 7; ++k) {
            ASSERT_EQ(summed[f * 7 + k], k == f % 7 ? 64.0f : 0.0f) << "fiber " << f << " element " << k;
        }
    }
    // The FiberWalk cannot take this one (256 entries in an FP8 element): forced, it is Compare.
    expectSameBits(summed, gradientOnPath(TakeAlongAxisBackwardPath::FiberWalk, crowded_grad, crowded_indices, {40, 7},
                                          DataType::FP8_E4M3, crowded_geometry, stream));
}

// BlockSums off the 16-byte boundaries: a result one element into its tensor is stored an element at a time, and a
// gradient and indices one element into theirs are read an entry at a time. The Compare path's bits each way, with
// nothing either side of the result written. Fibers of 11 entries start on every packet phase and the indices repeat
// within packets; 50 fibers of 9 elements are one block, 300 of 100 are three; and along a middle axis, [3, 100, 150]
// is two to three blocks of rows an outer position.
TEST(TakeAlongAxisBackwardKernel, BlockSumsOffA16ByteBoundary) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const GatherCase& gather : {GatherCase{{50, 11}, 1, 9}, GatherCase{{300, 11}, 1, 100}, GatherCase{{3, 11, 150}, 1, 100}}) {
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = geometry.outer * geometry.index_count * geometry.inner;
        const std::vector<uint64_t> result_dims = resultDims(gather);
        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            const std::vector<uint64_t> index_values =
                crowdedIndices(entries, gather.source_length, index_dtype == DataType::UINT32 ? 41 : 42);
            std::vector<uint64_t> shifted_indices(entries + 1, 0);
            std::copy(index_values.begin(), index_values.end(), shifted_indices.begin() + 1);
            Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);
            Tensor offset_indices = makeGpuUnsignedTensor(shifted_indices, {entries + 1}, stream, index_dtype);

            for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP8_E4M3}) {
                SCOPED_TRACE(describe(gather, dtype, dtype, index_dtype));
                const std::vector<float> grad_values = awkwardGradients(entries, 51);
                std::vector<float> shifted_grads(entries + 1, 0.0f);
                std::copy(grad_values.begin(), grad_values.end(), shifted_grads.begin() + 1);
                Tensor grad = makeGpuTensor(grad_values, gather.indices_dims, stream, dtype);
                Tensor offset_grad = makeGpuTensor(shifted_grads, {entries + 1}, stream, dtype);
                const uint64_t element_bytes = TensorDescriptor::getArraySizeInBytes(1, dtype);
                const std::vector<float> compared =
                    gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, result_dims, dtype, geometry, stream);

                const void* grad_pointer = static_cast<const uint8_t*>(offset_grad.getMemPtr()) + element_bytes;
                const void* indices_pointer =
                    static_cast<const uint8_t*>(offset_indices.getMemPtr()) + TensorDescriptor::getArraySizeInBytes(1, index_dtype);
                Tensor padded = makeGpuTensor(std::vector<float>(geometry.output_numel + 2, 3.0f), {geometry.output_numel + 2}, stream, dtype);
                void* offset_result = static_cast<uint8_t*>(padded.getMemPtr()) + element_bytes;
                ASSERT_NE(reinterpret_cast<uintptr_t>(grad_pointer) % 16, 0U);
                ASSERT_NE(reinterpret_cast<uintptr_t>(indices_pointer) % 16, 0U);
                ASSERT_NE(reinterpret_cast<uintptr_t>(offset_result) % 16, 0U);
                {
                    const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::BlockSums);
                    const TakeAlongAxisBackwardLaunchReport report =
                        describeTakeAlongAxisBackwardLaunch(dtype, index_dtype, offset_result, dtype, geometry);
                    EXPECT_EQ(report.path, TakeAlongAxisBackwardPath::BlockSums);
                    EXPECT_FALSE(report.packet_stores);
                    launchTakeAlongAxisBackward(
                        grad_pointer, dtype, indices_pointer, index_dtype, offset_result, dtype, geometry, nullptr, stream.getStream());
                    stream.synchronize();
                }
                const std::vector<float> got = copyGpuTensorAsFloat(padded, stream);
                EXPECT_EQ(got.front(), 3.0f);
                EXPECT_EQ(got.back(), 3.0f);
                expectSameBits(std::vector<float>(got.begin() + 1, got.end() - 1), compared);
            }
        }
    }
}

// Shapes the launch takes BlockSums for by itself: [4096, 256] gathered by 16 (48 fibers a block), and a BF16
// [2048, 512] gathered by 300 (24 a block). One launch, no scratch; against the reference and the Compare path.
TEST(TakeAlongAxisBackwardKernel, ALongIndexAxisOverShortFibersTakesBlockSums) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        GatherCase gather;
        DataType dtype;
        uint32_t block_fibers;
    };
    const std::vector<Case> cases = {
        {{{4096, 16}, 1, 256}, DataType::FP32, 48},
        {{{2048, 300}, 1, 512}, DataType::BF16, 24},
    };
    uint32_t seed = 1900;
    for (const Case& test_case : cases) {
        const GatherCase& gather = test_case.gather;
        SCOPED_TRACE(describe(gather, test_case.dtype, test_case.dtype, DataType::UINT32));
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = geometry.outer * geometry.index_count;
        const std::vector<uint64_t> result_dims = resultDims(gather);
        const std::vector<uint64_t> index_values = testIndices(entries, gather.source_length, DataType::UINT32, ++seed);
        Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream);
        Tensor grad = makeGpuTensor(testGradients(entries), gather.indices_dims, stream, test_case.dtype);
        Tensor result = makeGpuTensor(std::vector<float>(geometry.output_numel, 3.0f), result_dims, stream, test_case.dtype);

        const TakeAlongAxisBackwardLaunchReport report = describeTakeAlongAxisBackwardLaunch(
            test_case.dtype, DataType::UINT32, result.getMemPtr(), test_case.dtype, geometry);
        EXPECT_EQ(report.path, TakeAlongAxisBackwardPath::BlockSums);
        EXPECT_EQ(report.block_x, 128U);
        EXPECT_EQ(report.block_fibers, test_case.block_fibers);
        EXPECT_EQ(report.grid_x, static_cast<uint32_t>((geometry.outer + test_case.block_fibers - 1) / test_case.block_fibers));
        EXPECT_EQ(report.dynamic_shared_bytes, static_cast<int>(test_case.block_fibers * gather.source_length * sizeof(float)));
        EXPECT_GE(report.blocks_per_multiprocessor, 1);
        EXPECT_EQ(report.zero_fill_grid_x, 0U);
        EXPECT_EQ(report.finish_grid_x, 0U);
        EXPECT_EQ(report.scratch_bytes, 0U);
        EXPECT_TRUE(report.packet_stores);
        EXPECT_TRUE(report.packet_entries);
        EXPECT_EQ(takeAlongAxisBackwardScratchBytes(geometry, test_case.dtype), 0U);

        launchTakeAlongAxisBackward(grad.getMemPtr(),
                                    test_case.dtype,
                                    indices.getMemPtr(),
                                    DataType::UINT32,
                                    result.getMemPtr(),
                                    test_case.dtype,
                                    geometry,
                                    nullptr,
                                    stream.getStream());
        stream.synchronize();
        const std::vector<float> got = copyGpuTensorAsFloat(result, stream);
        const std::vector<float> reference =
            asStored(referenceGradient(copyGpuTensorAsFloat(grad, stream), index_values, geometry), result_dims, test_case.dtype, stream);
        expectSameBits(got, reference);
        expectSameBits(
            got, gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, result_dims, test_case.dtype, geometry, stream));
    }
}

// Where BlockSums cannot run, forcing it gives the FiberWalk: a fiber longer than a block's shared memory, along any
// axis. At exactly 12288 elements a block owns one fiber; or, along a middle axis with an inner of a 64-byte line of
// the result, that line of 16 fibers and 768 of their elements, in 16 tiles.
TEST(TakeAlongAxisBackwardKernel, BlockSumsWhereItCannotRunIsTheFiberWalk) {
    REQUIRE_CUDA_DEVICE();
    void* const aligned = reinterpret_cast<void*>(uintptr_t{4096});
    const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::BlockSums);
    const auto report = [aligned](const std::vector<uint64_t>& indices_dims, uint64_t source_length) {
        return describeTakeAlongAxisBackwardLaunch(
            DataType::FP32, DataType::UINT32, aligned, DataType::FP32, takeAlongAxisBackwardGeometry(indices_dims, 1, source_length));
    };
    EXPECT_EQ(report({4, 8, 16}, 12289).path, TakeAlongAxisBackwardPath::FiberWalk);
    EXPECT_EQ(report({64, 8}, 12289).path, TakeAlongAxisBackwardPath::FiberWalk);
    const TakeAlongAxisBackwardLaunchReport one_of_a_row = report({4, 8, 5}, 12288);
    EXPECT_EQ(one_of_a_row.path, TakeAlongAxisBackwardPath::BlockSums);
    EXPECT_EQ(one_of_a_row.block_fibers, 1U);
    EXPECT_EQ(one_of_a_row.grid_x, 20U);
    EXPECT_EQ(one_of_a_row.tiles, 1U);
    EXPECT_EQ(one_of_a_row.dynamic_shared_bytes, 49152);
    const TakeAlongAxisBackwardLaunchReport a_line = report({4, 8, 16}, 12288);
    EXPECT_EQ(a_line.path, TakeAlongAxisBackwardPath::BlockSums);
    EXPECT_EQ(a_line.block_fibers, 16U);
    EXPECT_EQ(a_line.block_rows, 768U);
    EXPECT_EQ(a_line.grid_x, 4U);
    EXPECT_EQ(a_line.tiles, 16U);
    EXPECT_EQ(a_line.dynamic_shared_bytes, 49152);
    const TakeAlongAxisBackwardLaunchReport one = report({64, 8}, 12288);
    EXPECT_EQ(one.path, TakeAlongAxisBackwardPath::BlockSums);
    EXPECT_EQ(one.block_fibers, 1U);
    EXPECT_EQ(one.grid_x, 64U);
    EXPECT_EQ(one.dynamic_shared_bytes, 49152);
    // Short fibers: a thread a fiber, 128 a block.
    const TakeAlongAxisBackwardLaunchReport many = report({1000, 8}, 64);
    EXPECT_EQ(many.block_fibers, 128U);
    EXPECT_EQ(many.grid_x, 8U);
    EXPECT_EQ(many.dynamic_shared_bytes, 128 * 64 * 4);
}

// Gathers along an axis that is not the last, for the BlockSums path there. A block owns consecutive inner positions
// of one outer position: as many as have their whole fibers fit (12288 / source_length, at most 128), rounded down
// to whole 64-byte lines of the result; or a line of them and the rows in tiles where fewer than a line fit; or,
// with an inner shorter than a line, all of it or whole 16-byte stores of it:
// - a whole inner of 11, 7 and 37 (the leading axis: one outer position), whose rows start in every place of a store;
// - an inner of 300 by fibers of 100: 112, 96 or 64 fibers a block by the result's type, the last block short;
// - an inner of 70 by fibers of 819: 16, 32 or 64 fibers a block in 2, 3 or 5 tiles of rows (the last tile a row
//   short for FP32 and FP8), the last block short and no row starting on a line;
// - 77 entries a fiber, walked in batches (32, or 16 of 64-bit indices), then four at a time, then one;
// - one fiber a block (12288 elements), and two (5000) with a last block of one;
// - an inner of 256 by fibers of 300: 32 fibers a block, or for an FP8 result 64 in 2 tiles.
const std::vector<GatherCase>& innerAxisCases() {
    static const std::vector<GatherCase> cases = {
        {{7, 5, 11}, 1, 6},   {{3, 4, 5, 7}, 2, 9}, {{5, 37}, 0, 4},      {{2, 23, 300}, 1, 100}, {{3, 9, 70}, 1, 819},
        {{2, 77, 64}, 1, 40}, {{2, 3, 5}, 1, 12288}, {{1, 2, 3}, 1, 5000}, {{2, 40, 256}, 1, 300},
    };
    return cases;
}

// Every type on BlockSums along an axis that is not the last against Compare, to the bit, signs of zero included:
// ordinary gradients and indices (some out of range) and the awkward ones (zeros, cancelling repeats, values that
// round to zero).
TEST(TakeAlongAxisBackwardKernel, BlockSumsAlongAnotherAxisGiveTheComparePathsBits) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    uint32_t seed = 2100;
    uint32_t launches_in_tiles = 0;
    for (const GatherCase& gather : innerAxisCases()) {
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        ASSERT_GT(geometry.inner, 1U);
        const uint64_t entries = geometry.outer * geometry.index_count * geometry.inner;
        const std::vector<uint64_t> result_dims = resultDims(gather);

        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            for (const bool awkward : {false, true}) {
                const std::vector<uint64_t> index_values = awkward ? crowdedIndices(entries, gather.source_length, ++seed)
                                                                   : testIndices(entries, gather.source_length, index_dtype, ++seed);
                const std::vector<float> grad_values = awkward ? awkwardGradients(entries, seed) : testGradients(entries);
                Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);

                for (const DataType grad_dtype : {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                    Tensor grad = makeGpuTensor(grad_values, gather.indices_dims, stream, grad_dtype);
                    for (const DataType result_dtype :
                         {DataType::FP32, DataType::FP16, DataType::BF16, DataType::FP8_E4M3, DataType::FP8_E5M2}) {
                        SCOPED_TRACE(describe(gather, grad_dtype, result_dtype, index_dtype) + (awkward ? ", awkward" : ""));
                        const std::vector<float> compared = gradientOnPath(
                            TakeAlongAxisBackwardPath::Compare, grad, indices, result_dims, result_dtype, geometry, stream);
                        TakeAlongAxisBackwardLaunchReport report;
                        {
                            const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::BlockSums);
                            report = describeTakeAlongAxisBackwardLaunch(grad_dtype, index_dtype, grad.getMemPtr(), result_dtype, geometry);
                        }
                        ASSERT_EQ(report.path, TakeAlongAxisBackwardPath::BlockSums);
                        ASSERT_EQ(report.tiles > 1, report.block_rows < gather.source_length);
                        launches_in_tiles += report.tiles > 1 ? 1 : 0;
                        expectSameBits(gradientOnPath(TakeAlongAxisBackwardPath::BlockSums, grad, indices, result_dims, result_dtype,
                                                      geometry, stream),
                                       compared);
                    }
                }
            }
        }
    }
    // [3, 819, 70] for every result type, and [2, 300, 256] for the FP8 ones.
    EXPECT_EQ(launches_in_tiles, 2U * 2U * 5U * (5U + 2U));
}

// What a BlockSums block owns along an axis that is not the last, by the result's type: the launch's report for
// [16, K, 512], whose inner is a whole number of lines of every type.
TEST(TakeAlongAxisBackwardKernel, BlockSumsAlongAnotherAxisOwnsRowsOfTheResult) {
    REQUIRE_CUDA_DEVICE();
    void* const aligned = reinterpret_cast<void*>(uintptr_t{4096});
    const auto report = [aligned](uint64_t source_length, DataType dtype) {
        const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::BlockSums);
        return describeTakeAlongAxisBackwardLaunch(
            dtype, DataType::UINT32, aligned, dtype, takeAlongAxisBackwardGeometry({16, 16, 512}, 1, source_length));
    };
    struct Expected {
        uint64_t source_length;
        DataType dtype;
        uint32_t block_fibers;
        uint32_t block_rows;
        uint32_t tiles;
    };
    const std::vector<Expected> expectations = {
        // 96 fibers of 128 elements fit: whole lines of FP32 (16 elements) and BF16 (32); 64 of FP8's 64.
        {128, DataType::FP32, 96, 128, 1},
        {128, DataType::BF16, 96, 128, 1},
        {128, DataType::FP8_E4M3, 64, 128, 1},
        // 15 fibers of 819 fit, less than a line: a line of fibers, and the rows in tiles of at most 12288 over
        // that many.
        {819, DataType::FP32, 16, 410, 2},
        {819, DataType::BF16, 32, 273, 3},
        {819, DataType::FP8_E4M3, 64, 164, 5},
    };
    for (const Expected& expected : expectations) {
        SCOPED_TRACE("source_length " + std::to_string(expected.source_length) + ", " +
                     std::to_string(TensorDescriptor::getArraySizeInBytes(1, expected.dtype)) + "-byte result");
        const TakeAlongAxisBackwardLaunchReport got = report(expected.source_length, expected.dtype);
        EXPECT_EQ(got.path, TakeAlongAxisBackwardPath::BlockSums);
        EXPECT_EQ(got.block_x, 128U);
        EXPECT_EQ(got.block_fibers, expected.block_fibers);
        EXPECT_EQ(got.block_rows, expected.block_rows);
        EXPECT_EQ(got.tiles, expected.tiles);
        EXPECT_EQ(got.grid_x, 16U * ((512U + expected.block_fibers - 1) / expected.block_fibers));
        EXPECT_EQ(got.dynamic_shared_bytes, static_cast<int>(expected.block_fibers * expected.block_rows * sizeof(float)));
        EXPECT_GE(got.blocks_per_multiprocessor, 1);
        EXPECT_TRUE(got.packet_stores);
        EXPECT_FALSE(got.packet_entries);
        EXPECT_EQ(got.zero_fill_grid_x, 0U);
        EXPECT_EQ(got.finish_grid_x, 0U);
    }
    // An inner shorter than a line cannot have whole-line rows: the whole fibers that fit, in whole 16-byte stores.
    // And a last-axis launch reports its whole fibers as its rows.
    const detail::ScopedTakeAlongAxisBackwardPath forced(TakeAlongAxisBackwardPath::BlockSums);
    const TakeAlongAxisBackwardLaunchReport short_inner = describeTakeAlongAxisBackwardLaunch(
        DataType::BF16, DataType::UINT32, aligned, DataType::BF16, takeAlongAxisBackwardGeometry({4, 8, 24}, 1, 819));
    EXPECT_EQ(short_inner.block_fibers, 8U);
    EXPECT_EQ(short_inner.block_rows, 819U);
    EXPECT_EQ(short_inner.tiles, 1U);
    const TakeAlongAxisBackwardLaunchReport last_axis = describeTakeAlongAxisBackwardLaunch(
        DataType::BF16, DataType::UINT32, aligned, DataType::BF16, takeAlongAxisBackwardGeometry({64, 8}, 1, 819));
    EXPECT_EQ(last_axis.block_fibers, 15U);
    EXPECT_EQ(last_axis.block_rows, 819U);
    EXPECT_EQ(last_axis.tiles, 1U);
}

// Entries read four a load into FP32 sums are added four at a time: the elements read together, then each entry
// added to the latest sum of its element. Every way four indices can repeat or be out of range: 625 fibers of four
// entries, fiber f's indices the base-5 digits of f, where 4 is past the 4 source elements. The gradients
// (1e8, 1, -1e8, 1) give a different FP32 sum for every order and grouping of the additions an element gets:
// all four to one element are ((1e8 + 1) - 1e8) + 1 = 1. BlockSums and the FiberWalk against Compare and the
// reference, for both index types; and the same indices with 12 entries a fiber, so repeats also cross groups.
TEST(TakeAlongAxisBackwardKernel, FourEntriesAddedTogetherAddTheirRepeatsInIndexOrder) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    for (const uint64_t index_count : {uint64_t{4}, uint64_t{12}}) {
        const GatherCase gather{{625, index_count}, 1, 4};
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = 625 * index_count;
        std::vector<uint64_t> index_values(entries);
        std::vector<float> grad_values(entries);
        for (uint64_t f = 0; f < 625; ++f) {
            for (uint64_t j = 0; j < index_count; ++j) {
                // Entries 0 to 3 are f's digits; 4 to 7 the digits reversed; 8 to 11 the digits again.
                const uint64_t digit = (j / 4) % 2 == 0 ? j % 4 : 3 - j % 4;
                uint64_t value = f;
                for (uint64_t d = 0; d < digit; ++d) {
                    value /= 5;
                }
                index_values[f * index_count + j] = value % 5;
                grad_values[f * index_count + j] = j % 4 == 0 ? 1.0e8f : j % 4 == 2 ? -1.0e8f : 1.0f;
            }
        }
        const std::vector<float> reference = referenceGradient(grad_values, index_values, geometry);
        if (index_count == 4) {
            // Fiber 0: every entry to element 0.
            ASSERT_EQ(reference[0], 1.0f);
        }
        Tensor grad = makeGpuTensor(grad_values, gather.indices_dims, stream);
        for (const DataType index_dtype : {DataType::UINT32, DataType::UINT64}) {
            SCOPED_TRACE(describe(gather, DataType::FP32, DataType::FP32, index_dtype));
            Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream, index_dtype);
            const std::vector<float> compared =
                gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, {625, 4}, DataType::FP32, geometry, stream);
            expectSameBits(compared, reference);
            expectSameBits(
                gradientOnPath(TakeAlongAxisBackwardPath::BlockSums, grad, indices, {625, 4}, DataType::FP32, geometry, stream),
                compared);
            expectSameBits(
                gradientOnPath(TakeAlongAxisBackwardPath::FiberWalk, grad, indices, {625, 4}, DataType::FP32, geometry, stream),
                compared);
        }
    }
}

// Shapes along a middle axis that the launch takes BlockSums for by itself: 16 of 128 along the middle of a BF16
// [16, 128, 512] (96 fibers a block, one tile); 24 of 819 of a BF16 [4, 819, 64] (a line of 32 fibers, 3 tiles); and
// 300 of 256 of an FP8 [8, 256, 64], more entries than the FiberWalk could number in an FP8 element (a line of 64
// fibers, 2 tiles). One launch, no scratch; against the reference and the Compare path.
TEST(TakeAlongAxisBackwardKernel, AGatherAlongAMiddleAxisTakesBlockSums) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    struct Case {
        GatherCase gather;
        DataType dtype;
        uint32_t block_fibers;
        uint32_t block_rows;
        uint32_t tiles;
    };
    const std::vector<Case> cases = {
        {{{16, 16, 512}, 1, 128}, DataType::BF16, 96, 128, 1},
        {{{4, 24, 64}, 1, 819}, DataType::BF16, 32, 273, 3},
        {{{8, 300, 64}, 1, 256}, DataType::FP8_E4M3, 64, 128, 2},
    };
    uint32_t seed = 2300;
    for (const Case& test_case : cases) {
        const GatherCase& gather = test_case.gather;
        SCOPED_TRACE(describe(gather, test_case.dtype, test_case.dtype, DataType::UINT32));
        const TakeAlongAxisBackwardGeometry geometry =
            takeAlongAxisBackwardGeometry(gather.indices_dims, gather.axis, gather.source_length);
        const uint64_t entries = geometry.outer * geometry.index_count * geometry.inner;
        const std::vector<uint64_t> result_dims = resultDims(gather);
        const std::vector<uint64_t> index_values = testIndices(entries, gather.source_length, DataType::UINT32, ++seed);
        Tensor indices = makeGpuUnsignedTensor(index_values, gather.indices_dims, stream);
        Tensor grad = makeGpuTensor(testGradients(entries), gather.indices_dims, stream, test_case.dtype);
        Tensor result = makeGpuTensor(std::vector<float>(geometry.output_numel, 3.0f), result_dims, stream, test_case.dtype);

        const TakeAlongAxisBackwardLaunchReport report = describeTakeAlongAxisBackwardLaunch(
            test_case.dtype, DataType::UINT32, result.getMemPtr(), test_case.dtype, geometry);
        EXPECT_EQ(report.path, TakeAlongAxisBackwardPath::BlockSums);
        EXPECT_EQ(report.block_x, 128U);
        EXPECT_EQ(report.block_fibers, test_case.block_fibers);
        EXPECT_EQ(report.block_rows, test_case.block_rows);
        EXPECT_EQ(report.tiles, test_case.tiles);
        EXPECT_EQ(report.grid_x,
                  static_cast<uint32_t>(geometry.outer * ((geometry.inner + test_case.block_fibers - 1) / test_case.block_fibers)));
        EXPECT_EQ(report.dynamic_shared_bytes, static_cast<int>(test_case.block_fibers * test_case.block_rows * sizeof(float)));
        EXPECT_EQ(report.zero_fill_grid_x, 0U);
        EXPECT_EQ(report.finish_grid_x, 0U);
        EXPECT_EQ(report.scratch_bytes, 0U);
        EXPECT_TRUE(report.packet_stores);
        EXPECT_FALSE(report.packet_entries);
        EXPECT_EQ(takeAlongAxisBackwardScratchBytes(geometry, test_case.dtype), 0U);

        launchTakeAlongAxisBackward(grad.getMemPtr(),
                                    test_case.dtype,
                                    indices.getMemPtr(),
                                    DataType::UINT32,
                                    result.getMemPtr(),
                                    test_case.dtype,
                                    geometry,
                                    nullptr,
                                    stream.getStream());
        stream.synchronize();
        const std::vector<float> got = copyGpuTensorAsFloat(result, stream);
        const std::vector<float> reference =
            asStored(referenceGradient(copyGpuTensorAsFloat(grad, stream), index_values, geometry), result_dims, test_case.dtype, stream);
        expectSameBits(got, reference);
        expectSameBits(
            got, gradientOnPath(TakeAlongAxisBackwardPath::Compare, grad, indices, result_dims, test_case.dtype, geometry, stream));
    }
}

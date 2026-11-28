// launchSegmentedBroadcast (the SEGMENTED_BROADCAST stage: the backward of segmented sum / mean) against a host
// reference, bit for bit: every float dtype, UINT32 and UINT64 offsets, with and without normalization, row widths that
// give every packet size (1 to 16 bytes) and rows wider than one block (column strips), one long segment, a few long
// ones, many short ones with empty segments, offsets that start past row 0, and capacity past the active rows. Bytes
// outside the active rows must keep their poison.

#include "Utilities/Expression/SegmentedBroadcastKernel.h"

#include "Utilities/Common/LowPrecisionFloat.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

bool hasCudaSb() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

constexpr uint8_t kPoison = 0xA5;

uint32_t bytesOf(DataType t) {
    switch (t) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
            return 4;
        default:
            return 8;
    }
}

const char* nameOf(DataType t) {
    switch (t) {
        case DataType::FP8_E4M3:
            return "fp8e4m3";
        case DataType::FP8_E5M2:
            return "fp8e5m2";
        case DataType::FP16:
            return "fp16";
        case DataType::BF16:
            return "bf16";
        case DataType::FP32:
            return "fp32";
        default:
            return "fp64";
    }
}

float pseudo(uint64_t seed, uint64_t i) {
    uint64_t h = (seed + 1) * 0x9E3779B97F4A7C15ULL + i * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 29;
    return static_cast<float>(h >> 40) * 0x1p-23f - 1.0f;  // [-1, 1)
}

// Element i of the per-segment values, stored in the dtype (finite, so NaN payloads never enter the comparison).
void storeValue(DataType t, uint64_t i, uint8_t* out) {
    const float v = 8.0f * pseudo(7, i);
    switch (t) {
        case DataType::FP8_E4M3: {
            const __nv_fp8_e4m3 e = ThorLowPrecision::toFp8E4M3Satfinite(v);
            std::memcpy(out, &e, 1);
            break;
        }
        case DataType::FP8_E5M2: {
            const __nv_fp8_e5m2 e = ThorLowPrecision::toFp8E5M2Satfinite(v);
            std::memcpy(out, &e, 1);
            break;
        }
        case DataType::FP16: {
            const __half e = __float2half_rn(v);
            std::memcpy(out, &e, 2);
            break;
        }
        case DataType::BF16: {
            const __nv_bfloat16 e = __float2bfloat16(v);
            std::memcpy(out, &e, 2);
            break;
        }
        case DataType::FP32:
            std::memcpy(out, &v, 4);
            break;
        default: {
            const double e = static_cast<double>(v) + 0x1p-40 * pseudo(8, i);
            std::memcpy(out, &e, 8);
            break;
        }
    }
}

// One element divided by the segment length as the kernel does it: in FP32 for the float formats (FP8 through half),
// rounded back once; in FP64 for FP64.
void normalizeValue(DataType t, const uint8_t* in, uint64_t length, uint8_t* out) {
    switch (t) {
        case DataType::FP8_E4M3: {
            __nv_fp8_e4m3 e;
            std::memcpy(&e, in, 1);
            e = ThorLowPrecision::toFp8E4M3Satfinite(__half2float(__half(e)) / static_cast<float>(length));
            std::memcpy(out, &e, 1);
            break;
        }
        case DataType::FP8_E5M2: {
            __nv_fp8_e5m2 e;
            std::memcpy(&e, in, 1);
            e = ThorLowPrecision::toFp8E5M2Satfinite(__half2float(__half(e)) / static_cast<float>(length));
            std::memcpy(out, &e, 1);
            break;
        }
        case DataType::FP16: {
            __half e;
            std::memcpy(&e, in, 2);
            e = __float2half_rn(__half2float(e) / static_cast<float>(length));
            std::memcpy(out, &e, 2);
            break;
        }
        case DataType::BF16: {
            __nv_bfloat16 e;
            std::memcpy(&e, in, 2);
            e = __float2bfloat16(__bfloat162float(e) / static_cast<float>(length));
            std::memcpy(out, &e, 2);
            break;
        }
        case DataType::FP32: {
            float e;
            std::memcpy(&e, in, 4);
            e = e / static_cast<float>(length);
            std::memcpy(out, &e, 4);
            break;
        }
        default: {
            double e;
            std::memcpy(&e, in, 8);
            e = e / static_cast<double>(length);
            std::memcpy(out, &e, 8);
            break;
        }
    }
}

Tensor deviceTensor(DataType t, const std::vector<uint64_t>& dims) {
    return Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), TensorDescriptor(t, dims));
}

void uploadBytes(Tensor& device, const void* bytes, Stream& stream) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), device.getDescriptor());
    std::memcpy(host.getMemPtr(), bytes, host.getArraySizeInBytes());
    device.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<uint8_t> downloadBytes(const Tensor& device, Stream& stream) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    const uint8_t* p = static_cast<const uint8_t*>(host.getMemPtr());
    return {p, p + host.getArraySizeInBytes()};
}

// Segment lengths -> offsets starting at `first`.
std::vector<uint64_t> offsetsOf(uint64_t first, const std::vector<uint64_t>& lengths) {
    std::vector<uint64_t> offsets{first};
    for (const uint64_t length : lengths) offsets.push_back(offsets.back() + length);
    return offsets;
}

void check(DataType t, uint64_t width, const std::vector<uint64_t>& offsets, uint64_t capacity, bool normalize, bool offsets64,
           Stream& stream) {
    const uint64_t segments = offsets.size() - 1;
    const uint64_t es = bytesOf(t);
    const uint64_t rowBytes = width * es;
    const std::string what = std::string(nameOf(t)) + " width " + std::to_string(width) + " segments " + std::to_string(segments) +
                             " first " + std::to_string(offsets.front()) + " end " + std::to_string(offsets.back()) + " capacity " +
                             std::to_string(capacity) + (normalize ? " normalized" : "") + (offsets64 ? " u64" : " u32");
    ASSERT_LE(offsets.back(), capacity) << what;

    std::vector<uint8_t> values(segments * rowBytes);
    for (uint64_t i = 0; i < segments * width; ++i) storeValue(t, i, values.data() + i * es);
    Tensor valuesDevice = deviceTensor(t, {segments, width});
    uploadBytes(valuesDevice, values.data(), stream);

    Tensor offsetsDevice = deviceTensor(offsets64 ? DataType::UINT64 : DataType::UINT32, {segments + 1});
    if (offsets64) {
        uploadBytes(offsetsDevice, offsets.data(), stream);
    } else {
        std::vector<uint32_t> narrow(offsets.begin(), offsets.end());
        uploadBytes(offsetsDevice, narrow.data(), stream);
    }

    Tensor output = deviceTensor(t, {capacity, width});
    ASSERT_EQ(cudaMemsetAsync(output.getMemPtr(), kPoison, output.getArraySizeInBytes(), stream.getStream()), cudaSuccess);
    launchSegmentedBroadcast(valuesDevice, offsetsDevice, output, normalize, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.getStream()), cudaSuccess) << what;
    const std::vector<uint8_t> got = downloadBytes(output, stream);

    std::vector<uint8_t> want(capacity * rowBytes, kPoison);
    for (uint64_t s = 0; s < segments; ++s) {
        const uint64_t length = offsets[s + 1] - offsets[s];
        for (uint64_t r = offsets[s]; r < offsets[s + 1]; ++r) {
            for (uint64_t j = 0; j < width; ++j) {
                const uint8_t* in = values.data() + (s * width + j) * es;
                uint8_t* out = want.data() + (r * width + j) * es;
                if (normalize) {
                    normalizeValue(t, in, length, out);
                } else {
                    std::memcpy(out, in, es);
                }
            }
        }
    }
    uint64_t mismatches = 0;
    uint64_t first = 0;
    for (uint64_t i = 0; i < want.size(); ++i) {
        if (want[i] != got[i]) {
            if (mismatches == 0) first = i;
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u) << what << ": first mismatched byte " << first << " (row " << first / rowBytes << ")";
}

const std::vector<DataType> kDtypes{DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16, DataType::FP32, DataType::FP64};

}  // namespace

// Widths chosen per dtype so that the row bytes give every packet size and rows of several column strips.
TEST(SegmentedBroadcastKernel, MatchesReferenceAcrossDtypesWidthsAndLayouts) {
    if (!hasCudaSb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    const std::vector<std::vector<uint64_t>> layouts{
        {700},                                // one long segment
        {300, 0, 451, 129},                   // a few long ones, one empty
        {3, 0, 1, 17, 0, 0, 5, 2, 9, 1, 33},  // short and empty
    };
    for (const DataType t : kDtypes) {
        const uint64_t es = bytesOf(t);
        std::vector<uint64_t> widths{1, 3, 5};
        for (const uint64_t bytes : {2ULL, 4ULL, 8ULL, 16ULL, 48ULL, 4096ULL, 8200ULL}) {
            if (bytes >= es && bytes % es == 0) widths.push_back(bytes / es);
        }
        for (const uint64_t width : widths) {
            for (const auto& lengths : layouts) {
                for (const bool normalize : {false, true}) {
                    const std::vector<uint64_t> offsets = offsetsOf(0, lengths);
                    check(t, width, offsets, offsets.back(), normalize, (width & 1) != 0, stream);
                }
            }
        }
    }
}

TEST(SegmentedBroadcastKernel, OffsetsPastRowZeroAndCapacityPastTheActiveRows) {
    if (!hasCudaSb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    for (const DataType t : {DataType::FP8_E4M3, DataType::BF16, DataType::FP32}) {
        for (const bool offsets64 : {false, true}) {
            check(t, 64, offsetsOf(11, {5, 0, 40, 1}), 120, true, offsets64, stream);
            check(t, 7, offsetsOf(3, {1000, 2}), 1500, false, offsets64, stream);
            check(t, 4096 / bytesOf(t), offsetsOf(0, {9, 0, 0, 23}), 4096, true, offsets64, stream);
        }
    }
}

TEST(SegmentedBroadcastKernel, ManySegmentsAndNoActiveRows) {
    if (!hasCudaSb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    std::vector<uint64_t> lengths;
    for (uint64_t s = 0; s < 3000; ++s) lengths.push_back(s % 5 == 0 ? 0 : 1 + (s * 2654435761ULL) % 13);
    for (const DataType t : {DataType::FP16, DataType::FP32}) {
        for (const uint64_t width : {1ULL, 24ULL, 1000ULL}) {
            const std::vector<uint64_t> offsets = offsetsOf(0, lengths);
            check(t, width, offsets, offsets.back() + 17, true, false, stream);
        }
        // Every segment empty: nothing is written.
        check(t, 8, std::vector<uint64_t>(65, 4), 32, true, true, stream);
    }
}

// Many segments: 70000 of 0-3 rows (a long search for each block's first segment), and one row every 50 of 100000
// segments (thousands of empty segments inside a chunk, which each thread walks past).
TEST(SegmentedBroadcastKernel, SearchRoundsAndChunksOverManyEmptySegments) {
    if (!hasCudaSb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    std::vector<uint64_t> shortRows;
    for (uint64_t s = 0; s < 70000; ++s) shortRows.push_back(((s * 2654435761ULL) >> 7) % 4);
    std::vector<uint64_t> sparseRows;
    for (uint64_t s = 0; s < 100000; ++s) sparseRows.push_back(s % 50 == 0 ? 1 + s % 3 : 0);
    for (const bool offsets64 : {false, true}) {
        for (const uint64_t width : {1ULL, 8ULL}) {
            const std::vector<uint64_t> a = offsetsOf(0, shortRows);
            check(DataType::FP32, width, a, a.back() + 5, true, offsets64, stream);
            const std::vector<uint64_t> b = offsetsOf(0, sparseRows);
            check(DataType::BF16, width, b, b.back() + 5, true, offsets64, stream);
        }
    }
}

TEST(SegmentedBroadcastKernel, RejectsBadArguments) {
    if (!hasCudaSb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    Tensor values = deviceTensor(DataType::FP32, {4, 8});
    Tensor offsets = deviceTensor(DataType::UINT32, {5});
    Tensor output = deviceTensor(DataType::FP32, {32, 8});
    Tensor badOffsets = deviceTensor(DataType::INT32, {5});
    EXPECT_THROW(launchSegmentedBroadcast(values, badOffsets, output, false, stream), std::runtime_error);
    Tensor shortOffsets = deviceTensor(DataType::UINT32, {4});
    EXPECT_THROW(launchSegmentedBroadcast(values, shortOffsets, output, false, stream), std::runtime_error);
    Tensor otherDtype = deviceTensor(DataType::FP16, {32, 8});
    EXPECT_THROW(launchSegmentedBroadcast(values, offsets, otherDtype, false, stream), std::runtime_error);
    Tensor otherWidth = deviceTensor(DataType::FP32, {32, 9});
    EXPECT_THROW(launchSegmentedBroadcast(values, offsets, otherWidth, false, stream), std::runtime_error);
    Tensor intValues = deviceTensor(DataType::INT32, {4, 8});
    Tensor intOutput = deviceTensor(DataType::INT32, {32, 8});
    EXPECT_THROW(launchSegmentedBroadcast(intValues, offsets, intOutput, false, stream), std::runtime_error);
}

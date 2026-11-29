// The GPU finite check (launchFiniteCheck, launchRaggedFiniteCheck) against the host rule: exact counts, and as samples
// the lowest flat indices of non-finite elements, in order, with their kinds (what the CPU check reports).

#include "DeepLearning/Implementation/Layers/Utility/FiniteCheckKernel.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"

#include "gtest/gtest.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

uint32_t bytesOf(DataType dataType) {
    switch (dataType) {
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
            return 4;
        case DataType::FP64:
            return 8;
        default:
            return 1;
    }
}

double valueOf(DataType dataType, uint64_t bits) {
    switch (dataType) {
        case DataType::FP16: {
            half value;
            std::memcpy(&value, &bits, 2);
            return static_cast<float>(value);
        }
        case DataType::BF16: {
            __nv_bfloat16 value;
            std::memcpy(&value, &bits, 2);
            return static_cast<float>(value);
        }
        case DataType::FP8_E4M3: {
            __nv_fp8_e4m3 value;
            value.__x = static_cast<__nv_fp8_storage_t>(bits);
            return static_cast<float>(value);
        }
        case DataType::FP8_E5M2: {
            __nv_fp8_e5m2 value;
            value.__x = static_cast<__nv_fp8_storage_t>(bits);
            return static_cast<float>(value);
        }
        case DataType::FP32: {
            float value;
            std::memcpy(&value, &bits, 4);
            return value;
        }
        default: {
            double value;
            std::memcpy(&value, &bits, 8);
            return value;
        }
    }
}

FiniteCheckResult hostCheck(DataType dataType, const std::vector<uint64_t>& values, uint64_t checked, uint32_t maxReported) {
    FiniteCheckResult result{};
    result.checkedElements = checked;
    for (uint64_t i = 0; i < checked; ++i) {
        const double value = valueOf(dataType, values[i]);
        FiniteCheckSampleKind kind = FiniteCheckSampleKind::NONE;
        if (std::isnan(value)) {
            ++result.nanCount;
            kind = FiniteCheckSampleKind::NAN_VALUE;
        } else if (std::isinf(value)) {
            if (value < 0) {
                ++result.negativeInfinityCount;
                kind = FiniteCheckSampleKind::NEGATIVE_INFINITY;
            } else {
                ++result.positiveInfinityCount;
                kind = FiniteCheckSampleKind::POSITIVE_INFINITY;
            }
        }
        if (kind == FiniteCheckSampleKind::NONE) continue;
        if (result.totalNonFinite < maxReported) {
            result.flatIndices[result.totalNonFinite] = i;
            result.kinds[result.totalNonFinite] = static_cast<uint32_t>(kind);
        }
        ++result.totalNonFinite;
    }
    return result;
}

uint64_t nextRandom(uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state >> 11;
}

uint64_t randomBits(DataType dataType, uint64_t& state) {
    const uint32_t bytes = bytesOf(dataType);
    uint64_t bits = nextRandom(state) ^ (nextRandom(state) << 40);
    return bytes == 8 ? bits : bits & ((1ULL << (8 * bytes)) - 1);
}

uint64_t randomFinite(DataType dataType, uint64_t& state) {
    for (;;) {
        const uint64_t bits = randomBits(dataType, state);
        if (std::isfinite(valueOf(dataType, bits))) return bits;
    }
}

uint64_t randomNonFinite(DataType dataType, uint64_t& state) {
    for (;;) {
        const uint64_t bits = randomBits(dataType, state);
        if (!std::isfinite(valueOf(dataType, bits))) return bits;
        // Random bits are rarely non-finite in the wide formats: force the exponent field to all ones.
        const uint32_t bytes = bytesOf(dataType);
        const uint64_t exponent = bytes == 8 ? 0x7FF0000000000000ULL : bytes == 4 ? 0x7F800000ULL
                                  : dataType == DataType::BF16 ? 0x7F80ULL : dataType == DataType::FP16 ? 0x7C00ULL
                                  : dataType == DataType::FP8_E5M2 ? 0x7CULL : 0x7FULL;
        const uint64_t forced = bits | exponent;
        if (!std::isfinite(valueOf(dataType, forced))) return forced;
    }
}

struct DeviceBuffer {
    uint8_t* base = nullptr;
    explicit DeviceBuffer(uint64_t bytes) { CUDA_CHECK(cudaMalloc(&base, bytes)); }
    ~DeviceBuffer() { cudaFree(base); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Runs the GPU check on `values` placed `offset` elements past a 256-byte boundary (ragged when activeCount is given).
FiniteCheckResult gpuCheck(DataType dataType,
                           const std::vector<uint64_t>& values,
                           uint32_t offset,
                           uint32_t maxReported,
                           Stream& stream,
                           const uint64_t* rawActiveValues = nullptr,
                           uint64_t elementsPerValue = 1,
                           bool activeCount64 = false) {
    const uint32_t bytes = bytesOf(dataType);
    std::vector<uint8_t> host((values.size() + offset) * bytes);
    for (uint64_t i = 0; i < values.size(); ++i) std::memcpy(host.data() + (offset + i) * bytes, &values[i], bytes);
    DeviceBuffer data(host.size() + 16);
    DeviceBuffer resultBuffer(sizeof(FiniteCheckResult));
    FiniteCheckResult* deviceResult = reinterpret_cast<FiniteCheckResult*>(resultBuffer.base);
    DeviceBuffer workspace(finiteCheckWorkspaceBytes());
    cudaStream_t s = stream.getStream();
    CUDA_CHECK(cudaMemcpyAsync(data.base, host.data(), host.size(), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemsetAsync(deviceResult, 0, sizeof(FiniteCheckResult), s));
    const uint8_t* first = data.base + static_cast<uint64_t>(offset) * bytes;
    if (rawActiveValues == nullptr) {
        launchFiniteCheck(first, dataType, values.size(), maxReported, deviceResult, stream);
    } else {
        DeviceBuffer count(8);
        const uint32_t count32 = static_cast<uint32_t>(*rawActiveValues);
        CUDA_CHECK(cudaMemcpyAsync(count.base, activeCount64 ? static_cast<const void*>(rawActiveValues) : static_cast<const void*>(&count32),
                                   activeCount64 ? 8 : 4, cudaMemcpyHostToDevice, s));
        launchRaggedFiniteCheck(first, dataType, count.base, activeCount64 ? DataType::UINT64 : DataType::UINT32,
                                values.size() / elementsPerValue, elementsPerValue, maxReported, deviceResult, stream);
        stream.synchronize();
    }
    FiniteCheckResult result{};
    CUDA_CHECK(cudaMemcpyAsync(&result, deviceResult, sizeof(FiniteCheckResult), cudaMemcpyDeviceToHost, s));
    stream.synchronize();
    finishFiniteCheck(result, first, dataType, workspace.base, maxReported, stream);
    return result;
}

void expectSameReport(const FiniteCheckResult& got, const FiniteCheckResult& want, uint32_t maxReported, const std::string& what) {
    EXPECT_EQ(got.checkedElements, want.checkedElements) << what;
    EXPECT_EQ(got.totalNonFinite, want.totalNonFinite) << what;
    EXPECT_EQ(got.nanCount, want.nanCount) << what;
    EXPECT_EQ(got.positiveInfinityCount, want.positiveInfinityCount) << what;
    EXPECT_EQ(got.negativeInfinityCount, want.negativeInfinityCount) << what;
    const uint64_t reported = std::min<uint64_t>(want.totalNonFinite, maxReported);
    for (uint64_t i = 0; i < reported; ++i) {
        EXPECT_EQ(got.flatIndices[i], want.flatIndices[i]) << what << " sample " << i;
        EXPECT_EQ(got.kinds[i], want.kinds[i]) << what << " sample " << i;
    }
}

const std::vector<DataType> kDtypes = {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16, DataType::FP32, DataType::FP64};

}  // namespace

// Sizes from 1 element to several grid passes, every start offset inside a 16-byte packet, none / one / sparse / half
// / all elements non-finite, and 0, 1, 5 and 32 reported samples.
TEST(FiniteCheckKernel, CountsAndLowestSamplesMatchTheHostRule) {
    Stream stream(0);
    uint64_t state = 0xF1417E;
    for (const DataType dataType : kDtypes) {
        const uint32_t packetElements = 16 / bytesOf(dataType);
        for (const uint64_t size : {1ULL, 7ULL, 16ULL, 33ULL, 4097ULL, 300001ULL, 2000003ULL}) {
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<uint64_t> values(size);
                for (uint64_t& v : values) {
                    const bool bad = mode == 4 || (mode == 3 && (nextRandom(state) & 1)) || (mode == 2 && nextRandom(state) % 1000 == 0);
                    v = bad ? randomNonFinite(dataType, state) : randomFinite(dataType, state);
                }
                if (mode == 1) values[nextRandom(state) % size] = randomNonFinite(dataType, state);
                const uint32_t offset = static_cast<uint32_t>(nextRandom(state) % (packetElements + 1));
                const FiniteCheckResult want = hostCheck(dataType, values, size, 32);
                for (const uint32_t maxReported : {0u, 1u, 5u, 32u}) {
                    const FiniteCheckResult got = gpuCheck(dataType, values, offset, maxReported, stream);
                    expectSameReport(got, want, maxReported,
                                     "dtype " + std::to_string(static_cast<int>(dataType)) + " size " + std::to_string(size) + " mode " +
                                         std::to_string(mode) + " offset " + std::to_string(offset) + " k " + std::to_string(maxReported));
                }
            }
        }
    }
}

// Every bit pattern of the 8- and 16-bit formats, shuffled: the bit tests classify each like the value conversion.
TEST(FiniteCheckKernel, ClassifiesEveryNarrowBitPattern) {
    Stream stream(0);
    uint64_t state = 0xB175;
    for (const DataType dataType : {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP16, DataType::BF16}) {
        std::vector<uint64_t> values(bytesOf(dataType) == 1 ? 256 * 64 : 65536);
        for (uint64_t i = 0; i < values.size(); ++i) values[i] = bytesOf(dataType) == 1 ? i % 256 : i;
        for (uint64_t i = values.size() - 1; i > 0; --i) std::swap(values[i], values[nextRandom(state) % (i + 1)]);
        const FiniteCheckResult got = gpuCheck(dataType, values, 0, 32, stream);
        expectSameReport(got, hostCheck(dataType, values, values.size(), 32), 32, "dtype " + std::to_string(static_cast<int>(dataType)));
    }
}

// Only the active prefix counts: non-finite values in the rest of the capacity are ignored, and an active count past
// the capacity checks the whole capacity.
TEST(FiniteCheckKernel, RaggedChecksOnlyTheActivePrefix) {
    Stream stream(0);
    uint64_t state = 0x8A66ED;
    for (const DataType dataType : kDtypes) {
        for (const uint64_t elementsPerValue : {1ULL, 3ULL, 64ULL}) {
            const uint64_t capacity = 2001;
            std::vector<uint64_t> values(capacity * elementsPerValue);
            for (uint64_t& v : values) v = nextRandom(state) % 50 == 0 ? randomNonFinite(dataType, state) : randomFinite(dataType, state);
            for (const uint64_t active : std::vector<uint64_t>{0, 1, 777, capacity, capacity + 5}) {
                for (const bool count64 : {false, true}) {
                    const FiniteCheckResult got = gpuCheck(dataType, values, 1, 32, stream, &active, elementsPerValue, count64);
                    expectSameReport(got, hostCheck(dataType, values, std::min(active, capacity) * elementsPerValue, 32), 32,
                                     "dtype " + std::to_string(static_cast<int>(dataType)) + " epv " + std::to_string(elementsPerValue) +
                                         " active " + std::to_string(active));
                }
            }
        }
    }
}

// A tensor that is all NaN, one whose only non-finite values are at its end, and one with them spread thinly over all of it.
TEST(FiniteCheckKernel, LargeTensorsReportTheLowestIndices) {
    Stream stream(0);
    const uint64_t size = 1ULL << 24;
    std::vector<uint64_t> allNan(size, 0x7F);
    FiniteCheckResult got = gpuCheck(DataType::FP8_E4M3, allNan, 0, 32, stream);
    expectSameReport(got, hostCheck(DataType::FP8_E4M3, allNan, size, 32), 32, "all NaN");

    std::vector<uint64_t> lateInfinity(size, 0x3C00);  // FP16 1.0
    lateInfinity[size - 1] = 0xFC00;
    lateInfinity[size - 3] = 0x7C00;
    got = gpuCheck(DataType::FP16, lateInfinity, 0, 32, stream);
    expectSameReport(got, hostCheck(DataType::FP16, lateInfinity, size, 32), 32, "late infinities");

    // One every 100003 elements: the 32 lowest are spread over about 400 sample chunks, taken by many blocks.
    std::vector<uint64_t> spread(size, 0x3F80);  // BF16 1.0
    for (uint64_t i = 77; i < size; i += 100003) spread[i] = (i / 100003) % 3 == 0 ? 0x7FC1 : (i / 100003) % 3 == 1 ? 0x7F80 : 0xFF80;
    got = gpuCheck(DataType::BF16, spread, 0, 32, stream);
    expectSameReport(got, hostCheck(DataType::BF16, spread, size, 32), 32, "spread");
}

#include "Utilities/TensorOperations/Ragged/RaggedGather.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "gtest/gtest.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                           \
    do {                                                                                                                 \
        int cudaDeviceCountForTest = 0;                                                                                  \
        const cudaError_t cudaStatusForTest = cudaGetDeviceCount(&cudaDeviceCountForTest);                               \
        if (cudaStatusForTest != cudaSuccess || cudaDeviceCountForTest <= 0) {                                            \
            GTEST_SKIP() << "CUDA device is required for RaggedGather kernel tests.";                                   \
        }                                                                                                                \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

template <typename T>
DataType dtypeFor();
template <>
DataType dtypeFor<float>() { return DataType::FP32; }
template <>
DataType dtypeFor<__half>() { return DataType::FP16; }
template <>
DataType dtypeFor<__nv_bfloat16>() { return DataType::BF16; }
template <>
DataType dtypeFor<uint8_t>() { return DataType::UINT8; }
template <>
DataType dtypeFor<uint32_t>() { return DataType::UINT32; }
template <>
DataType dtypeFor<uint64_t>() { return DataType::UINT64; }

template <typename T>
Tensor makeGpuTensor(const std::vector<uint64_t>& dimensions, const std::vector<T>& values, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(dtypeFor<T>(), dimensions));
    if (host.getTotalNumElements() != values.size()) {
        throw std::runtime_error("RaggedGather test tensor value count mismatch.");
    }
    T* hostValues = host.getMemPtr<T>();
    for (size_t i = 0; i < values.size(); ++i) hostValues[i] = values[i];
    Tensor device(gpuPlacement, TensorDescriptor(dtypeFor<T>(), dimensions));
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

template <typename T>
std::vector<T> copyGpuTensor(const Tensor& device, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(dtypeFor<T>(), device.getDimensions()));
    host.copyFromAsync(device, stream);
    stream.synchronize();
    const T* values = host.getMemPtr<T>();
    return std::vector<T>(values, values + host.getTotalNumElements());
}

template <typename SourceOffsetT, typename IndexOffsetT, typename IndexT>
void runForwardBackwardCase() {
    constexpr uint64_t batchSize = 4;
    constexpr uint64_t sourceCapacity = 10;
    constexpr uint64_t indexCapacity = 9;
    constexpr uint64_t width = 2;
    constexpr float outputSentinel = -7001.0F;
    constexpr float gradientSentinel = -8001.0F;
    const float poison = std::numeric_limits<float>::quiet_NaN();

    Stream stream(0);
    // Source rows: [0,1,2], [3,4], [], [5,6,7,8]. Token 9 is inactive poison.
    Tensor sourceOffsets = makeGpuTensor<SourceOffsetT>({batchSize + 1}, {0, 3, 5, 5, 9}, stream);
    std::vector<float> sourceValues(sourceCapacity * width, poison);
    for (uint64_t token = 0; token < 9; ++token) {
        for (uint64_t d = 0; d < width; ++d) sourceValues[token * width + d] = 1000.0F + 10.0F * token + d;
    }
    Tensor source = makeGpuTensor<float>({sourceCapacity, width}, sourceValues, stream);

    // Q rows have lengths [3, 2, 0, 3]. Indices are row-local and include
    // duplicates in rows 0 and 3. Final capacity slot is inactive poison.
    Tensor indexOffsets = makeGpuTensor<IndexOffsetT>({batchSize + 1}, {0, 3, 5, 5, 8}, stream);
    Tensor indices = makeGpuTensor<IndexT>({indexCapacity}, {2, 0, 2, 1, 0, 3, 1, 3, static_cast<IndexT>(999)}, stream);
    Tensor output = makeGpuTensor<float>(
        {indexCapacity, width}, std::vector<float>(indexCapacity * width, outputSentinel), stream);

    launchRaggedGather(source, sourceOffsets, indices, indexOffsets, output, batchSize, stream);
    stream.synchronize();

    const std::vector<float> actual = copyGpuTensor<float>(output, stream);
    const std::vector<uint64_t> expectedSourceTokens{2, 0, 2, 4, 3, 8, 6, 8};
    for (uint64_t outToken = 0; outToken < expectedSourceTokens.size(); ++outToken) {
        for (uint64_t d = 0; d < width; ++d) {
            EXPECT_EQ(actual[outToken * width + d], sourceValues[expectedSourceTokens[outToken] * width + d]);
        }
    }
    for (uint64_t scalar = expectedSourceTokens.size() * width; scalar < actual.size(); ++scalar) {
        EXPECT_EQ(actual[scalar], outputSentinel) << "inactive output scalar " << scalar;
    }

    std::vector<float> upstream(indexCapacity * width, 9999.0F);
    for (uint64_t scalar = 0; scalar < expectedSourceTokens.size() * width; ++scalar) {
        upstream[scalar] = 3000.0F + static_cast<float>(scalar);
    }
    Tensor upstreamGpu = makeGpuTensor<float>({indexCapacity, width}, upstream, stream);
    Tensor sourceGradient = makeGpuTensor<float>(
        {sourceCapacity, width}, std::vector<float>(sourceCapacity * width, gradientSentinel), stream);

    launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, stream);
    stream.synchronize();

    const std::vector<float> gradient = copyGpuTensor<float>(sourceGradient, stream);
    for (uint64_t token = 0; token < 9; ++token) {
        for (uint64_t d = 0; d < width; ++d) {
            float expected = 0.0F;
            for (uint64_t outToken = 0; outToken < expectedSourceTokens.size(); ++outToken) {
                if (expectedSourceTokens[outToken] == token) expected += upstream[outToken * width + d];
            }
            EXPECT_EQ(gradient[token * width + d], expected) << "source token " << token << " component " << d;
        }
    }
    for (uint64_t scalar = 9 * width; scalar < gradient.size(); ++scalar) {
        EXPECT_EQ(gradient[scalar], gradientSentinel) << "inactive source-gradient scalar " << scalar;
    }
}


template <typename SourceOffsetT, typename IndexOffsetT, typename IndexT>
void runWideVectorCase() {
    constexpr uint64_t batchSize = 3;
    constexpr uint64_t sourceCapacity = 10;
    constexpr uint64_t indexCapacity = 16;
    constexpr uint64_t width = 128;
    constexpr float outputSentinel = -9101.0F;
    constexpr float gradientSentinel = -9201.0F;

    Stream stream(0);
    Tensor sourceOffsets = makeGpuTensor<SourceOffsetT>({batchSize + 1}, {0, 3, 7, 9}, stream);
    std::vector<float> sourceValues(sourceCapacity * width, -9999.0F);
    for (uint64_t token = 0; token < 9; ++token) {
        for (uint64_t feature = 0; feature < width; ++feature) {
            sourceValues[token * width + feature] = static_cast<float>(10000 + token * 256 + feature);
        }
    }
    Tensor source = makeGpuTensor<float>({sourceCapacity, width}, sourceValues, stream);

    Tensor indexOffsets = makeGpuTensor<IndexOffsetT>({batchSize + 1}, {0, 5, 11, 15}, stream);
    Tensor indices = makeGpuTensor<IndexT>(
        {indexCapacity},
        {2, 0, 2, 1, 2, 3, 0, 2, 3, 1, 3, 1, 0, 1, 1, static_cast<IndexT>(999)},
        stream);
    const std::vector<uint64_t> expectedSourceTokens{2, 0, 2, 1, 2, 6, 3, 5, 6, 4, 6, 8, 7, 8, 8};

    Tensor output = makeGpuTensor<float>(
        {indexCapacity, width}, std::vector<float>(indexCapacity * width, outputSentinel), stream);
    launchRaggedGather(source, sourceOffsets, indices, indexOffsets, output, batchSize, stream);
    stream.synchronize();

    const std::vector<float> actual = copyGpuTensor<float>(output, stream);
    for (uint64_t outputToken = 0; outputToken < expectedSourceTokens.size(); ++outputToken) {
        for (uint64_t feature = 0; feature < width; ++feature) {
            EXPECT_EQ(actual[outputToken * width + feature],
                      sourceValues[expectedSourceTokens[outputToken] * width + feature]);
        }
    }
    for (uint64_t feature = 0; feature < width; ++feature) {
        EXPECT_EQ(actual[15 * width + feature], outputSentinel);
    }

    std::vector<float> upstream(indexCapacity * width, 7777.0F);
    for (uint64_t outputToken = 0; outputToken < expectedSourceTokens.size(); ++outputToken) {
        for (uint64_t feature = 0; feature < width; ++feature) {
            upstream[outputToken * width + feature] = static_cast<float>(1 + outputToken % 5 + feature % 3);
        }
    }
    Tensor upstreamGpu = makeGpuTensor<float>({indexCapacity, width}, upstream, stream);
    Tensor sourceGradient = makeGpuTensor<float>(
        {sourceCapacity, width}, std::vector<float>(sourceCapacity * width, gradientSentinel), stream);
    launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, stream);
    stream.synchronize();

    const std::vector<float> gradient = copyGpuTensor<float>(sourceGradient, stream);
    for (uint64_t token = 0; token < 9; ++token) {
        for (uint64_t feature = 0; feature < width; ++feature) {
            float expected = 0.0F;
            for (uint64_t outputToken = 0; outputToken < expectedSourceTokens.size(); ++outputToken) {
                if (expectedSourceTokens[outputToken] == token) expected += upstream[outputToken * width + feature];
            }
            EXPECT_EQ(gradient[token * width + feature], expected)
                << "source token " << token << " feature " << feature;
        }
    }
    for (uint64_t feature = 0; feature < width; ++feature) {
        EXPECT_EQ(gradient[9 * width + feature], gradientSentinel);
    }
}


void runBackwardIntermediateLaneGroupCase(uint64_t width) {
    constexpr uint64_t batchSize = 1;
    constexpr uint64_t sourceCapacity = 4;
    constexpr uint64_t indexCapacity = 5;
    constexpr float gradientSentinel = -9301.0F;
    Stream stream(0);

    Tensor sourceOffsets = makeGpuTensor<uint32_t>({2}, {0, 3}, stream);
    Tensor indexOffsets = makeGpuTensor<uint32_t>({2}, {0, 4}, stream);
    Tensor indices = makeGpuTensor<uint32_t>({indexCapacity}, {1, 1, 2, 0, 99}, stream);

    std::vector<float> upstream(indexCapacity * width, 7777.0F);
    for (uint64_t outputToken = 0; outputToken < 4; ++outputToken) {
        for (uint64_t feature = 0; feature < width; ++feature) {
            upstream[outputToken * width + feature] = static_cast<float>(1 + outputToken + feature);
        }
    }
    Tensor upstreamGpu = makeGpuTensor<float>({indexCapacity, width}, upstream, stream);
    Tensor sourceGradient = makeGpuTensor<float>(
        {sourceCapacity, width}, std::vector<float>(sourceCapacity * width, gradientSentinel), stream);

    launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, stream);
    stream.synchronize();
    const std::vector<float> actual = copyGpuTensor<float>(sourceGradient, stream);

    // Output tokens 0/1 both target source token 1, so this also verifies
    // duplicate scatter-add while the trailing feature group is parallelized.
    for (uint64_t feature = 0; feature < width; ++feature) {
        EXPECT_EQ(actual[0 * width + feature], upstream[3 * width + feature]) << "width " << width;
        EXPECT_EQ(actual[1 * width + feature],
                  upstream[0 * width + feature] + upstream[1 * width + feature])
            << "width " << width;
        EXPECT_EQ(actual[2 * width + feature], upstream[2 * width + feature]) << "width " << width;
        EXPECT_EQ(actual[3 * width + feature], gradientSentinel) << "width " << width;
    }
}

template <typename T>
T lowPrecisionValue(float value);

template <>
__half lowPrecisionValue(float value) {
    return __float2half_rn(value);
}

template <>
__nv_bfloat16 lowPrecisionValue(float value) {
    return __float2bfloat16_rn(value);
}

template <typename T>
float lowPrecisionToFloat(T value);

template <>
float lowPrecisionToFloat(__half value) {
    return __half2float(value);
}

template <>
float lowPrecisionToFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename ValueT>
void runLowPrecisionDuplicateBackwardCase() {
    constexpr uint64_t batchSize = 2;
    constexpr uint64_t sourceCapacity = 5;
    constexpr uint64_t indexCapacity = 5;
    constexpr uint64_t width = 3;
    Stream stream(0);

    Tensor sourceOffsets = makeGpuTensor<uint32_t>({3}, {0, 2, 4}, stream);
    Tensor indexOffsets = makeGpuTensor<uint32_t>({3}, {0, 3, 5}, stream);
    Tensor indices = makeGpuTensor<uint32_t>({5}, {1, 1, 0, 0, 0}, stream);

    std::vector<ValueT> upstream(indexCapacity * width);
    for (uint64_t outputToken = 0; outputToken < indexCapacity; ++outputToken) {
        for (uint64_t feature = 0; feature < width; ++feature) {
            upstream[outputToken * width + feature] =
                lowPrecisionValue<ValueT>(static_cast<float>(outputToken + feature + 1));
        }
    }
    Tensor upstreamGpu = makeGpuTensor<ValueT>({indexCapacity, width}, upstream, stream);
    Tensor sourceGradient = makeGpuTensor<ValueT>(
        {sourceCapacity, width}, std::vector<ValueT>(sourceCapacity * width, lowPrecisionValue<ValueT>(7.0F)), stream);

    launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, stream);
    stream.synchronize();
    const std::vector<ValueT> actual = copyGpuTensor<ValueT>(sourceGradient, stream);

    const std::vector<std::vector<uint64_t>> gatheredByToken{{2}, {0, 1}, {3, 4}, {}};
    for (uint64_t sourceToken = 0; sourceToken < 4; ++sourceToken) {
        for (uint64_t feature = 0; feature < width; ++feature) {
            float expected = 0.0F;
            for (uint64_t outputToken : gatheredByToken[sourceToken]) {
                expected += static_cast<float>(outputToken + feature + 1);
            }
            EXPECT_EQ(lowPrecisionToFloat(actual[sourceToken * width + feature]), expected)
                << "source token " << sourceToken << " feature " << feature;
        }
    }
    for (uint64_t feature = 0; feature < width; ++feature) {
        EXPECT_EQ(lowPrecisionToFloat(actual[4 * width + feature]), 7.0F);
    }
}


template <typename T>
uint16_t lowPrecisionBits(T value) {
    uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// One source value gathered 4096 times: one gradient of 1 and 4095 of `small`, a value below half an ulp of 1 in the
// dtype. Rounding once per add (native 16-bit atomics) would leave 1 whatever the order once 1 is in; accumulating in
// FP32 gives the exact sum (it is exact in FP32), stored rounded once. A second, three-wide source value in the same row
// takes the other indices' gradients across the lane group.
template <typename ValueT>
void runRepeatedIndexAccumulatesInFloatCase(float small) {
    constexpr uint64_t repeats = 4096;
    constexpr uint64_t width = 3;
    constexpr uint64_t indexCapacity = repeats + 6;
    Stream stream(0);

    Tensor sourceOffsets = makeGpuTensor<uint32_t>({2}, {0, 2}, stream);
    Tensor indexOffsets = makeGpuTensor<uint32_t>({2}, {0, static_cast<uint32_t>(repeats + 5)}, stream);
    std::vector<uint32_t> indexValues(indexCapacity, 0);
    for (uint64_t k = repeats; k < repeats + 5; ++k) indexValues[k] = 1;
    indexValues[repeats + 5] = 99;  // inactive capacity
    Tensor indices = makeGpuTensor<uint32_t>({indexCapacity}, indexValues, stream);

    std::vector<ValueT> upstream(indexCapacity * width, lowPrecisionValue<ValueT>(1000.0F));
    for (uint64_t k = 0; k < repeats; ++k) {
        for (uint64_t f = 0; f < width; ++f) upstream[k * width + f] = lowPrecisionValue<ValueT>(k == 0 ? 1.0F : small);
    }
    for (uint64_t k = repeats; k < repeats + 5; ++k) {
        for (uint64_t f = 0; f < width; ++f) upstream[k * width + f] = lowPrecisionValue<ValueT>(0.25F * static_cast<float>(f + 1));
    }
    Tensor upstreamGpu = makeGpuTensor<ValueT>({indexCapacity, width}, upstream, stream);
    Tensor sourceGradient = makeGpuTensor<ValueT>({3, width}, std::vector<ValueT>(3 * width, lowPrecisionValue<ValueT>(-5.0F)), stream);

    launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, 1, stream);
    stream.synchronize();
    const std::vector<ValueT> actual = copyGpuTensor<ValueT>(sourceGradient, stream);

    const float exact = 1.0F + static_cast<float>(repeats - 1) * small;  // exact in FP32
    for (uint64_t f = 0; f < width; ++f) {
        EXPECT_EQ(lowPrecisionBits(actual[f]), lowPrecisionBits(lowPrecisionValue<ValueT>(exact)))
            << "feature " << f << ": got " << lowPrecisionToFloat(actual[f]) << ", exact sum " << exact;
        EXPECT_GT(lowPrecisionToFloat(actual[f]), 1.0F) << "feature " << f << ": the small terms were lost";
        EXPECT_EQ(lowPrecisionToFloat(actual[width + f]), 5.0F * 0.25F * static_cast<float>(f + 1)) << "feature " << f;
        EXPECT_EQ(lowPrecisionToFloat(actual[2 * width + f]), -5.0F) << "inactive capacity, feature " << f;
    }
}

// Rows with repeated and invalid indices, an empty row and a single-index row, against the exact sums rounded once.
// The values are multiples of 1/64 in [-4, 4), so every FP32 sum here is exact and the expected value is bitwise. The
// accumulator is forced from 1 float (a chunk per scalar) up to more than the widest row, and left to the launch (0).
template <typename ValueT>
void runChunkedAccumulatorCase(uint64_t width) {
    constexpr uint64_t batchSize = 5;
    Stream stream(0);
    // Source rows: lengths 7, 0, 3, 20, 1. Index rows: 9 (repeats, one invalid), 2 (empty source: both invalid),
    // 1 (single index: direct path), 40 (repeats), 3 (all on the one value).
    const std::vector<uint32_t> sourceOffsetValues{0, 7, 7, 10, 30, 31};
    const std::vector<uint32_t> indexOffsetValues{0, 9, 11, 12, 52, 55};
    std::vector<uint32_t> indexValues{3, 0, 3, 6, 9, 3, 6, 1, 0, 0, 2, 1};
    for (uint32_t k = 0; k < 40; ++k) indexValues.push_back((k * 7U) % 13U);
    indexValues.insert(indexValues.end(), {0, 0, 0, 77, 77});
    const uint64_t sourceCapacity = 33;
    const uint64_t indexCapacity = indexValues.size();

    std::vector<ValueT> upstream(indexCapacity * width);
    for (uint64_t i = 0; i < upstream.size(); ++i) {
        upstream[i] = lowPrecisionValue<ValueT>(static_cast<float>(static_cast<int64_t>((i * 37U + 11U) % 512U) - 256) / 64.0F);
    }

    std::vector<double> exact(sourceCapacity * width, 0.0);
    for (uint64_t row = 0; row < batchSize; ++row) {
        const uint64_t length = sourceOffsetValues[row + 1] - sourceOffsetValues[row];
        for (uint64_t k = indexOffsetValues[row]; k < indexOffsetValues[row + 1]; ++k) {
            if (indexValues[k] >= length) continue;
            const uint64_t token = sourceOffsetValues[row] + indexValues[k];
            for (uint64_t f = 0; f < width; ++f) exact[token * width + f] += lowPrecisionToFloat(upstream[k * width + f]);
        }
    }

    Tensor sourceOffsets = makeGpuTensor<uint32_t>({batchSize + 1}, sourceOffsetValues, stream);
    Tensor indexOffsets = makeGpuTensor<uint64_t>(
        {batchSize + 1}, std::vector<uint64_t>(indexOffsetValues.begin(), indexOffsetValues.end()), stream);
    Tensor indices = makeGpuTensor<uint32_t>({indexCapacity}, indexValues, stream);
    Tensor upstreamGpu = makeGpuTensor<ValueT>({indexCapacity, width}, upstream, stream);
    const ValueT sentinel = lowPrecisionValue<ValueT>(-777.0F);

    for (uint32_t accumulatorFloats : {1U, 3U, 7U, 64U, 1000U, 3072U, 0U}) {
        Tensor sourceGradient = makeGpuTensor<ValueT>({sourceCapacity, width}, std::vector<ValueT>(sourceCapacity * width, sentinel), stream);
        launchRaggedGatherBackwardForBenchmark(
            sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, 0, stream, accumulatorFloats);
        stream.synchronize();
        const std::vector<ValueT> actual = copyGpuTensor<ValueT>(sourceGradient, stream);
        for (uint64_t scalar = 0; scalar < 31 * width; ++scalar) {
            EXPECT_EQ(lowPrecisionBits(actual[scalar]),
                      lowPrecisionBits(lowPrecisionValue<ValueT>(static_cast<float>(exact[scalar]))))
                << "accumulator floats " << accumulatorFloats << ", width " << width << ", scalar " << scalar
                << ": got " << lowPrecisionToFloat(actual[scalar]) << ", exact " << exact[scalar];
        }
        for (uint64_t scalar = 31 * width; scalar < actual.size(); ++scalar) {
            EXPECT_EQ(lowPrecisionBits(actual[scalar]), lowPrecisionBits(sentinel))
                << "inactive capacity, accumulator floats " << accumulatorFloats << ", scalar " << scalar;
        }
    }
}


// Long rows, against the exact sums rounded once. Row 0: 2000 values, 25 indices (repeats, one invalid). Row 1: 300
// values, 300 indices (more than the 256 the long-row path caches). Row 2: 600 values, 256 indices (the cache limit).
// Scalars a row: row 0 2000 x width, row 1 300 x width, row 2 600 x width, at widths 3, 8 and 96.
// - Accumulator left to the launch (1024 floats): rows 0 and 2 take the touched-values path at every width (row 2 with 4
//   features a pass: 1, 2 and 24 passes); row 1 fits one chunk at width 3 and is chunked at widths 8 and 96.
// - Forced to 3072 floats: row 0 the touched-values path; row 1 one chunk at widths 3 and 8, chunked at 96; row 2 one
//   chunk at width 3, the touched-values path at 8 and 96 (12 features a pass).
// - Forced to 64 floats: row 0 the touched-values path 2 features a pass; rows 1 and 2 (more indices than slots) the
//   chunked accumulator.
template <typename ValueT>
void runLongRowCase(uint64_t width) {
    constexpr uint64_t batchSize = 3;
    Stream stream(0);
    const std::vector<uint32_t> sourceOffsetValues{0, 2000, 2300, 2900};
    std::vector<uint32_t> indexValues;
    for (uint32_t k = 0; k < 24; ++k) indexValues.push_back((k * 397U) % 1999U % (k < 12 ? 2000U : 7U));
    indexValues.push_back(2000);  // invalid: past the row
    for (uint32_t k = 0; k < 300; ++k) indexValues.push_back((k * 13U) % 300U);
    for (uint32_t k = 0; k < 256; ++k) indexValues.push_back((k * 7U) % 600U % (k % 3U == 0U ? 5U : 600U));
    const std::vector<uint64_t> indexOffsetValues{0, 25, 325, 581};
    const uint64_t sourceCapacity = 2902;
    const uint64_t indexCapacity = indexValues.size() + 3;
    indexValues.resize(indexCapacity, 5);

    std::vector<ValueT> upstream(indexCapacity * width);
    for (uint64_t i = 0; i < upstream.size(); ++i) {
        upstream[i] = lowPrecisionValue<ValueT>(static_cast<float>(static_cast<int64_t>((i * 53U + 5U) % 512U) - 256) / 64.0F);
    }
    std::vector<double> exact(sourceCapacity * width, 0.0);
    for (uint64_t row = 0; row < batchSize; ++row) {
        const uint64_t length = sourceOffsetValues[row + 1] - sourceOffsetValues[row];
        for (uint64_t k = indexOffsetValues[row]; k < indexOffsetValues[row + 1]; ++k) {
            if (indexValues[k] >= length) continue;
            const uint64_t token = sourceOffsetValues[row] + indexValues[k];
            for (uint64_t f = 0; f < width; ++f) exact[token * width + f] += lowPrecisionToFloat(upstream[k * width + f]);
        }
    }

    Tensor sourceOffsets = makeGpuTensor<uint32_t>({batchSize + 1}, sourceOffsetValues, stream);
    Tensor indexOffsets = makeGpuTensor<uint64_t>({batchSize + 1}, indexOffsetValues, stream);
    Tensor indices = makeGpuTensor<uint32_t>({indexCapacity}, indexValues, stream);
    Tensor upstreamGpu = makeGpuTensor<ValueT>({indexCapacity, width}, upstream, stream);
    const ValueT sentinel = lowPrecisionValue<ValueT>(-777.0F);
    const uint64_t activeScalars = static_cast<uint64_t>(sourceOffsetValues.back()) * width;

    for (uint32_t accumulatorFloats : {0U, 3072U, 64U}) {
        Tensor sourceGradient = makeGpuTensor<ValueT>({sourceCapacity, width}, std::vector<ValueT>(sourceCapacity * width, sentinel), stream);
        launchRaggedGatherBackwardForBenchmark(
            sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, 0, stream, accumulatorFloats);
        stream.synchronize();
        const std::vector<ValueT> actual = copyGpuTensor<ValueT>(sourceGradient, stream);
        uint64_t mismatches = 0;
        for (uint64_t scalar = 0; scalar < actual.size(); ++scalar) {
            const ValueT expected =
                scalar < activeScalars ? lowPrecisionValue<ValueT>(static_cast<float>(exact[scalar])) : sentinel;
            if (lowPrecisionBits(actual[scalar]) != lowPrecisionBits(expected) && ++mismatches <= 5) {
                ADD_FAILURE() << "accumulator floats " << accumulatorFloats << ", width " << width << ", scalar " << scalar
                              << ": got " << lowPrecisionToFloat(actual[scalar]) << ", expected "
                              << lowPrecisionToFloat(expected);
            }
        }
        EXPECT_EQ(mismatches, 0U) << "accumulator floats " << accumulatorFloats << ", width " << width;
    }
}


template <typename T>
T gradientValueFor(float value);
template <>
float gradientValueFor<float>(float value) { return value; }
template <>
__half gradientValueFor<__half>(float value) { return lowPrecisionValue<__half>(value); }
template <>
__nv_bfloat16 gradientValueFor<__nv_bfloat16>(float value) { return lowPrecisionValue<__nv_bfloat16>(value); }

template <typename T>
uint32_t gradientBitsFor(T value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(T));
    return bits;
}

// How the single-index copy runs for a row: by lanes when the value has no more elements than the launch has lanes
// per token, else by the 16-byte copy, whose way depends on the two device addresses it copies between.
struct SingleIndexCopyCoverage {
    uint64_t elementLanes = 0;       // an element a lane
    uint64_t alignedGroups = 0;      // both on a 16-byte boundary, the value a whole number of 16-byte groups
    uint64_t samePhaseHeadTail = 0;  // the same offset from a boundary: 16-byte groups with a scalar head or tail
    uint64_t mismatchedPhase = 0;    // different offsets: copied a scalar at a time
    uint64_t invalidIndex = 0;
    uint64_t noIndex = 0;
};

// 40 rows with at most one index each: source lengths 0 to 8, six rows with no index, seven with an index past the row
// (rows of length 0 among them). Each row's gradient is zero except its one gathered value, which is the output
// gradient's value bit for bit; inactive capacity keeps its sentinel. The values are distinct small integers (exact in
// every dtype), so a group copied from or to the wrong place shows. forcedLanesPerToken 0 leaves the lanes to the
// launch (up to 32); 1 sends every width above 1 to the 16-byte copy.
template <typename ValueT>
void runSingleIndexRowsCase(uint64_t width, uint32_t forcedLanesPerToken, SingleIndexCopyCoverage& coverage) {
    constexpr uint64_t batchSize = 40;
    Stream stream(0);
    std::vector<uint32_t> sourceOffsetValues{0};
    std::vector<uint32_t> indexOffsetValues{0};
    std::vector<uint32_t> indexValues;
    for (uint64_t row = 0; row < batchSize; ++row) {
        const uint32_t length = static_cast<uint32_t>((row * 5U + 3U) % 9U);
        const bool hasIndex = row % 7U != 3U;
        sourceOffsetValues.push_back(sourceOffsetValues.back() + length);
        indexOffsetValues.push_back(indexOffsetValues.back() + (hasIndex ? 1U : 0U));
        if (hasIndex) {
            indexValues.push_back(row % 11U == 5U ? length + 2U
                                                   : static_cast<uint32_t>((row * 3U) % (length == 0U ? 1U : length)));
        }
    }
    const uint64_t activeSources = sourceOffsetValues.back();
    const uint64_t activeIndices = indexOffsetValues.back();
    const uint64_t sourceCapacity = activeSources + 2;
    const uint64_t indexCapacity = activeIndices + 1;
    indexValues.resize(indexCapacity, 0);

    std::vector<ValueT> upstream(indexCapacity * width);
    for (uint64_t i = 0; i < upstream.size(); ++i) {
        upstream[i] = gradientValueFor<ValueT>(static_cast<float>(static_cast<int64_t>((i * 7U + 3U) % 251U) - 125));
    }
    const ValueT sentinel = gradientValueFor<ValueT>(-77.0F);
    std::vector<ValueT> expected(sourceCapacity * width, ValueT{});
    for (uint64_t scalar = activeSources * width; scalar < expected.size(); ++scalar) expected[scalar] = sentinel;

    Tensor sourceOffsets = makeGpuTensor<uint32_t>({batchSize + 1}, sourceOffsetValues, stream);
    Tensor indexOffsets = makeGpuTensor<uint32_t>({batchSize + 1}, indexOffsetValues, stream);
    Tensor indices = makeGpuTensor<uint32_t>({indexCapacity}, indexValues, stream);
    Tensor upstreamGpu = makeGpuTensor<ValueT>({indexCapacity, width}, upstream, stream);
    Tensor sourceGradient = makeGpuTensor<ValueT>({sourceCapacity, width}, std::vector<ValueT>(sourceCapacity * width, sentinel), stream);

    const uint64_t lanesPerToken =
        raggedGatherBackwardLaunchInfoForBenchmark(sourceGradient, batchSize, forcedLanesPerToken).lanes_per_token;
    const uintptr_t sourceGradientAddress = reinterpret_cast<uintptr_t>(sourceGradient.getMemPtr<ValueT>());
    const uintptr_t upstreamAddress = reinterpret_cast<uintptr_t>(upstreamGpu.getMemPtr<ValueT>());
    for (uint64_t row = 0; row < batchSize; ++row) {
        if (indexOffsetValues[row + 1] == indexOffsetValues[row]) {
            ++coverage.noIndex;
            continue;
        }
        const uint64_t outputToken = indexOffsetValues[row];
        const uint64_t length = sourceOffsetValues[row + 1] - sourceOffsetValues[row];
        if (indexValues[outputToken] >= length) {
            ++coverage.invalidIndex;
            continue;
        }
        const uint64_t sourceToken = sourceOffsetValues[row] + indexValues[outputToken];
        for (uint64_t f = 0; f < width; ++f) expected[sourceToken * width + f] = upstream[outputToken * width + f];
        const uintptr_t destination = sourceGradientAddress + sourceToken * width * sizeof(ValueT);
        const uintptr_t source = upstreamAddress + outputToken * width * sizeof(ValueT);
        if (width <= lanesPerToken) ++coverage.elementLanes;
        else if (((destination ^ source) & 15U) != 0U) ++coverage.mismatchedPhase;
        else if ((destination & 15U) == 0U && (width * sizeof(ValueT)) % 16U == 0U) ++coverage.alignedGroups;
        else ++coverage.samePhaseHeadTail;
    }

    if (forcedLanesPerToken == 0) {
        launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, stream);
    } else {
        launchRaggedGatherBackwardForBenchmark(
            sourceOffsets, indices, indexOffsets, upstreamGpu, sourceGradient, batchSize, forcedLanesPerToken, stream);
    }
    stream.synchronize();
    const std::vector<ValueT> actual = copyGpuTensor<ValueT>(sourceGradient, stream);
    uint64_t mismatches = 0;
    for (uint64_t scalar = 0; scalar < actual.size(); ++scalar) {
        if (gradientBitsFor(actual[scalar]) != gradientBitsFor(expected[scalar]) && ++mismatches <= 5) {
            ADD_FAILURE() << "width " << width << ", lanes " << lanesPerToken << ", value bytes " << sizeof(ValueT) << ", scalar " << scalar << " (token "
                          << scalar / width << ", feature " << scalar % width << "): bits 0x" << std::hex
                          << gradientBitsFor(actual[scalar]) << ", expected 0x" << gradientBitsFor(expected[scalar]);
        }
    }
    EXPECT_EQ(mismatches, 0U) << "width " << width << ", lanes " << lanesPerToken << ", value bytes " << sizeof(ValueT);
}

template <typename ValueT>
void runSingleIndexRowsAtEveryWidth() {
    SingleIndexCopyCoverage coverage;
    for (uint32_t forcedLanesPerToken : {0U, 1U}) {
        for (uint64_t width : {1ULL, 3ULL, 4ULL, 7ULL, 8ULL, 9ULL, 16ULL, 24ULL, 32ULL, 40ULL, 130ULL, 256ULL}) {
            runSingleIndexRowsCase<ValueT>(width, forcedLanesPerToken, coverage);
        }
    }
    // Every way the copy runs was exercised (which rows take which of the 16-byte copy's ways depends on where the
    // tensors were allocated).
    EXPECT_GT(coverage.elementLanes, 0U);
    EXPECT_GT(coverage.alignedGroups, 0U);
    EXPECT_GT(coverage.samePhaseHeadTail, 0U);
    EXPECT_GT(coverage.mismatchedPhase, 0U);
    EXPECT_GT(coverage.invalidIndex, 0U);
    EXPECT_GT(coverage.noIndex, 0U);
}

}  // namespace

TEST(RaggedGather, ForwardBackwardMixedPartitionsUint32) {
    REQUIRE_CUDA_DEVICE();
    runForwardBackwardCase<uint32_t, uint32_t, uint32_t>();
}

TEST(RaggedGather, ForwardBackwardMixedOffsetAndIndexDtypes) {
    REQUIRE_CUDA_DEVICE();
    runForwardBackwardCase<uint32_t, uint64_t, uint64_t>();
    runForwardBackwardCase<uint64_t, uint32_t, uint32_t>();
    runForwardBackwardCase<uint64_t, uint64_t, uint64_t>();
}

TEST(RaggedGather, EmptyIndexRowsAndAllEmptyQLeaveOutputCapacityUntouchedAndZeroActiveSourceGradient) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint64_t batchSize = 3;
    Stream stream(0);
    Tensor sourceOffsets = makeGpuTensor<uint32_t>({4}, {0, 2, 5, 5}, stream);
    Tensor source = makeGpuTensor<float>({6}, {10, 20, 30, 40, 50, -999}, stream);
    Tensor indexOffsets = makeGpuTensor<uint64_t>({4}, {0, 0, 0, 0}, stream);
    Tensor indices = makeGpuTensor<uint32_t>({4}, {99, 99, 99, 99}, stream);
    Tensor output = makeGpuTensor<float>({4}, {-7, -7, -7, -7}, stream);

    launchRaggedGather(source, sourceOffsets, indices, indexOffsets, output, batchSize, stream);
    stream.synchronize();
    EXPECT_EQ(copyGpuTensor<float>(output, stream), (std::vector<float>{-7, -7, -7, -7}));

    Tensor upstream = makeGpuTensor<float>({4}, {1, 2, 3, 4}, stream);
    Tensor sourceGradient = makeGpuTensor<float>({6}, {-8, -8, -8, -8, -8, -8}, stream);
    launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstream, sourceGradient, batchSize, stream);
    stream.synchronize();
    EXPECT_EQ(copyGpuTensor<float>(sourceGradient, stream), (std::vector<float>{0, 0, 0, 0, 0, -8}));
}

TEST(RaggedGather, InvalidRowLocalIndexIsGuardedAndCannotCrossRowsForwardOrBackward) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    Tensor sourceOffsets = makeGpuTensor<uint32_t>({3}, {0, 1, 3}, stream);
    Tensor source = makeGpuTensor<float>({4}, {10, 20, 30, 9999}, stream);
    Tensor indexOffsets = makeGpuTensor<uint32_t>({3}, {0, 1, 2}, stream);
    // Row 0 has length 1, so local index 1 would incorrectly address row 1's
    // first token if either kernel failed to enforce row locality.
    Tensor indices = makeGpuTensor<uint32_t>({2}, {1, 1}, stream);
    Tensor output = makeGpuTensor<float>({2}, {-1, -1}, stream);

    launchRaggedGather(source, sourceOffsets, indices, indexOffsets, output, 2, stream);
    stream.synchronize();
    EXPECT_EQ(copyGpuTensor<float>(output, stream), (std::vector<float>{0, 30}));

    Tensor upstream = makeGpuTensor<float>({2}, {5, 7}, stream);
    Tensor sourceGradient = makeGpuTensor<float>({4}, {-8, -8, -8, -8}, stream);
    launchRaggedGatherBackward(sourceOffsets, indices, indexOffsets, upstream, sourceGradient, 2, stream);
    stream.synchronize();
    EXPECT_EQ(copyGpuTensor<float>(sourceGradient, stream), (std::vector<float>{0, 0, 7, -8}));
}


TEST(RaggedGather, WideTrailingVectorParallelizesForwardAndBackwardAcrossFeatures) {
    REQUIRE_CUDA_DEVICE();
    runWideVectorCase<uint32_t, uint32_t, uint32_t>();
    runWideVectorCase<uint64_t, uint64_t, uint64_t>();
}

TEST(RaggedGather, ForwardCopyWidthsAndLaneGroupsPreserveOddWidthsAndInactiveCapacity) {
    REQUIRE_CUDA_DEVICE();
    constexpr uint64_t batchSize = 2;
    Stream stream(0);

    // These byte widths select copy transactions of 1/2/4/8/16 bytes and,
    // correspondingly, token groups of 32/16/8/4/2 lanes. Existing scalar
    // and width-2 FP32 cases cover the remaining one-lane token group.
    for (uint64_t width : {17ULL, 18ULL, 20ULL, 24ULL, 32ULL}) {
        Tensor sourceOffsets = makeGpuTensor<uint32_t>({3}, {0, 2, 4}, stream);
        std::vector<uint8_t> sourceValues(5 * width, 0xEE);
        for (uint64_t token = 0; token < 4; ++token) {
            for (uint64_t feature = 0; feature < width; ++feature) {
                sourceValues[token * width + feature] = static_cast<uint8_t>(token * 48 + feature);
            }
        }
        Tensor source = makeGpuTensor<uint8_t>({5, width}, sourceValues, stream);
        Tensor indexOffsets = makeGpuTensor<uint32_t>({3}, {0, 2, 4}, stream);
        Tensor indices = makeGpuTensor<uint32_t>({5}, {1, 0, 2, 1, 99}, stream);
        Tensor output = makeGpuTensor<uint8_t>({5, width}, std::vector<uint8_t>(5 * width, 0xAB), stream);

        launchRaggedGather(source, sourceOffsets, indices, indexOffsets, output, batchSize, stream);
        stream.synchronize();
        const std::vector<uint8_t> actual = copyGpuTensor<uint8_t>(output, stream);
        for (uint64_t feature = 0; feature < width; ++feature) {
            EXPECT_EQ(actual[0 * width + feature], sourceValues[1 * width + feature]) << "width " << width;
            EXPECT_EQ(actual[1 * width + feature], sourceValues[0 * width + feature]) << "width " << width;
            EXPECT_EQ(actual[2 * width + feature], 0U) << "width " << width;  // row-local index 2 is invalid.
            EXPECT_EQ(actual[3 * width + feature], sourceValues[3 * width + feature]) << "width " << width;
            EXPECT_EQ(actual[4 * width + feature], 0xABU) << "width " << width;  // inactive output capacity
        }
    }
}


TEST(RaggedGather, BackwardIntermediateLaneGroupsPreserveDuplicateAccumulationAndInactiveCapacity) {
    REQUIRE_CUDA_DEVICE();
    // widths 5 and 9 select 8- and 16-lane token groups. Existing backward
    // cases cover 1, 2, 4, and 32 lanes.
    runBackwardIntermediateLaneGroupCase(5);
    runBackwardIntermediateLaneGroupCase(9);
}

TEST(RaggedGather, DuplicateBackwardSupportsFp16AndBf16WithParallelFeatureAccumulation) {
    REQUIRE_CUDA_DEVICE();
    runLowPrecisionDuplicateBackwardCase<__half>();
    runLowPrecisionDuplicateBackwardCase<__nv_bfloat16>();
}


TEST(RaggedGather, LowPrecisionRepeatedIndexAccumulatesInFloatAndRoundsOnce) {
    REQUIRE_CUDA_DEVICE();
    runRepeatedIndexAccumulatesInFloatCase<__nv_bfloat16>(1.0F / 512.0F);  // BF16 ulp at 1 is 2^-7
    runRepeatedIndexAccumulatesInFloatCase<__half>(1.0F / 4096.0F);        // FP16 ulp at 1 is 2^-10
}

TEST(RaggedGather, LowPrecisionChunkedAccumulatorMatchesExactSumsRoundedOnce) {
    REQUIRE_CUDA_DEVICE();
    for (uint64_t width : {1ULL, 5ULL, 8ULL, 64ULL, 130ULL}) {
        runChunkedAccumulatorCase<__nv_bfloat16>(width);
        runChunkedAccumulatorCase<__half>(width);
    }
}

TEST(RaggedGather, LowPrecisionLongRowsMatchExactSumsRoundedOnce) {
    REQUIRE_CUDA_DEVICE();
    for (uint64_t width : {3ULL, 8ULL, 96ULL}) {
        runLongRowCase<__nv_bfloat16>(width);
        runLongRowCase<__half>(width);
    }
}

TEST(RaggedGather, SingleIndexRowsCopyBitForBitAtEveryAlignment) {
    REQUIRE_CUDA_DEVICE();
    runSingleIndexRowsAtEveryWidth<float>();
    runSingleIndexRowsAtEveryWidth<__nv_bfloat16>();
    runSingleIndexRowsAtEveryWidth<__half>();
}

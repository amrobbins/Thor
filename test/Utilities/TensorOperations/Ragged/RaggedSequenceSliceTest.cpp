#include "Utilities/TensorOperations/Ragged/RaggedSequenceSlice.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/Ragged/RowPartition.h"
#include "gtest/gtest.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                           \
    do {                                                                                                                 \
        int cudaDeviceCountForTest = 0;                                                                                  \
        const cudaError_t cudaStatusForTest = cudaGetDeviceCount(&cudaDeviceCountForTest);                               \
        if (cudaStatusForTest != cudaSuccess || cudaDeviceCountForTest <= 0) {                                            \
            GTEST_SKIP() << "CUDA device is required for RaggedSequenceSlice kernel tests.";                            \
        }                                                                                                                \
    } while (false)

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

template <typename T>
DataType dtypeFor();
template <>
DataType dtypeFor<float>() { return DataType::FP32; }
template <>
DataType dtypeFor<uint32_t>() { return DataType::UINT32; }
template <>
DataType dtypeFor<uint64_t>() { return DataType::UINT64; }

template <typename T>
Tensor makeGpuTensor(const std::vector<uint64_t>& dimensions, const std::vector<T>& values, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(dtypeFor<T>(), dimensions));
    if (host.getTotalNumElements() != values.size()) {
        throw std::runtime_error("RaggedSequenceSlice test tensor value count mismatch.");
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
    const T* hostValues = host.getMemPtr<T>();
    return std::vector<T>(hostValues, hostValues + host.getTotalNumElements());
}

template <typename OffsetT>
void runForwardBackwardCase(DataType expectedOffsetsDataType) {
    constexpr uint64_t batchSize = 4;
    constexpr uint64_t inputCapacity = 10;
    constexpr uint64_t outputCapacity = 8;
    constexpr uint64_t width = 2;
    constexpr uint64_t start = 1;
    constexpr uint64_t length = 2;
    constexpr uint64_t activeInputValues = 8;
    constexpr uint64_t activeOutputValues = 4;
    constexpr float outputSentinel = -7001.0F;
    constexpr float gradientSentinel = -8001.0F;
    const float poison = std::numeric_limits<float>::quiet_NaN();

    Stream stream(0);
    Tensor inputOffsets = makeGpuTensor<OffsetT>({batchSize + 1}, {0, 4, 5, 8, 8}, stream);
    ASSERT_EQ(inputOffsets.getDataType(), expectedOffsetsDataType);

    std::vector<float> inputValues(inputCapacity * width, poison);
    for (uint64_t token = 0; token < activeInputValues; ++token) {
        for (uint64_t d = 0; d < width; ++d) inputValues[token * width + d] = 1000.0F + 10.0F * token + d;
    }
    Tensor input = makeGpuTensor<float>({inputCapacity, width}, inputValues, stream);
    Tensor output = makeGpuTensor<float>(
        {outputCapacity, width}, std::vector<float>(outputCapacity * width, outputSentinel), stream);
    Tensor outputOffsets = makeGpuTensor<OffsetT>({batchSize + 1}, std::vector<OffsetT>(batchSize + 1, 99), stream);
    rowPartitionUploadHostOffsets({0, 2, 2, 4, 4}, outputOffsets, batchSize, stream);
    launchRaggedSequenceSliceValues(input, inputOffsets, outputOffsets, output, start, length, batchSize, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuTensor<OffsetT>(outputOffsets, stream), (std::vector<OffsetT>{0, 2, 2, 4, 4}));
    const std::vector<float> actual = copyGpuTensor<float>(output, stream);
    const std::vector<uint64_t> expectedInputTokens{1, 2, 6, 7};
    for (uint64_t outputToken = 0; outputToken < expectedInputTokens.size(); ++outputToken) {
        for (uint64_t d = 0; d < width; ++d) {
            EXPECT_EQ(actual[outputToken * width + d], inputValues[expectedInputTokens[outputToken] * width + d]);
        }
    }
    for (uint64_t scalar = activeOutputValues * width; scalar < actual.size(); ++scalar) {
        EXPECT_EQ(actual[scalar], outputSentinel) << "inactive output scalar " << scalar;
    }

    std::vector<float> upstream(outputCapacity * width, 9999.0F);
    for (uint64_t scalar = 0; scalar < activeOutputValues * width; ++scalar) {
        upstream[scalar] = 3000.0F + static_cast<float>(scalar);
    }
    Tensor upstreamGpu = makeGpuTensor<float>({outputCapacity, width}, upstream, stream);
    Tensor inputGradient = makeGpuTensor<float>(
        {inputCapacity, width}, std::vector<float>(inputCapacity * width, gradientSentinel), stream);

    launchRaggedSequenceSliceBackward(
        inputOffsets, outputOffsets, upstreamGpu, inputGradient, start, length, batchSize, stream);
    stream.synchronize();

    const std::vector<float> actualGradient = copyGpuTensor<float>(inputGradient, stream);
    const std::vector<int64_t> outputTokenForInput{-1, 0, 1, -1, -1, -1, 2, 3};
    for (uint64_t token = 0; token < activeInputValues; ++token) {
        for (uint64_t d = 0; d < width; ++d) {
            const int64_t outputToken = outputTokenForInput[token];
            const float expected = outputToken < 0 ? 0.0F : upstream[static_cast<uint64_t>(outputToken) * width + d];
            EXPECT_EQ(actualGradient[token * width + d], expected) << "active input token " << token;
        }
    }
    for (uint64_t scalar = activeInputValues * width; scalar < actualGradient.size(); ++scalar) {
        EXPECT_EQ(actualGradient[scalar], gradientSentinel) << "inactive input-gradient scalar " << scalar;
    }
}

template <typename OffsetT>
void runAllRowsClippedCase() {
    constexpr uint64_t batchSize = 3;
    constexpr uint64_t inputCapacity = 5;
    constexpr uint64_t outputCapacity = 1;
    constexpr uint64_t start = 2;
    constexpr uint64_t length = 4;
    constexpr float sentinel = -9191.0F;

    Stream stream(0);
    Tensor inputOffsets = makeGpuTensor<OffsetT>({batchSize + 1}, {0, 1, 2, 2}, stream);
    Tensor input = makeGpuTensor<float>({inputCapacity}, {10.0F, 20.0F, 30.0F, 40.0F, 50.0F}, stream);
    Tensor output = makeGpuTensor<float>({outputCapacity}, {sentinel}, stream);
    Tensor outputOffsets = makeGpuTensor<OffsetT>({batchSize + 1}, std::vector<OffsetT>(batchSize + 1, 77), stream);
    rowPartitionUploadHostOffsets({0, 0, 0, 0}, outputOffsets, batchSize, stream);
    launchRaggedSequenceSliceValues(input, inputOffsets, outputOffsets, output, start, length, batchSize, stream);
    stream.synchronize();

    EXPECT_EQ(copyGpuTensor<OffsetT>(outputOffsets, stream), (std::vector<OffsetT>{0, 0, 0, 0}));
    EXPECT_EQ(copyGpuTensor<float>(output, stream), (std::vector<float>{sentinel}));

    Tensor upstream = makeGpuTensor<float>({outputCapacity}, {1234.0F}, stream);
    Tensor inputGradient = makeGpuTensor<float>(
        {inputCapacity}, std::vector<float>(inputCapacity, sentinel), stream);
    launchRaggedSequenceSliceBackward(
        inputOffsets, outputOffsets, upstream, inputGradient, start, length, batchSize, stream);
    stream.synchronize();
    const std::vector<float> gradient = copyGpuTensor<float>(inputGradient, stream);
    EXPECT_EQ(gradient[0], 0.0F);
    EXPECT_EQ(gradient[1], 0.0F);
    for (uint64_t token = 2; token < inputCapacity; ++token) EXPECT_EQ(gradient[token], sentinel);
}


// Bytes of a tensor, through the host.
Tensor makeGpuBytes(DataType dtype, const std::vector<uint64_t>& dimensions, const std::vector<uint8_t>& bytes, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(dtype, dimensions));
    if (host.getArraySizeInBytes() != bytes.size()) throw std::runtime_error("RaggedSequenceSlice test byte count mismatch.");
    std::memcpy(host.getMemPtr(), bytes.data(), bytes.size());
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<uint8_t> copyGpuBytes(const Tensor& device, Stream& stream) {
    Tensor host(cpuPlacement, device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    const uint8_t* p = static_cast<const uint8_t*>(host.getMemPtr());
    return std::vector<uint8_t>(p, p + host.getArraySizeInBytes());
}

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// One forward and one backward against a host reference, byte for byte: the window [start, start + length) of each
// row, clipped; output offsets the clipped lengths' running sum (as the managed partition publishes them). Inactive
// output and input-gradient capacity is poisoned and must keep its bytes.
void runByteCase(DataType dtype, uint64_t width, const std::vector<uint64_t>& rowLengths, uint64_t start, uint64_t length, bool offsets64,
                 Stream& stream) {
    constexpr uint8_t kPoison = 0xA5;
    const uint64_t batchSize = rowLengths.size();
    const uint64_t rowBytes = width * TensorDescriptor::getElementSizeInBytes(dtype);
    std::vector<uint64_t> inputOffsets{0}, outputOffsets{0};
    for (const uint64_t n : rowLengths) {
        inputOffsets.push_back(inputOffsets.back() + n);
        const uint64_t skipped = std::min(start, n);
        outputOffsets.push_back(outputOffsets.back() + std::min(n - skipped, length));
    }
    const uint64_t inputCapacity = inputOffsets.back() + 3;
    const uint64_t outputCapacity = outputOffsets.back() + 3;
    const std::string what = "elementBytes " + std::to_string(TensorDescriptor::getElementSizeInBytes(dtype)) + " width " +
                             std::to_string(width) + " rows " + std::to_string(batchSize) + " start " + std::to_string(start) +
                             " length " + std::to_string(length) + (offsets64 ? " u64" : " u32");

    std::vector<uint8_t> input(inputCapacity * rowBytes), upstream(outputCapacity * rowBytes);
    for (uint64_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint8_t>(mix(i));
    for (uint64_t i = 0; i < upstream.size(); ++i) upstream[i] = static_cast<uint8_t>(mix(i + 0x5151));
    const DataType offsetType = offsets64 ? DataType::UINT64 : DataType::UINT32;
    auto offsetsTensor = [&](const std::vector<uint64_t>& offsets) {
        std::vector<uint8_t> bytes;
        for (const uint64_t o : offsets) {
            if (offsets64) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(&o);
                bytes.insert(bytes.end(), p, p + 8);
            } else {
                const uint32_t narrow = static_cast<uint32_t>(o);
                const uint8_t* p = reinterpret_cast<const uint8_t*>(&narrow);
                bytes.insert(bytes.end(), p, p + 4);
            }
        }
        return makeGpuBytes(offsetType, {batchSize + 1}, bytes, stream);
    };
    Tensor inputOffsetsGpu = offsetsTensor(inputOffsets);
    Tensor outputOffsetsGpu = offsetsTensor(outputOffsets);
    Tensor inputGpu = makeGpuBytes(dtype, {inputCapacity, width}, input, stream);
    Tensor outputGpu = makeGpuBytes(dtype, {outputCapacity, width}, std::vector<uint8_t>(outputCapacity * rowBytes, kPoison), stream);
    Tensor upstreamGpu = makeGpuBytes(dtype, {outputCapacity, width}, upstream, stream);
    Tensor gradientGpu = makeGpuBytes(dtype, {inputCapacity, width}, std::vector<uint8_t>(inputCapacity * rowBytes, kPoison), stream);

    launchRaggedSequenceSliceValues(inputGpu, inputOffsetsGpu, outputOffsetsGpu, outputGpu, start, length, batchSize, stream);
    launchRaggedSequenceSliceBackward(inputOffsetsGpu, outputOffsetsGpu, upstreamGpu, gradientGpu, start, length, batchSize, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.getStream()), cudaSuccess) << what;

    std::vector<uint8_t> wantOutput(outputCapacity * rowBytes, kPoison), wantGradient(inputCapacity * rowBytes, kPoison);
    for (uint64_t b = 0; b < batchSize; ++b) {
        const uint64_t n = rowLengths[b];
        const uint64_t skipped = std::min(start, n);
        const uint64_t window = std::min(n - skipped, length);
        std::memcpy(wantOutput.data() + outputOffsets[b] * rowBytes, input.data() + (inputOffsets[b] + skipped) * rowBytes, window * rowBytes);
        std::memset(wantGradient.data() + inputOffsets[b] * rowBytes, 0, n * rowBytes);
        std::memcpy(wantGradient.data() + (inputOffsets[b] + skipped) * rowBytes, upstream.data() + outputOffsets[b] * rowBytes, window * rowBytes);
    }
    auto firstMismatch = [](const std::vector<uint8_t>& want, const std::vector<uint8_t>& got) {
        for (uint64_t i = 0; i < want.size(); ++i) {
            if (want[i] != got[i]) return static_cast<int64_t>(i);
        }
        return static_cast<int64_t>(-1);
    };
    EXPECT_EQ(firstMismatch(wantOutput, copyGpuBytes(outputGpu, stream)), -1) << "forward " << what;
    EXPECT_EQ(firstMismatch(wantGradient, copyGpuBytes(gradientGpu, stream)), -1) << "backward " << what;
}

std::vector<uint64_t> rowLengthsFor(uint64_t rows, uint64_t maxLength, uint64_t seed) {
    std::vector<uint64_t> lengths(rows);
    for (uint64_t b = 0; b < rows; ++b) lengths[b] = mix(seed * 1315423911ULL + b) % 5 == 0 ? 0 : mix(seed + 77 * b) % (maxLength + 1);
    return lengths;
}

}  // namespace

TEST(RaggedSequenceSlice, ForwardBackwardUint32ClipRowsAndIgnoreInactiveCapacity) {
    REQUIRE_CUDA_DEVICE();
    runForwardBackwardCase<uint32_t>(DataType::UINT32);
}

TEST(RaggedSequenceSlice, ForwardBackwardUint64ClipRowsAndIgnoreInactiveCapacity) {
    REQUIRE_CUDA_DEVICE();
    runForwardBackwardCase<uint64_t>(DataType::UINT64);
}

TEST(RaggedSequenceSlice, AllRowsClippedUseHostDerivedZeroOffsetsAndZeroOnlyActiveInputGradients) {
    REQUIRE_CUDA_DEVICE();
    runAllRowsClippedCase<uint32_t>();
    runAllRowsClippedCase<uint64_t>();
}

// Every element size, widths that give every packet size (1 to 16 bytes), rows of a few and of many packets, short
// and long batches, windows that start inside, at and past the rows' ends, both offset types.
TEST(RaggedSequenceSlice, MatchesReferenceAcrossWidthsAndWindows) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    const std::vector<DataType> dtypes{DataType::FP8_E4M3, DataType::BF16, DataType::FP32, DataType::FP64};
    uint64_t seed = 1;
    for (const DataType dtype : dtypes) {
        const uint64_t elementBytes = TensorDescriptor::getElementSizeInBytes(dtype);
        std::vector<uint64_t> widths{1, 3, 5};
        for (const uint64_t bytes : {2ULL, 4ULL, 8ULL, 16ULL, 48ULL, 1000ULL, 8192ULL}) {
            if (bytes % elementBytes == 0 && bytes >= elementBytes) widths.push_back(bytes / elementBytes);
        }
        for (const uint64_t width : widths) {
            for (const uint64_t rows : {1ULL, 7ULL, 300ULL}) {
                const uint64_t maxLength = width * elementBytes >= 1000 ? 9 : 40;
                for (const auto& window : std::vector<std::pair<uint64_t, uint64_t>>{{0, 1}, {0, 1000}, {3, 5}, {35, 50}}) {
                    ++seed;
                    runByteCase(dtype, width, rowLengthsFor(rows, maxLength, seed), window.first, window.second, (seed & 1) != 0, stream);
                }
            }
        }
    }
}

// Launches large enough to take the other paths: many rows of values on a 1- or 2-byte boundary (16-byte packets with
// shifted source words, and byte stores at the window's edges), many rows of aligned values (four packets a lane), and
// one long row (lanes over several blocks).
TEST(RaggedSequenceSlice, LargeLaunchesMatchReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    runByteCase(DataType::FP8_E4M3, 3, rowLengthsFor(100000, 12, 91), 2, 6, false, stream);
    runByteCase(DataType::BF16, 7, rowLengthsFor(30000, 12, 92), 0, 5, true, stream);
    runByteCase(DataType::FP8_E4M3, 301, rowLengthsFor(3000, 20, 93), 4, 9, true, stream);
    runByteCase(DataType::BF16, 64, rowLengthsFor(30000, 12, 94), 1, 4, false, stream);
    runByteCase(DataType::FP32, 1024, std::vector<uint64_t>{3000}, 17, 2500, false, stream);
    runByteCase(DataType::FP8_E4M3, 1001, std::vector<uint64_t>{2000, 0, 1500}, 100, 1800, true, stream);
}

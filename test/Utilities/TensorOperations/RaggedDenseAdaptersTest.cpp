#include "Utilities/TensorOperations/Ragged/RaggedDenseAdapters.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

#define REQUIRE_CUDA_DEVICE()                                                                                          \
    do {                                                                                                                \
        int cuda_device_count_for_test = 0;                                                                             \
        const cudaError_t cuda_status_for_test = cudaGetDeviceCount(&cuda_device_count_for_test);                       \
        if (cuda_status_for_test != cudaSuccess || cuda_device_count_for_test <= 0) {                                    \
            GTEST_SKIP() << "CUDA device is required for ragged dense adapter tests.";                                  \
        }                                                                                                               \
    } while (false)

TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);

template <typename T>
DataType dtypeFor();

template <>
DataType dtypeFor<float>() {
    return DataType::FP32;
}

template <>
DataType dtypeFor<uint32_t>() {
    return DataType::UINT32;
}

template <>
DataType dtypeFor<uint64_t>() {
    return DataType::UINT64;
}

template <>
DataType dtypeFor<int32_t>() {
    return DataType::INT32;
}

template <typename T>
Tensor makeGpuTensor(const std::vector<uint64_t>& dims, const std::vector<T>& values, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtypeFor<T>(), dims));
    EXPECT_EQ(cpu.getTotalNumElements(), values.size());
    T* cpu_ptr = cpu.getMemPtr<T>();
    for (size_t i = 0; i < values.size(); ++i) {
        cpu_ptr[i] = values[i];
    }

    Tensor gpu(gpuPlacement, TensorDescriptor(dtypeFor<T>(), dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

template <typename T>
std::vector<T> copyGpuTensor(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();

    std::vector<T> values(cpu.getTotalNumElements());
    const T* ptr = cpu.getMemPtr<T>();
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = ptr[i];
    }
    return values;
}

Tensor makeFilledGpuTensor(const std::vector<uint64_t>& dims, float value, Stream& stream) {
    Tensor gpu(gpuPlacement, TensorDescriptor(DataType::FP32, dims));
    gpu.fill(value, stream);
    stream.synchronize();
    return gpu;
}

Tensor makeValidationErrorBits() { return Tensor(gpuPlacement, TensorDescriptor(DataType::UINT32, {1})); }

uint32_t readValidationErrorBits(const Tensor& validation_error_bits, Stream& stream) {
    return copyGpuTensor<uint32_t>(validation_error_bits, stream).at(0);
}

void publishHostPartition(Tensor offsets,
                          uint64_t batch_size,
                          uint64_t max_total_values,
                          std::vector<uint64_t> host_offsets) {
    RowPartitionRuntime partition(
        offsets, RowPartitionDescriptor(batch_size, max_total_values, offsets.getDataType()));
    partition.setHostOffsets(std::move(host_offsets));
}

std::vector<uint8_t> copyGpuBytes(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(cpuPlacement);
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    const uint8_t* p = static_cast<const uint8_t*>(cpu.getMemPtr());
    return std::vector<uint8_t>(p, p + cpu.getArraySizeInBytes());
}

Tensor makeGpuBytes(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<uint8_t>& bytes, Stream& stream) {
    Tensor cpu(cpuPlacement, TensorDescriptor(dtype, dims));
    EXPECT_EQ(cpu.getArraySizeInBytes(), bytes.size());
    std::memcpy(cpu.getMemPtr(), bytes.data(), bytes.size());
    Tensor gpu(gpuPlacement, TensorDescriptor(dtype, dims));
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

uint64_t mixBits(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// One raggedFromDense and one raggedToDense against a host reference, byte for byte. Rows have the given lengths
// (each at most maxLength); the ragged capacity past the active values is poisoned and must keep its bytes, and every
// dense byte past a row's values must be the padding value as Tensor::fill stores it.
void runDenseAdapterByteCase(DataType dtype, uint64_t width, uint64_t maxLength, const std::vector<uint64_t>& lengths, double padding,
                             bool offsets64, Stream& stream) {
    constexpr uint8_t kPoison = 0xA5;
    const uint64_t batch = lengths.size();
    const uint64_t elementBytes = TensorDescriptor::getElementSizeInBytes(dtype);
    const uint64_t valueBytes = width * elementBytes;
    std::vector<uint64_t> hostOffsets{0};
    for (const uint64_t n : lengths) hostOffsets.push_back(hostOffsets.back() + n);
    const uint64_t capacity = hostOffsets.back() + 3;
    const std::string what = "elementBytes " + std::to_string(elementBytes) + " width " + std::to_string(width) + " rows " +
                             std::to_string(batch) + " maxLength " + std::to_string(maxLength) + (offsets64 ? " u64" : " u32");

    Tensor offsets(gpuPlacement, TensorDescriptor(offsets64 ? DataType::UINT64 : DataType::UINT32, {batch + 1}));
    {
        std::vector<uint8_t> bytes;
        for (const uint64_t o : hostOffsets) {
            if (offsets64) {
                bytes.insert(bytes.end(), reinterpret_cast<const uint8_t*>(&o), reinterpret_cast<const uint8_t*>(&o) + 8);
            } else {
                const uint32_t o32 = static_cast<uint32_t>(o);
                bytes.insert(bytes.end(), reinterpret_cast<const uint8_t*>(&o32), reinterpret_cast<const uint8_t*>(&o32) + 4);
            }
        }
        offsets = makeGpuBytes(offsets.getDataType(), {batch + 1}, bytes, stream);
    }
    publishHostPartition(offsets, batch, capacity, hostOffsets);

    // The padding element as Tensor::fill stores it.
    Tensor one(gpuPlacement, TensorDescriptor(dtype, {1}));
    one.fill(padding, stream);
    const std::vector<uint8_t> paddingBytes = copyGpuBytes(one, stream);

    std::vector<uint8_t> dense(batch * maxLength * valueBytes), packed(capacity * valueBytes);
    for (uint64_t i = 0; i < dense.size(); ++i) dense[i] = static_cast<uint8_t>(mixBits(i));
    for (uint64_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<uint8_t>(mixBits(i ^ 0x77777ULL));
    Tensor denseGpu = makeGpuBytes(dtype, {batch, maxLength, width}, dense, stream);
    Tensor packedGpu = makeGpuBytes(dtype, {capacity, width}, packed, stream);
    Tensor valuesGpu = makeGpuBytes(dtype, {capacity, width}, std::vector<uint8_t>(capacity * valueBytes, kPoison), stream);
    Tensor denseOutGpu = makeGpuBytes(dtype, {batch, maxLength, width}, std::vector<uint8_t>(dense.size(), kPoison), stream);
    Tensor validation_error_bits = makeValidationErrorBits();

    static_cast<void>(raggedFromDense(denseGpu, offsets, valuesGpu, validation_error_bits, stream));
    stream.synchronize();
    EXPECT_EQ(readValidationErrorBits(validation_error_bits, stream), ROW_PARTITION_VALID) << what;
    RaggedTensor ragged(packedGpu, offsets);
    raggedToDense(ragged, denseOutGpu, padding, validation_error_bits, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.getStream()), cudaSuccess) << what;
    EXPECT_EQ(readValidationErrorBits(validation_error_bits, stream), ROW_PARTITION_VALID) << what;

    std::vector<uint8_t> wantValues(capacity * valueBytes, kPoison), wantDense(dense.size());
    for (uint64_t b = 0; b < batch; ++b) {
        std::memcpy(wantValues.data() + hostOffsets[b] * valueBytes, dense.data() + b * maxLength * valueBytes, lengths[b] * valueBytes);
        uint8_t* row = wantDense.data() + b * maxLength * valueBytes;
        std::memcpy(row, packed.data() + hostOffsets[b] * valueBytes, lengths[b] * valueBytes);
        for (uint64_t i = lengths[b] * width; i < maxLength * width; ++i) std::memcpy(row + i * elementBytes, paddingBytes.data(), elementBytes);
    }
    auto firstMismatch = [](const std::vector<uint8_t>& want, const std::vector<uint8_t>& got) {
        for (uint64_t i = 0; i < want.size(); ++i) {
            if (want[i] != got[i]) return static_cast<int64_t>(i);
        }
        return static_cast<int64_t>(-1);
    };
    EXPECT_EQ(firstMismatch(wantValues, copyGpuBytes(valuesGpu, stream)), -1) << "raggedFromDense " << what;
    EXPECT_EQ(firstMismatch(wantDense, copyGpuBytes(denseOutGpu, stream)), -1) << "raggedToDense " << what;
}

std::vector<uint64_t> denseRowLengths(uint64_t rows, uint64_t maxLength, uint64_t seed) {
    std::vector<uint64_t> lengths(rows);
    for (uint64_t b = 0; b < rows; ++b) lengths[b] = mixBits(seed * 31 + b) % 5 == 0 ? 0 : mixBits(seed + 977 * b) % (maxLength + 1);
    return lengths;
}

}  // namespace

TEST(RaggedDenseAdapters, FromDenseRequiresAuthoritativeHostPartition) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor dense = makeGpuTensor<float>({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({3}, {0U, 1U, 2U}, stream);
    Tensor values = makeFilledGpuTensor({3}, -1.0F, stream);
    Tensor validation_error_bits = makeValidationErrorBits();

    EXPECT_THROW(
        static_cast<void>(raggedFromDense(dense, offsets, values, validation_error_bits, stream)),
        std::runtime_error);
}

TEST(RaggedDenseAdapters, FromDenseWithOffsetsCopiesLogicalRowsAndLeavesUnusedCapacityUntouched) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    // Dense shape [B=4, max_length=4, width=2].
    Tensor dense = makeGpuTensor<float>({4, 4, 2},
                                        {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F,
                                         10.0F, 11.0F, 12.0F, 13.0F, 14.0F, 15.0F, 16.0F, 17.0F,
                                         20.0F, 21.0F, 22.0F, 23.0F, 24.0F, 25.0F, 26.0F, 27.0F,
                                         30.0F, 31.0F, 32.0F, 33.0F, 34.0F, 35.0F, 36.0F, 37.0F},
                                        stream);
    Tensor offsets = makeGpuTensor<uint64_t>({5}, {0ULL, 2ULL, 2ULL, 5ULL, 6ULL}, stream);
    publishHostPartition(offsets, 4, 8, {0, 2, 2, 5, 6});
    Tensor values = makeFilledGpuTensor({8, 2}, -777.0F, stream);

    Tensor validation_error_bits = makeValidationErrorBits();
    RaggedTensor ragged = raggedFromDense(dense, offsets, values, validation_error_bits, stream);
    stream.synchronize();

    EXPECT_EQ(readValidationErrorBits(validation_error_bits, stream), ROW_PARTITION_VALID);
    EXPECT_TRUE(ragged.isInitialized());
    EXPECT_EQ(ragged.getBatchSize(), 4ULL);
    EXPECT_EQ(ragged.getMaxTotalValues(), 8ULL);
    EXPECT_EQ(ragged.getOffsetsDataType(), DataType::UINT64);
    EXPECT_EQ(ragged.getRowPartitionRuntime().requireHostOffsets(), (std::vector<uint64_t>{0, 2, 2, 5, 6}));
    EXPECT_EQ(copyGpuTensor<float>(values, stream),
              (std::vector<float>{0.0F, 1.0F, 2.0F, 3.0F,
                                  20.0F, 21.0F, 22.0F, 23.0F, 24.0F, 25.0F,
                                  30.0F, 31.0F,
                                  -777.0F, -777.0F, -777.0F, -777.0F}));
}

TEST(RaggedDenseAdapters, RaggedToDensePadsAndCopiesLogicalValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor values = makeGpuTensor<float>({6, 2}, {0.0F, 1.0F, 2.0F, 3.0F,
                                                20.0F, 21.0F, 22.0F, 23.0F, 24.0F, 25.0F,
                                                30.0F, 31.0F},
                                        stream);
    Tensor offsets = makeGpuTensor<uint32_t>({5}, {0U, 2U, 2U, 5U, 6U}, stream);
    publishHostPartition(offsets, 4, 6, {0, 2, 2, 5, 6});
    RaggedTensor ragged(values, offsets);
    Tensor dense(gpuPlacement, TensorDescriptor(DataType::FP32, {4, 4, 2}));

    Tensor validation_error_bits = makeValidationErrorBits();
    raggedToDense(ragged, dense, -5.0, validation_error_bits, stream);
    stream.synchronize();

    EXPECT_EQ(readValidationErrorBits(validation_error_bits, stream), ROW_PARTITION_VALID);
    EXPECT_EQ(copyGpuTensor<float>(dense, stream),
              (std::vector<float>{0.0F, 1.0F, 2.0F, 3.0F, -5.0F, -5.0F, -5.0F, -5.0F,
                                  -5.0F, -5.0F, -5.0F, -5.0F, -5.0F, -5.0F, -5.0F, -5.0F,
                                  20.0F, 21.0F, 22.0F, 23.0F, 24.0F, 25.0F, -5.0F, -5.0F,
                                  30.0F, 31.0F, -5.0F, -5.0F, -5.0F, -5.0F, -5.0F, -5.0F}));
}

TEST(RaggedDenseAdapters, RoundTripDenseOffsetsRaggedDensePreservesLogicalRowsAndPadding) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor dense = makeGpuTensor<float>({3, 3}, {1.0F, 2.0F, 3.0F, 10.0F, 11.0F, 12.0F, 20.0F, 21.0F, 22.0F}, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({4}, {0U, 2U, 2U, 3U}, stream);
    publishHostPartition(offsets, 3, 5, {0, 2, 2, 3});
    Tensor values = makeFilledGpuTensor({5}, -1.0F, stream);

    Tensor validation_error_bits = makeValidationErrorBits();
    RaggedTensor ragged = raggedFromDense(dense, offsets, values, validation_error_bits, stream);
    Tensor dense_out(gpuPlacement, TensorDescriptor(DataType::FP32, {3, 3}));
    raggedToDense(ragged, dense_out, 99.0, validation_error_bits, stream);
    stream.synchronize();

    EXPECT_EQ(readValidationErrorBits(validation_error_bits, stream), ROW_PARTITION_VALID);
    EXPECT_EQ(copyGpuTensor<float>(dense_out, stream),
              (std::vector<float>{1.0F, 2.0F, 99.0F, 99.0F, 99.0F, 99.0F, 20.0F, 99.0F, 99.0F}));
}

TEST(RaggedDenseAdapters, RejectsImplicitDenseShapeMismatch) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor dense = makeGpuTensor<float>({2, 2, 3}, {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F,
                                                 7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F},
                                        stream);
    Tensor offsets = makeGpuTensor<uint32_t>({3}, {0U, 1U, 2U}, stream);
    Tensor wrong_values(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 4}));

    Tensor validation_error_bits = makeValidationErrorBits();
    EXPECT_THROW(static_cast<void>(raggedFromDense(dense, offsets, wrong_values, validation_error_bits, stream)), std::invalid_argument);
}


TEST(RaggedDenseAdapters, InvalidOffsetsSetDeviceStatusAndDoNotWriteValues) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor dense = makeGpuTensor<float>({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({3}, {0U, 3U, 2U}, stream);
    publishHostPartition(offsets, 2, 4, {0, 1, 2});
    Tensor values = makeFilledGpuTensor({4}, -17.0F, stream);
    Tensor validation_error_bits = makeValidationErrorBits();

    static_cast<void>(raggedFromDense(dense, offsets, values, validation_error_bits, stream));
    stream.synchronize();

    const uint32_t errors = readValidationErrorBits(validation_error_bits, stream);
    EXPECT_NE(errors & ROW_PARTITION_ROW_LENGTH_EXCEEDS_MAX, 0U);
    EXPECT_NE(errors & ROW_PARTITION_OFFSETS_MUST_BE_MONOTONIC, 0U);
    EXPECT_EQ(copyGpuTensor<float>(values, stream), (std::vector<float>{-17.0F, -17.0F, -17.0F, -17.0F}));
}

TEST(RaggedDenseAdapters, RaggedToDenseInvalidOffsetsLeavePaddingOnly) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);

    Tensor values = makeGpuTensor<float>({4}, {1.0F, 2.0F, 3.0F, 4.0F}, stream);
    Tensor offsets = makeGpuTensor<uint32_t>({3}, {1U, 2U, 4U}, stream);
    publishHostPartition(offsets, 2, 4, {0, 2, 4});
    RaggedTensor ragged(values, offsets);
    Tensor dense(gpuPlacement, TensorDescriptor(DataType::FP32, {2, 2}));
    Tensor validation_error_bits = makeValidationErrorBits();

    raggedToDense(ragged, dense, 41.0, validation_error_bits, stream);
    stream.synchronize();

    EXPECT_NE(readValidationErrorBits(validation_error_bits, stream) & ROW_PARTITION_OFFSETS_MUST_START_AT_ZERO, 0U);
    EXPECT_EQ(copyGpuTensor<float>(dense, stream), (std::vector<float>{41.0F, 41.0F, 41.0F, 41.0F}));
}

// Every element size, widths that give every packet size (1 to 16 bytes), padding values of each type, short and long
// batches, both offset types.
TEST(RaggedDenseAdapters, MatchesReferenceAcrossDtypesWidthsAndPadding) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    uint64_t seed = 1;
    for (const DataType dtype : {DataType::FP8_E4M3, DataType::BF16, DataType::FP16, DataType::FP32, DataType::FP64, DataType::INT32, DataType::UINT8}) {
        const uint64_t elementBytes = TensorDescriptor::getElementSizeInBytes(dtype);
        std::vector<uint64_t> widths{1, 3, 5};
        for (const uint64_t bytes : {2ULL, 4ULL, 8ULL, 16ULL, 48ULL, 1000ULL}) {
            if (bytes % elementBytes == 0 && bytes >= elementBytes) widths.push_back(bytes / elementBytes);
        }
        for (const uint64_t width : widths) {
            for (const uint64_t rows : {1ULL, 7ULL, 300ULL}) {
                for (const uint64_t maxLength : {1ULL, 9ULL, 40ULL}) {
                    ++seed;
                    runDenseAdapterByteCase(dtype, width, maxLength, denseRowLengths(rows, maxLength, seed), -3.0 + static_cast<double>(seed % 7),
                                            (seed & 1) != 0, stream);
                }
            }
        }
    }
}

// Launches large enough to take the other paths: many rows of values on a 1- or 2-byte boundary (16-byte packets with
// shifted source words, the padding as 16-byte stores with byte stores at the edges), many rows of aligned values (four
// packets a lane), and long rows (lanes over several blocks).
TEST(RaggedDenseAdapters, LargeLaunchesMatchReference) {
    REQUIRE_CUDA_DEVICE();
    Stream stream(0);
    runDenseAdapterByteCase(DataType::FP8_E4M3, 3, 12, denseRowLengths(100000, 12, 91), 1.5, false, stream);
    runDenseAdapterByteCase(DataType::BF16, 7, 12, denseRowLengths(30000, 12, 92), -2.0, true, stream);
    runDenseAdapterByteCase(DataType::BF16, 64, 12, denseRowLengths(30000, 12, 94), 0.0, false, stream);
    runDenseAdapterByteCase(DataType::FP32, 1024, 3000, std::vector<uint64_t>{2999, 0, 1}, 7.0, false, stream);
    runDenseAdapterByteCase(DataType::FP8_E4M3, 1001, 2000, std::vector<uint64_t>{2000, 0, 1500}, -1.0, true, stream);
}

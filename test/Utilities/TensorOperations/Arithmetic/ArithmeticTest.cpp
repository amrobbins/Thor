#include "Utilities/TensorOperations/Arithmetic/Sum.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"

#include "cuda.h"
#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_fp8.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <cstring>
#include <vector>

using namespace ThorImplementation;

namespace {

// Per dtype: the Thor dtype and a scale for the values, large enough for FP16 and FP8 that some sums overflow (FP16,
// to inf) or saturate (FP8).
template <typename T>
struct SumTraits;
template <>
struct SumTraits<float> {
    static constexpr DataType dtype = DataType::FP32;
    static constexpr float scale = 1.0f;
};
template <>
struct SumTraits<__half> {
    static constexpr DataType dtype = DataType::FP16;
    static constexpr float scale = 20000.0f;
};
template <>
struct SumTraits<__nv_bfloat16> {
    static constexpr DataType dtype = DataType::BF16;
    static constexpr float scale = 1.0f;
};
template <>
struct SumTraits<__nv_fp8_e4m3> {
    static constexpr DataType dtype = DataType::FP8_E4M3;
    static constexpr float scale = 200.0f;
};
template <>
struct SumTraits<__nv_fp8_e5m2> {
    static constexpr DataType dtype = DataType::FP8_E5M2;
    static constexpr float scale = 25000.0f;
};

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

template <typename T>
T valueAt(uint64_t source, uint64_t i) {
    const float u = static_cast<float>(mix(source * 0x100000001B3ULL + i) >> 40) * 0x1p-23f - 1.0f;  // [-1, 1)
    return ThorLowPrecision::castToStorage<T>(SumTraits<T>::scale * u);
}

constexpr uint64_t kGuardElements = 32;

// Sums `count` sources of `elements` values. destShift / sourceShift move the output / the last source one element off
// 16-byte alignment (the element-by-element path). Checks every element bit for bit against the host sum (FP32 in
// source order, rounded once; one source: its bits), and that nothing past the output was written.
template <typename T>
void checkSum(uint32_t count, uint64_t elements, bool destShift, bool sourceShift, Stream &stream) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    const uint64_t slotBytes = (elements + kGuardElements) * sizeof(T);
    std::vector<Tensor> sourceTensors;
    std::vector<const void *> sources;
    std::vector<std::vector<T>> hostSources(count, std::vector<T>(elements));
    for (uint32_t k = 0; k < count; ++k) {
        for (uint64_t i = 0; i < elements; ++i) hostSources[k][i] = valueAt<T>(k, i);
        Tensor t(gpu, TensorDescriptor(DataType::UINT8, {slotBytes}));
        uint8_t *base = static_cast<uint8_t *>(t.getMemPtr()) + ((sourceShift && k == count - 1) ? sizeof(T) : 0);
        ASSERT_EQ(cudaMemcpyAsync(base, hostSources[k].data(), elements * sizeof(T), cudaMemcpyHostToDevice, stream.getStream()),
                  cudaSuccess);
        sources.push_back(base);
        sourceTensors.push_back(t);
    }
    Tensor destTensor(gpu, TensorDescriptor(DataType::UINT8, {slotBytes}));
    ASSERT_EQ(cudaMemsetAsync(destTensor.getMemPtr(), 0xA5, slotBytes, stream.getStream()), cudaSuccess);
    uint8_t *dest = static_cast<uint8_t *>(destTensor.getMemPtr()) + (destShift ? sizeof(T) : 0);

    launchSum(SumTraits<T>::dtype, dest, sources.data(), count, elements, stream);

    std::vector<uint8_t> got(slotBytes);
    ASSERT_EQ(cudaMemcpyAsync(got.data(), destTensor.getMemPtr(), slotBytes, cudaMemcpyDeviceToHost, stream.getStream()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.getStream()), cudaSuccess);
    const uint8_t *out = got.data() + (destShift ? sizeof(T) : 0);
    uint64_t mismatches = 0;
    for (uint64_t i = 0; i < elements; ++i) {
        T want = hostSources[0][i];
        if (count > 1) {
            float accum = static_cast<float>(hostSources[0][i]);
            for (uint32_t k = 1; k < count; ++k) accum += static_cast<float>(hostSources[k][i]);
            want = ThorLowPrecision::castToStorage<T>(accum);
        }
        if (std::memcmp(&want, out + i * sizeof(T), sizeof(T)) != 0) ++mismatches;
    }
    EXPECT_EQ(mismatches, 0U) << "count " << count << " elements " << elements << " destShift " << destShift << " sourceShift "
                              << sourceShift;
    const uint64_t outEnd = (destShift ? sizeof(T) : 0) + elements * sizeof(T);
    for (uint64_t b = outEnd; b < slotBytes; ++b) {
        ASSERT_EQ(got[b], 0xA5) << "byte " << b - outEnd << " past the output written; count " << count << " elements " << elements;
    }
    if (destShift) EXPECT_EQ(got[0], 0xA5);
}

template <typename T>
void checkSums(Stream &stream) {
    for (const uint32_t count : {1u, 2u, 3u, 4u, 5u, 9u, 64u}) {
        for (const uint64_t elements : {uint64_t{1}, uint64_t{15}, uint64_t{16}, uint64_t{17}, uint64_t{4101}, uint64_t{65543}}) {
            checkSum<T>(count, elements, false, false, stream);
            checkSum<T>(count, elements, true, false, stream);
            checkSum<T>(count, elements, false, true, stream);
        }
    }
}

}  // namespace

TEST(Sum, MatchesHostSumBitwise) {
    Stream stream(0);
    checkSums<float>(stream);
    checkSums<__half>(stream);
    checkSums<__nv_bfloat16>(stream);
    checkSums<__nv_fp8_e4m3>(stream);
    checkSums<__nv_fp8_e5m2>(stream);
}

TEST(Sum, RejectsUnsupportedArguments) {
    Stream stream(0);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Tensor a(gpu, TensorDescriptor(DataType::FP32, {64}));
    Tensor b(gpu, TensorDescriptor(DataType::FP32, {64}));
    Tensor c(gpu, TensorDescriptor(DataType::FP32, {64}));
    const void *two[2] = {a.getMemPtr(), b.getMemPtr()};
    EXPECT_FALSE(isSumDataType(DataType::FP64));
    EXPECT_FALSE(isSumDataType(DataType::INT32));
    EXPECT_TRUE(isSumDataType(DataType::FP8_E5M2));
    EXPECT_ANY_THROW(launchSum(DataType::FP64, c.getMemPtr(), two, 2, 16, stream));
    EXPECT_ANY_THROW(launchSum(DataType::INT32, c.getMemPtr(), two, 2, 16, stream));
    EXPECT_ANY_THROW(launchSum(DataType::FP32, c.getMemPtr(), two, 0, 16, stream));
    EXPECT_ANY_THROW(launchSum(DataType::FP32, c.getMemPtr(), two, kMaxSumSources + 1, 16, stream));
    EXPECT_ANY_THROW(launchSum(DataType::FP32, a.getMemPtr(), two, 2, 16, stream));  // the output is a source
    EXPECT_ANY_THROW(launchSum(DataType::FP32, static_cast<float *>(a.getMemPtr()) + 4, two, 2, 16, stream));  // overlaps one
    EXPECT_NO_THROW(launchSum(DataType::FP32, c.getMemPtr(), two, 2, 0, stream));  // no elements: nothing to do
    ASSERT_EQ(cudaStreamSynchronize(stream.getStream()), cudaSuccess);
}

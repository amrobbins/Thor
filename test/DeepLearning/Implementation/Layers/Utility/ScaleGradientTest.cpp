#include "DeepLearning/Implementation/Layers/Utility/ScaleGradient.h"
#include "DeepLearning/Implementation/Layers/Utility/ScaleGradientKernel.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

using namespace ThorImplementation;

namespace {

template <typename T>
struct ScaleGradientDType;

template <>
struct ScaleGradientDType<float> {
    static constexpr DataType value = DataType::FP32;
    static constexpr float tolerance = 0.0f;
};

template <>
struct ScaleGradientDType<half> {
    static constexpr DataType value = DataType::FP16;
    static constexpr float tolerance = 1.0e-3f;
};

template <>
struct ScaleGradientDType<__nv_bfloat16> {
    static constexpr DataType value = DataType::BF16;
    static constexpr float tolerance = 1.0e-2f;
};

template <typename T>
void expectBackwardScale(float scale) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    TensorDescriptor descriptor(ScaleGradientDType<T>::value, {2, 4});

    Tensor sourceCpu(cpuPlacement, descriptor);
    Tensor sourceGpu(gpuPlacement, descriptor);
    Tensor destCpu(cpuPlacement, descriptor);
    Tensor destGpu(gpuPlacement, descriptor);

    const std::vector<float> values = {1.0f, -2.0f, 3.5f, 4.25f, -5.0f, 6.0f, -7.25f, 8.5f};
    T *source = static_cast<T *>(sourceCpu.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        source[i] = T(values[i]);

    Stream stream(0);
    sourceGpu.copyFromAsync(sourceCpu, stream);

    ScaleGradient layer(scale);
    layer.backProp(std::nullopt, sourceGpu, destGpu, stream);
    destCpu.copyFromAsync(destGpu, stream);
    stream.synchronize();

    const T *dest = static_cast<const T *>(destCpu.getMemPtr());
    for (uint64_t i = 0; i < values.size(); ++i)
        EXPECT_NEAR(static_cast<float>(dest[i]), values[i] * scale, ScaleGradientDType<T>::tolerance) << "index " << i;
}

}  // namespace

TEST(ScaleGradient, BackwardScalesFp32) { expectBackwardScale<float>(0.125f); }
TEST(ScaleGradient, BackwardScalesFp16) { expectBackwardScale<half>(-0.5f); }
TEST(ScaleGradient, BackwardScalesBf16) { expectBackwardScale<__nv_bfloat16>(0.25f); }
TEST(ScaleGradient, ZeroScaleProducesZeroGradient) { expectBackwardScale<float>(0.0f); }

namespace {

template <typename T>
T scaleGradientReference(T value, float scale) {
    if constexpr (std::is_same_v<T, double>) {
        return value * static_cast<double>(scale);
    } else {
        return ThorLowPrecision::castToStorage<T>(static_cast<float>(value) * scale);
    }
}

// The kernel on `count` elements starting `offset` elements into the buffers, against the element formula bit for bit,
// with the elements before and after left as they were. An offset of 1 puts the pointers off the 16-byte boundary for
// every type (the element path); counts around a packet leave tails.
template <typename T>
void expectKernelMatchesReference(DataType dtype, bool inPlace) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    constexpr uint64_t guard = 40;
    for (const uint64_t count : {1ULL, 2ULL, 3ULL, 15ULL, 16ULL, 17ULL, 31ULL, 255ULL, 4099ULL, (1ULL << 20) + 7}) {
        for (const uint64_t offset : {0ULL, 1ULL}) {
            for (const float scale : {-1.0f, 0.5f, 0.0f, 1.0f, 3.0f, -0.3f}) {
                SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " count=" + std::to_string(count) + " offset=" +
                             std::to_string(offset) + " scale=" + std::to_string(scale) + (inPlace ? " in place" : ""));
                const uint64_t total = offset + count + guard;
                TensorDescriptor descriptor(dtype, {total});
                Tensor sourceCpu(cpuPlacement, descriptor);
                Tensor destCpu(cpuPlacement, descriptor);
                T *source = sourceCpu.getMemPtr<T>();
                T *dest = destCpu.getMemPtr<T>();
                for (uint64_t i = 0; i < total; ++i) {
                    const float value = static_cast<float>(static_cast<int>((i * 29) % 41) - 20) * 0.25f + 0.125f;
                    if constexpr (std::is_same_v<T, double>) {
                        source[i] = static_cast<double>(value) + 1.0e-9 * static_cast<double>(i % 7);
                        dest[i] = 77.0;
                    } else {
                        source[i] = ThorLowPrecision::castToStorage<T>(value);
                        dest[i] = ThorLowPrecision::castToStorage<T>(1.5f);
                    }
                }
                std::vector<T> destBefore(dest, dest + total);

                Tensor sourceGpu(gpuPlacement, descriptor);
                Tensor destGpu(gpuPlacement, descriptor);
                sourceGpu.copyFromAsync(sourceCpu, stream);
                destGpu.copyFromAsync(destCpu, stream);
                Tensor &written = inPlace ? sourceGpu : destGpu;
                launchScaleGradient(sourceGpu.getMemPtr<T>() + offset, written.getMemPtr<T>() + offset, dtype, scale, count, stream);
                Tensor resultCpu(cpuPlacement, descriptor);
                resultCpu.copyFromAsync(written, stream);
                stream.synchronize();

                const T *result = resultCpu.getMemPtr<T>();
                const T *untouched = inPlace ? source : destBefore.data();
                uint64_t wrong = 0;
                for (uint64_t i = 0; i < total; ++i) {
                    const bool scaled = i >= offset && i < offset + count;
                    const T expected = scaled ? scaleGradientReference<T>(source[i], scale) : untouched[i];
                    if (std::memcmp(&result[i], &expected, sizeof(T)) != 0 && wrong++ < 6) {
                        ADD_FAILURE() << "element " << i << (scaled ? " (scaled)" : " (outside the range)");
                    }
                }
                ASSERT_EQ(wrong, 0u);
            }
        }
    }
}

}  // namespace

TEST(ScaleGradient, KernelMatchesTheElementFormulaFp32) { expectKernelMatchesReference<float>(DataType::FP32, false); }
TEST(ScaleGradient, KernelMatchesTheElementFormulaFp16) { expectKernelMatchesReference<half>(DataType::FP16, false); }
TEST(ScaleGradient, KernelMatchesTheElementFormulaBf16) { expectKernelMatchesReference<__nv_bfloat16>(DataType::BF16, false); }
TEST(ScaleGradient, KernelMatchesTheElementFormulaFp64) { expectKernelMatchesReference<double>(DataType::FP64, false); }
TEST(ScaleGradient, KernelMatchesTheElementFormulaFp8E4M3) {
    expectKernelMatchesReference<__nv_fp8_e4m3>(DataType::FP8_E4M3, false);
}
TEST(ScaleGradient, KernelMatchesTheElementFormulaFp8E5M2) {
    expectKernelMatchesReference<__nv_fp8_e5m2>(DataType::FP8_E5M2, false);
}
TEST(ScaleGradient, KernelScalesInPlace) {
    expectKernelMatchesReference<float>(DataType::FP32, true);
    expectKernelMatchesReference<__nv_fp8_e4m3>(DataType::FP8_E4M3, true);
}

TEST(ScaleGradient, RejectsNonFiniteScale) {
    EXPECT_THROW(ScaleGradient(std::numeric_limits<float>::infinity()), std::logic_error);
    EXPECT_THROW(ScaleGradient(std::numeric_limits<float>::quiet_NaN()), std::logic_error);
}

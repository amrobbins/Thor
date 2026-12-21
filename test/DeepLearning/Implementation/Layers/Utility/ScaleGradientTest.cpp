#include "DeepLearning/Implementation/Layers/Utility/ScaleGradient.h"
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

// FP32 math, one rounding to the storage dtype.
template <typename T>
T scaleGradientReference(T value, float scale) {
    return ThorLowPrecision::castToStorage<T>(static_cast<float>(value) * scale);
}

// The layer's backward (a stamped JIT stage) against the element formula bit for bit. It matched the precompiled
// kernel it replaced bit for bit and in time (zip 2327, thor_scale_gradient_benchmark), and that kernel was deleted.
template <typename T>
void expectLayerBackwardMatchesReference(DataType dtype) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    for (const uint64_t count : {1ULL, 3ULL, 17ULL, 4099ULL, (1ULL << 20) + 7}) {
        for (const float scale : {-1.0f, 0.5f, 0.0f, 3.0f, -0.3f}) {
            SCOPED_TRACE(TensorDescriptor::getElementTypeName(dtype) + " count=" + std::to_string(count) +
                         " scale=" + std::to_string(scale));
            TensorDescriptor descriptor(dtype, {count});
            Tensor sourceCpu(cpuPlacement, descriptor);
            T *source = sourceCpu.getMemPtr<T>();
            for (uint64_t i = 0; i < count; ++i) {
                source[i] = ThorLowPrecision::castToStorage<T>(static_cast<float>(static_cast<int>((i * 29) % 41) - 20) * 0.25f +
                                                               0.125f);
            }
            Tensor sourceGpu(gpuPlacement, descriptor);
            Tensor destGpu(gpuPlacement, descriptor);
            sourceGpu.copyFromAsync(sourceCpu, stream);

            ScaleGradient layer(scale);
            layer.backProp(std::nullopt, sourceGpu, destGpu, stream);
            layer.backProp(std::nullopt, sourceGpu, destGpu, stream);  // the second run reuses the stamped plan
            Tensor resultCpu(cpuPlacement, descriptor);
            resultCpu.copyFromAsync(destGpu, stream);
            stream.synchronize();

            const T *result = resultCpu.getMemPtr<T>();
            uint64_t wrong = 0;
            for (uint64_t i = 0; i < count; ++i) {
                const T expected = scaleGradientReference<T>(source[i], scale);
                if (std::memcmp(&result[i], &expected, sizeof(T)) != 0 && wrong++ < 6) {
                    ADD_FAILURE() << "element " << i << ": " << static_cast<float>(result[i]) << " != " << static_cast<float>(expected);
                }
            }
            ASSERT_EQ(wrong, 0u);
        }
    }
}

}  // namespace

TEST(ScaleGradient, LayerBackwardMatchesTheElementFormulaFp32) { expectLayerBackwardMatchesReference<float>(DataType::FP32); }
TEST(ScaleGradient, LayerBackwardMatchesTheElementFormulaFp16) { expectLayerBackwardMatchesReference<half>(DataType::FP16); }
TEST(ScaleGradient, LayerBackwardMatchesTheElementFormulaBf16) {
    expectLayerBackwardMatchesReference<__nv_bfloat16>(DataType::BF16);
}
TEST(ScaleGradient, LayerBackwardMatchesTheElementFormulaFp8E4M3) {
    expectLayerBackwardMatchesReference<__nv_fp8_e4m3>(DataType::FP8_E4M3);
}
TEST(ScaleGradient, LayerBackwardMatchesTheElementFormulaFp8E5M2) {
    expectLayerBackwardMatchesReference<__nv_fp8_e5m2>(DataType::FP8_E5M2);
}

TEST(ScaleGradient, LayerDoesNotTakeFp64) {
    EXPECT_FALSE(ScaleGradient::supportsDataType(DataType::FP64));
    EXPECT_TRUE(ScaleGradient::supportsDataType(DataType::FP8_E4M3));
}

TEST(ScaleGradient, RejectsNonFiniteScale) {
    EXPECT_THROW(ScaleGradient(std::numeric_limits<float>::infinity()), std::logic_error);
    EXPECT_THROW(ScaleGradient(std::numeric_limits<float>::quiet_NaN()), std::logic_error);
}

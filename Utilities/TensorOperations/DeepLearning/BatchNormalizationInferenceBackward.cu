#include "Utilities/TensorOperations/DeepLearning/BatchNormalizationInferenceBackward.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "Utilities/Common/LowPrecisionFloat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ThorImplementation {
namespace {

template <typename T>
__device__ float toFloat(T value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(value);
    } else {
        return __bfloat162float(value);
    }
}

// errorOutput = errorInput * scale[c] * rsqrt(runningVariance[c] + epsilon) over an [N, C, spatial] tensor (spatial
// is 1 for [N, C]). Each thread converts 16 bytes: one division pair places its first element at (spatial position,
// channel), and the rest are carries. The channel's scale and inverse standard deviation load (and the rsqrt runs) once
// per channel the thread touches, which for 4D / 5D inputs is once per thread. The arithmetic order is the one of the
// per-element kernel this replaces, so the results are the same bits.
template <typename T, typename IndexT, bool VECTOR>
__global__ void __launch_bounds__(256) batchNormalizationInferenceBackwardKernel(const T* __restrict__ errorInput,
                                                                                 T* __restrict__ errorOutput,
                                                                                 const float* __restrict__ scale,
                                                                                 const float* __restrict__ runningVariance,
                                                                                 float epsilon,
                                                                                 IndexT numChannels,
                                                                                 IndexT spatialElements,
                                                                                 IndexT totalElements) {
    constexpr int E = 16 / static_cast<int>(sizeof(T));
    const IndexT first = (static_cast<IndexT>(blockIdx.x) * 256 + threadIdx.x) * E;
    if (first >= totalElements) {
        return;
    }
    const int count = totalElements - first < static_cast<IndexT>(E) ? static_cast<int>(totalElements - first) : E;

    const IndexT row = first / spatialElements;
    IndexT position = first - row * spatialElements;
    IndexT channel = row % numChannels;
    float channelScale = scale[channel];
    float inverseStandardDeviation = rsqrtf(runningVariance[channel] + epsilon);

    alignas(16) T values[E];
    if (VECTOR && count == E) {
        *reinterpret_cast<uint4*>(values) = *reinterpret_cast<const uint4*>(errorInput + first);
    } else {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            if (e < count) {
                values[e] = errorInput[first + e];
            }
        }
    }

#pragma unroll
    for (int e = 0; e < E; ++e) {
        if (e < count) {
            if (e > 0 && ++position == spatialElements) {
                position = 0;
                if (++channel == numChannels) {
                    channel = 0;
                }
                channelScale = scale[channel];
                inverseStandardDeviation = rsqrtf(runningVariance[channel] + epsilon);
            }
            const float gradient = toFloat(values[e]) * channelScale * inverseStandardDeviation;
            values[e] = ThorLowPrecision::castToStorage<T>(gradient);
        }
    }

    if (VECTOR && count == E) {
        *reinterpret_cast<uint4*>(errorOutput + first) = *reinterpret_cast<const uint4*>(values);
    } else {
        // The thread holding the tensor's end (or every thread, off the 16-byte boundary): element by element.
#pragma unroll 1
        for (int e = 0; e < count; ++e) {
            errorOutput[first + e] = values[e];
        }
    }
}

void validate(const Tensor& errorInput,
              const Tensor& errorOutput,
              const Tensor& scale,
              const Tensor& runningVariance,
              double epsilon,
              uint32_t numChannels,
              Stream stream) {
    THOR_THROW_IF_FALSE(errorInput.isInitialized());
    THOR_THROW_IF_FALSE(errorOutput.isInitialized());
    THOR_THROW_IF_FALSE(scale.isInitialized());
    THOR_THROW_IF_FALSE(runningVariance.isInitialized());
    THOR_THROW_IF_FALSE(stream.isInitialized());
    THOR_THROW_IF_FALSE(errorInput.getPlacement().getMemDevice() ==
                        TensorPlacement::MemDevices::GPU);
    THOR_THROW_IF_FALSE(errorOutput.getPlacement() == errorInput.getPlacement());
    THOR_THROW_IF_FALSE(scale.getPlacement() == errorInput.getPlacement());
    THOR_THROW_IF_FALSE(runningVariance.getPlacement() == errorInput.getPlacement());
    THOR_THROW_IF_FALSE(stream.getGpuNum() == errorInput.getPlacement().getDeviceNum());
    THOR_THROW_IF_FALSE(errorOutput.getDescriptor() == errorInput.getDescriptor());
    THOR_THROW_IF_FALSE(errorInput.isDenseContiguous());
    THOR_THROW_IF_FALSE(errorOutput.isDenseContiguous());
    THOR_THROW_IF_FALSE(scale.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(runningVariance.getDataType() == DataType::FP32);
    THOR_THROW_IF_FALSE(numChannels >= 1);
    THOR_THROW_IF_FALSE(scale.getDimensions() == std::vector<uint64_t>{numChannels});
    THOR_THROW_IF_FALSE(runningVariance.getDimensions() ==
                        std::vector<uint64_t>{numChannels});
    THOR_THROW_IF_FALSE(epsilon > 0.0);

    const std::vector<uint64_t> dimensions = errorInput.getDimensions();
    THOR_THROW_IF_FALSE(dimensions.size() == 2 || dimensions.size() == 4 ||
                        dimensions.size() == 5);
    THOR_THROW_IF_FALSE(dimensions.at(1) == numChannels);
    THOR_THROW_IF_FALSE(errorInput.getTotalNumElements() >= 1);
}

template <typename T, typename IndexT, bool VECTOR>
void launchIndexed(const Tensor& errorInput,
                   Tensor& errorOutput,
                   const Tensor& scale,
                   const Tensor& runningVariance,
                   float epsilon,
                   uint32_t numChannels,
                   uint64_t spatialElements,
                   uint64_t blocks,
                   Stream stream) {
    batchNormalizationInferenceBackwardKernel<T, IndexT, VECTOR><<<static_cast<uint32_t>(blocks), 256, 0, stream.getStream()>>>(
        errorInput.getMemPtr<T>(),
        errorOutput.getMemPtr<T>(),
        scale.getMemPtr<float>(),
        runningVariance.getMemPtr<float>(),
        epsilon,
        static_cast<IndexT>(numChannels),
        static_cast<IndexT>(spatialElements),
        static_cast<IndexT>(errorInput.getTotalNumElements()));
}

template <typename T>
void launchTyped(const Tensor& errorInput,
                 Tensor& errorOutput,
                 const Tensor& scale,
                 const Tensor& runningVariance,
                 float epsilon,
                 uint32_t numChannels,
                 uint64_t spatialElements,
                 Stream stream) {
    constexpr uint64_t elementsPerThread = 16 / sizeof(T);
    const uint64_t totalElements = errorInput.getTotalNumElements();
    const uint64_t blocks = ((totalElements + elementsPerThread - 1) / elementsPerThread + 255) / 256;
    THOR_THROW_IF_FALSE(blocks <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    const bool vector = reinterpret_cast<uintptr_t>(errorInput.getMemPtr()) % 16 == 0 &&
                        reinterpret_cast<uintptr_t>(errorOutput.getMemPtr()) % 16 == 0;
    // 32-bit placement arithmetic whenever every index (and the last thread's first element plus a packet) fits.
    const bool narrow = totalElements + elementsPerThread <= std::numeric_limits<uint32_t>::max();
    if (narrow) {
        if (vector) {
            launchIndexed<T, uint32_t, true>(errorInput, errorOutput, scale, runningVariance, epsilon, numChannels,
                                             spatialElements, blocks, stream);
        } else {
            launchIndexed<T, uint32_t, false>(errorInput, errorOutput, scale, runningVariance, epsilon, numChannels,
                                              spatialElements, blocks, stream);
        }
    } else if (vector) {
        launchIndexed<T, uint64_t, true>(errorInput, errorOutput, scale, runningVariance, epsilon, numChannels,
                                         spatialElements, blocks, stream);
    } else {
        launchIndexed<T, uint64_t, false>(errorInput, errorOutput, scale, runningVariance, epsilon, numChannels,
                                          spatialElements, blocks, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launchBatchNormalizationInferenceBackward(const Tensor& errorInput,
                                                Tensor& errorOutput,
                                                const Tensor& scale,
                                                const Tensor& runningVariance,
                                                double epsilon,
                                                uint32_t numChannels,
                                                Stream stream) {
    validate(errorInput,
             errorOutput,
             scale,
             runningVariance,
             epsilon,
             numChannels,
             stream);
    const std::vector<uint64_t> dimensions = errorInput.getDimensions();
    uint64_t spatialElements = 1;
    for (uint64_t dimensionIndex = 2; dimensionIndex < dimensions.size();
         ++dimensionIndex) {
        spatialElements *= dimensions.at(dimensionIndex);
    }

    ScopedGpu scopedGpu(errorInput.getPlacement().getDeviceNum());
    switch (errorInput.getDataType()) {
        case DataType::FP32:
            launchTyped<float>(errorInput,
                               errorOutput,
                               scale,
                               runningVariance,
                               static_cast<float>(epsilon),
                               numChannels,
                               spatialElements,
                               stream);
            return;
        case DataType::FP16:
            launchTyped<__half>(errorInput,
                                errorOutput,
                                scale,
                                runningVariance,
                                static_cast<float>(epsilon),
                                numChannels,
                                spatialElements,
                                stream);
            return;
        case DataType::BF16:
            launchTyped<__nv_bfloat16>(errorInput,
                                       errorOutput,
                                       scale,
                                       runningVariance,
                                       static_cast<float>(epsilon),
                                       numChannels,
                                       spatialElements,
                                       stream);
            return;
        default:
            throw std::runtime_error(
                "BatchNormalization inference backward supports FP32, FP16, and BF16 tensors.");
    }
}

}  // namespace ThorImplementation

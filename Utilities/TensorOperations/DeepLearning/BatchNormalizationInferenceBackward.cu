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

// errorOutput = errorInput * factor[c], factor[c] = scale[c] * rsqrt(runningVariance[c] + epsilon), over a channels-last
// tensor, [rows, C] in memory ([N, C], [N, H, W, C] or [N, D, H, W, C]). Each thread converts one 16-byte packet of E
// elements, so a block covers S = 256 * E consecutive elements, which touch W = min(C, S) consecutive channels (wrapping
// at C). The block first puts those W factors in shared memory, with coalesced loads and one rsqrt per channel per
// block rather than one per element; element o of the block (o < S) then reads window entry o % W, the window starting
// at the channel of the block's first element. When W is a multiple of E (C a multiple of the packet, or C >= S) a
// packet's factors are one aligned run of the window, read with 16-byte shared-memory loads.
template <typename T, typename IndexT, bool VECTOR>
__global__ void __launch_bounds__(256) batchNormalizationInferenceBackwardKernel(const T* __restrict__ errorInput,
                                                                                 T* __restrict__ errorOutput,
                                                                                 const float* __restrict__ scale,
                                                                                 const float* __restrict__ runningVariance,
                                                                                 float epsilon,
                                                                                 IndexT numChannels,
                                                                                 IndexT totalElements) {
    constexpr int E = 16 / static_cast<int>(sizeof(T));
    constexpr int S = 256 * E;
    __shared__ __align__(16) float factor[S];

    const IndexT blockFirst = static_cast<IndexT>(blockIdx.x) * S;
    const int window = numChannels < static_cast<IndexT>(S) ? static_cast<int>(numChannels) : S;
    const IndexT windowChannel = blockFirst % numChannels;
    const IndexT channelsBeforeWrap = numChannels - windowChannel;
    for (int i = threadIdx.x; i < window; i += 256) {
        const IndexT index = static_cast<IndexT>(i);
        const IndexT channel = index < channelsBeforeWrap ? windowChannel + index : index - channelsBeforeWrap;
        factor[i] = scale[channel] * rsqrtf(runningVariance[channel] + epsilon);
    }
    __syncthreads();

    const int offset = static_cast<int>(threadIdx.x) * E;
    const IndexT first = blockFirst + offset;
    if (first >= totalElements) {
        return;
    }
    const int count = totalElements - first < static_cast<IndexT>(E) ? static_cast<int>(totalElements - first) : E;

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

    // Every read stays inside the window, so the tail packet may read all E factors.
    alignas(16) float packetFactor[E];
    int entry = offset % window;
    if (window % E == 0) {
#pragma unroll
        for (int e = 0; e < E; e += 4) {
            *reinterpret_cast<float4*>(packetFactor + e) = *reinterpret_cast<const float4*>(factor + entry + e);
        }
    } else {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            packetFactor[e] = factor[entry];
            if (++entry == window) {
                entry = 0;
            }
        }
    }

#pragma unroll
    for (int e = 0; e < E; ++e) {
        if (e < count) {
            values[e] = ThorLowPrecision::castToStorage<T>(toFloat(values[e]) * packetFactor[e]);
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
    THOR_THROW_IF_FALSE(dimensions.back() == numChannels);  // channels-last
    THOR_THROW_IF_FALSE(errorInput.getTotalNumElements() >= 1);
}

template <typename T, typename IndexT, bool VECTOR>
void launchIndexed(const Tensor& errorInput,
                   Tensor& errorOutput,
                   const Tensor& scale,
                   const Tensor& runningVariance,
                   float epsilon,
                   uint32_t numChannels,
                   uint64_t blocks,
                   Stream stream) {
    batchNormalizationInferenceBackwardKernel<T, IndexT, VECTOR><<<static_cast<uint32_t>(blocks), 256, 0, stream.getStream()>>>(
        errorInput.getMemPtr<T>(),
        errorOutput.getMemPtr<T>(),
        scale.getMemPtr<float>(),
        runningVariance.getMemPtr<float>(),
        epsilon,
        static_cast<IndexT>(numChannels),
        static_cast<IndexT>(errorInput.getTotalNumElements()));
}

template <typename T>
void launchTyped(const Tensor& errorInput,
                 Tensor& errorOutput,
                 const Tensor& scale,
                 const Tensor& runningVariance,
                 float epsilon,
                 uint32_t numChannels,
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
                                             blocks, stream);
        } else {
            launchIndexed<T, uint32_t, false>(errorInput, errorOutput, scale, runningVariance, epsilon, numChannels,
                                              blocks, stream);
        }
    } else if (vector) {
        launchIndexed<T, uint64_t, true>(errorInput, errorOutput, scale, runningVariance, epsilon, numChannels,
                                         blocks, stream);
    } else {
        launchIndexed<T, uint64_t, false>(errorInput, errorOutput, scale, runningVariance, epsilon, numChannels,
                                          blocks, stream);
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

    ScopedGpu scopedGpu(errorInput.getPlacement().getDeviceNum());
    switch (errorInput.getDataType()) {
        case DataType::FP32:
            launchTyped<float>(errorInput,
                               errorOutput,
                               scale,
                               runningVariance,
                               static_cast<float>(epsilon),
                               numChannels,
                               stream);
            return;
        case DataType::FP16:
            launchTyped<__half>(errorInput,
                                errorOutput,
                                scale,
                                runningVariance,
                                static_cast<float>(epsilon),
                                numChannels,
                                stream);
            return;
        case DataType::BF16:
            launchTyped<__nv_bfloat16>(errorInput,
                                       errorOutput,
                                       scale,
                                       runningVariance,
                                       static_cast<float>(epsilon),
                                       numChannels,
                                       stream);
            return;
        default:
            throw std::runtime_error(
                "BatchNormalization inference backward supports FP32, FP16, and BF16 tensors.");
    }
}

}  // namespace ThorImplementation

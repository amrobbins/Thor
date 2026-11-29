#include "DeepLearning/Implementation/Layers/Utility/ScaleGradientKernel.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace ThorImplementation {
namespace {

// One element: FP64 scales in FP64; every other type scales in FP32 and converts back as castToStorage does.
template <typename T>
__device__ __forceinline__ T scaledGradient(T value, float scale) {
    if constexpr (std::is_same_v<T, double>) {
        return value * static_cast<double>(scale);
    } else {
        return ThorLowPrecision::castToStorage<T>(static_cast<float>(value) * scale);
    }
}

// destination = source * scale. Each thread converts 16 bytes (2 FP64, 4 FP32, 8 FP16 / BF16 or 16 FP8 elements) with
// one 16-byte load and one 16-byte store. Without VECTOR (a pointer off the 16-byte boundary) and for the elements past
// the last whole packet, the accesses are element-sized. A thread reads its packet before it writes it, so the
// destination may be the source.
template <typename T, bool VECTOR>
__global__ void __launch_bounds__(256) scaleGradientKernel(const T *source, T *destination, float scale, uint64_t numElements) {
    constexpr int E = 16 / static_cast<int>(sizeof(T));
    const uint64_t first = (static_cast<uint64_t>(blockIdx.x) * 256 + threadIdx.x) * E;
    if (first >= numElements)
        return;

    if (VECTOR && first + E <= numElements) {
        alignas(16) T values[E];
        *reinterpret_cast<uint4 *>(values) = *reinterpret_cast<const uint4 *>(source + first);
#pragma unroll
        for (int e = 0; e < E; ++e)
            values[e] = scaledGradient(values[e], scale);
        *reinterpret_cast<uint4 *>(destination + first) = *reinterpret_cast<const uint4 *>(values);
        return;
    }

    const uint64_t end = first + E < numElements ? first + E : numElements;
#pragma unroll 1
    for (uint64_t element = first; element < end; ++element)
        destination[element] = scaledGradient(source[element], scale);
}

template <typename T>
void launchTyped(const void *source, void *destination, float scale, uint64_t numElements, Stream stream) {
    constexpr uint64_t elementsPerThread = 16 / sizeof(T);
    const uint64_t blocks = ((numElements + elementsPerThread - 1) / elementsPerThread + 255) / 256;
    THOR_THROW_IF_FALSE(blocks <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    const bool vector = reinterpret_cast<uintptr_t>(source) % 16 == 0 && reinterpret_cast<uintptr_t>(destination) % 16 == 0;
    ScopedGpu scopedGpu(stream.getGpuNum());
    if (vector) {
        scaleGradientKernel<T, true><<<static_cast<uint32_t>(blocks), 256, 0, stream.getStream()>>>(
            static_cast<const T *>(source), static_cast<T *>(destination), scale, numElements);
    } else {
        scaleGradientKernel<T, false><<<static_cast<uint32_t>(blocks), 256, 0, stream.getStream()>>>(
            static_cast<const T *>(source), static_cast<T *>(destination), scale, numElements);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launchScaleGradient(const void *source,
                         void *destination,
                         DataType dataType,
                         float scale,
                         uint64_t numElements,
                         Stream stream) {
    if (numElements == 0)
        return;
    THOR_THROW_IF_FALSE(source != nullptr);
    THOR_THROW_IF_FALSE(destination != nullptr);

    switch (dataType) {
        case DataType::FP16:
            launchTyped<half>(source, destination, scale, numElements, stream);
            return;
        case DataType::BF16:
            launchTyped<__nv_bfloat16>(source, destination, scale, numElements, stream);
            return;
        case DataType::FP32:
            launchTyped<float>(source, destination, scale, numElements, stream);
            return;
        case DataType::FP64:
            launchTyped<double>(source, destination, scale, numElements, stream);
            return;
        case DataType::FP8_E4M3:
            launchTyped<__nv_fp8_e4m3>(source, destination, scale, numElements, stream);
            return;
        case DataType::FP8_E5M2:
            launchTyped<__nv_fp8_e5m2>(source, destination, scale, numElements, stream);
            return;
        default:
            THOR_THROW_LOGIC_ERROR("ScaleGradient requires a floating-point tensor storage type.");
    }
}

}  // namespace ThorImplementation

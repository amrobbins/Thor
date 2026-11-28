#include "Utilities/TensorOperations/Arithmetic/Sum.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ThorImplementation {
namespace {

// Elementwise sum of a few tensors (TensorFanout's gradient sum). Memory-bound: each thread loads one 16-byte vector
// of every source (two for two sources) before any add, so a thread's loads are in flight together, adds in FP32 in
// source order and stores the vector once. Inputs are read with an evict-first hint (they are dead after the sum);
// the output is stored to L2 (its consumer reads it next). Grid: one vector a thread (two for two sources); the last
// few elements past the last whole vector are added element by element by block 0.

constexpr uint32_t kSumThreads = 256;

template <uint32_t kCount>
struct SumSources {
    const void *p[kCount];
};

template <typename T>
__device__ __forceinline__ float elementAt(const uint4 &v, uint32_t e) {
    return static_cast<float>(reinterpret_cast<const T *>(&v)[e]);
}

// The sum of kN loaded vectors, element by element in source order, rounded once.
template <typename T, uint32_t kN>
__device__ __forceinline__ uint4 addVectors(const uint4 (&v)[kN]) {
    constexpr uint32_t kElems = 16 / sizeof(T);
    uint4 out;
    T *o = reinterpret_cast<T *>(&out);
#pragma unroll
    for (uint32_t e = 0; e < kElems; ++e) {
        float acc = elementAt<T>(v[0], e);
#pragma unroll
        for (uint32_t k = 1; k < kN; ++k) acc += elementAt<T>(v[k], e);
        o[e] = ThorLowPrecision::castToStorage<T>(acc);
    }
    return out;
}

// One element's sum, element by element in source order (the tail, and unaligned tensors).
template <typename T, uint32_t kMax>
__device__ __forceinline__ T sumElement(const SumSources<kMax> &s, uint32_t count, uint64_t i) {
    float acc = static_cast<float>(static_cast<const T *>(s.p[0])[i]);
    for (uint32_t k = 1; k < count; ++k) acc += static_cast<float>(static_cast<const T *>(s.p[k])[i]);
    return ThorLowPrecision::castToStorage<T>(acc);
}

template <typename T, uint32_t kMax>
__device__ __forceinline__ void sumTail(const SumSources<kMax> &s, uint32_t count, T *dest, uint64_t vectors, uint64_t elements) {
    constexpr uint32_t kElems = 16 / sizeof(T);
    if (blockIdx.x != 0) return;
    const uint64_t i = vectors * kElems + threadIdx.x;
    if (i < elements) dest[i] = sumElement<T>(s, count, i);
}

// 2-4 sources, kU vectors a thread.
template <typename T, uint32_t kN, uint32_t kU>
__global__ void __launch_bounds__(kSumThreads)
    sumFew(const SumSources<kN> s, T *const dest, const uint64_t vectors, const uint64_t elements) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * (kSumThreads * kU) + threadIdx.x;
    uint4 v[kU][kN];
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u) {
        const uint64_t i = first + u * kSumThreads;
        if (i < vectors) {
#pragma unroll
            for (uint32_t k = 0; k < kN; ++k) v[u][k] = __ldcs(static_cast<const uint4 *>(s.p[k]) + i);
        }
    }
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u) {
        const uint64_t i = first + u * kSumThreads;
        if (i < vectors) __stcg(reinterpret_cast<uint4 *>(dest) + i, addVectors<T, kN>(v[u]));
    }
    sumTail<T, kN>(s, kN, dest, vectors, elements);
}

// 5 to kMaxSumSources sources: one vector a thread, the sources four at a time (each four loaded before their adds).
template <typename T>
__global__ void __launch_bounds__(kSumThreads) sumMany(const SumSources<kMaxSumSources> s,
                                                       const uint32_t count,
                                                       T *const dest,
                                                       const uint64_t vectors,
                                                       const uint64_t elements) {
    constexpr uint32_t kElems = 16 / sizeof(T);
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kSumThreads + threadIdx.x;
    if (i < vectors) {
        float acc[kElems];
        const uint4 v0 = __ldcs(static_cast<const uint4 *>(s.p[0]) + i);
#pragma unroll
        for (uint32_t e = 0; e < kElems; ++e) acc[e] = elementAt<T>(v0, e);
        uint32_t k = 1;
        for (; k + 4 <= count; k += 4) {
            uint4 v[4];
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) v[j] = __ldcs(static_cast<const uint4 *>(s.p[k + j]) + i);
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
#pragma unroll
                for (uint32_t e = 0; e < kElems; ++e) acc[e] += elementAt<T>(v[j], e);
            }
        }
        for (; k < count; ++k) {
            const uint4 v = __ldcs(static_cast<const uint4 *>(s.p[k]) + i);
#pragma unroll
            for (uint32_t e = 0; e < kElems; ++e) acc[e] += elementAt<T>(v, e);
        }
        uint4 out;
        T *o = reinterpret_cast<T *>(&out);
#pragma unroll
        for (uint32_t e = 0; e < kElems; ++e) o[e] = ThorLowPrecision::castToStorage<T>(acc[e]);
        __stcg(reinterpret_cast<uint4 *>(dest) + i, out);
    }
    sumTail<T, kMaxSumSources>(s, count, dest, vectors, elements);
}

// Any pointer not 16-byte aligned: element by element, grid-stride.
template <typename T>
__global__ void __launch_bounds__(kSumThreads)
    sumUnaligned(const SumSources<kMaxSumSources> s, const uint32_t count, T *const dest, const uint64_t elements) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kSumThreads;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kSumThreads + threadIdx.x; i < elements; i += stride)
        dest[i] = sumElement<T>(s, count, i);
}

uint32_t elementBytes(DataType dataType) {
    switch (dataType) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
        default:
            THOR_UNREACHABLE();
    }
}

uint32_t gridFor(uint64_t items) {
    const uint64_t blocks = std::max<uint64_t>(1, (items + kSumThreads - 1) / kSumThreads);
    THOR_THROW_IF_FALSE(blocks <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    return static_cast<uint32_t>(blocks);
}

template <typename T>
void launchTyped(void *dest, const void *const *sources, uint32_t count, uint64_t elements, cudaStream_t stream) {
    constexpr uint32_t kElems = 16 / sizeof(T);
    T *const out = static_cast<T *>(dest);
    bool aligned = reinterpret_cast<uintptr_t>(dest) % 16 == 0;
    for (uint32_t k = 0; k < count; ++k) aligned = aligned && reinterpret_cast<uintptr_t>(sources[k]) % 16 == 0;

    SumSources<kMaxSumSources> many{};
    for (uint32_t k = 0; k < count; ++k) many.p[k] = sources[k];
    if (!aligned) {
        const uint32_t blocks = std::min<uint32_t>(gridFor(elements), 1u << 20);
        sumUnaligned<T><<<blocks, kSumThreads, 0, stream>>>(many, count, out, elements);
        return;
    }
    const uint64_t vectors = elements / kElems;
    switch (count) {
        case 2:
            sumFew<T, 2, 2><<<gridFor((vectors + 1) / 2), kSumThreads, 0, stream>>>(SumSources<2>{{sources[0], sources[1]}}, out, vectors,
                                                                                     elements);
            break;
        case 3:
            sumFew<T, 3, 1><<<gridFor(vectors), kSumThreads, 0, stream>>>(
                SumSources<3>{{sources[0], sources[1], sources[2]}}, out, vectors, elements);
            break;
        case 4:
            sumFew<T, 4, 1><<<gridFor(vectors), kSumThreads, 0, stream>>>(
                SumSources<4>{{sources[0], sources[1], sources[2], sources[3]}}, out, vectors, elements);
            break;
        default:
            sumMany<T><<<gridFor(vectors), kSumThreads, 0, stream>>>(many, count, out, vectors, elements);
            break;
    }
}

}  // namespace

bool isSumDataType(DataType dataType) {
    return dataType == DataType::FP32 || dataType == DataType::FP16 || dataType == DataType::BF16 || dataType == DataType::FP8_E4M3 ||
           dataType == DataType::FP8_E5M2;
}

void launchSum(DataType dataType, void *dest, const void *const *sources, uint32_t count, uint64_t elements, Stream stream) {
    THOR_THROW_IF_FALSE(isSumDataType(dataType));
    THOR_THROW_IF_FALSE(count >= 1 && count <= kMaxSumSources);
    THOR_THROW_IF_FALSE(sources != nullptr);
    if (elements == 0) return;
    const uint64_t bytesPerElement = elementBytes(dataType);
    THOR_THROW_IF_FALSE(elements <= std::numeric_limits<uint64_t>::max() / bytesPerElement);
    const uint64_t bytes = elements * bytesPerElement;
    THOR_THROW_IF_FALSE(dest != nullptr);
    const uintptr_t destBegin = reinterpret_cast<uintptr_t>(dest);
    for (uint32_t k = 0; k < count; ++k) {
        THOR_THROW_IF_FALSE(sources[k] != nullptr);
        const uintptr_t sourceBegin = reinterpret_cast<uintptr_t>(sources[k]);
        THOR_THROW_IF_FALSE(destBegin + bytes <= sourceBegin || sourceBegin + bytes <= destBegin);
    }

    ScopedGpu scopedGpu(stream.getGpuNum());
    const cudaStream_t s = stream.getStream();
    if (count == 1) {
        CUDA_CHECK(cudaMemcpyAsync(dest, sources[0], bytes, cudaMemcpyDeviceToDevice, s));
        return;
    }
    switch (dataType) {
        case DataType::FP32:
            launchTyped<float>(dest, sources, count, elements, s);
            break;
        case DataType::FP16:
            launchTyped<__half>(dest, sources, count, elements, s);
            break;
        case DataType::BF16:
            launchTyped<__nv_bfloat16>(dest, sources, count, elements, s);
            break;
        case DataType::FP8_E4M3:
            launchTyped<__nv_fp8_e4m3>(dest, sources, count, elements, s);
            break;
        case DataType::FP8_E5M2:
            launchTyped<__nv_fp8_e5m2>(dest, sources, count, elements, s);
            break;
        default:
            THOR_UNREACHABLE();
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ThorImplementation

// FIXME: Any math ops here are deprecated. Fill and non-math ops stay, should be re-homed and this file deleted.

#include <curand.h>
#include <curand_kernel.h>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <type_traits>
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/LowPrecisionFloat.h"
using namespace ThorImplementation;
using namespace std;

// A fill value into the element type: castToStorage, the CPU fill's rule (FP64 through FP32 into the narrow floats).
template <typename DATA_TYPE, typename VALUE_TYPE>
__device__ inline DATA_TYPE castGpuFillValue(VALUE_TYPE value) {
    return ThorLowPrecision::castToStorage<DATA_TYPE>(value);
}

// Tensor::fillRandom on the GPU (initializers, tests, benchmarks). Philox4x32-10 with one subsequence a thread:
// curand_init on it only sets a counter, where XORWOW's (the former generator) skips ahead to the subsequence by a
// matrix power a thread. A grid-stride loop on 64-bit indices, four consecutive elements a thread a step.
// - Floating types: minValue + u x range, u in (0, 1] (curand_uniform; FP64, and a range past FLT_MAX, from
//   curand_uniform2_double), clamped to [minValue, maxValue] against rounding.
// - Integer types and BOOLEAN: uniform integers in [trunc(minValue), trunc(maxValue)], as the CPU fill's
//   uniform_int_distribution: lo + the high 64 bits of r x count for a 64-bit random r (count 0 is the whole 64-bit
//   range: r itself). Exact at every width; the bias is at most count / 2^64.
namespace {

constexpr uint32_t kFillRandomThreads = 256;
constexpr uint64_t kFillRandomMostBlocks = 4096;

template <typename DATA_TYPE, typename SCALE_TYPE>
__global__ void setRandomFloatingValues(
    DATA_TYPE *mem, uint64_t numElements, SCALE_TYPE minValue, SCALE_TYPE range, SCALE_TYPE maxValue, uint64_t seed) {
    const uint64_t thread = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, thread, 0, &state);
    for (uint64_t first = thread * 4; first < numElements; first += stride * 4) {
        SCALE_TYPE u[4];
        if constexpr (std::is_same_v<SCALE_TYPE, double>) {
            const double2 a = curand_uniform2_double(&state);
            const double2 b = curand_uniform2_double(&state);
            u[0] = a.x;
            u[1] = a.y;
            u[2] = b.x;
            u[3] = b.y;
        } else {
            const float4 a = curand_uniform4(&state);
            u[0] = a.x;
            u[1] = a.y;
            u[2] = a.z;
            u[3] = a.w;
        }
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            if (first + k < numElements) {
                SCALE_TYPE value = u[k] * range + minValue;
                value = value < minValue ? minValue : (value > maxValue ? maxValue : value);
                mem[first + k] = castGpuFillValue<DATA_TYPE>(value);
            }
        }
    }
}

template <typename DATA_TYPE>
__device__ __forceinline__ DATA_TYPE integerOfBits(uint64_t bits) {
    if constexpr (std::is_same_v<DATA_TYPE, bool>) {
        return bits != 0;
    } else if constexpr (std::is_signed_v<DATA_TYPE>) {
        return static_cast<DATA_TYPE>(static_cast<int64_t>(bits));
    } else {
        return static_cast<DATA_TYPE>(bits);
    }
}

// lo: the lowest value's bits (two's complement for a signed type); count: the number of values (0: 2^64).
template <typename DATA_TYPE>
__global__ void setRandomIntegerValues(DATA_TYPE *mem, uint64_t numElements, uint64_t lo, uint64_t count, uint64_t seed) {
    const uint64_t thread = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, thread, 0, &state);
    for (uint64_t first = thread * 4; first < numElements; first += stride * 4) {
        const uint4 a = curand4(&state);
        const uint4 b = curand4(&state);
        const uint64_t r[4] = {(uint64_t(a.x) << 32) | a.y, (uint64_t(a.z) << 32) | a.w, (uint64_t(b.x) << 32) | b.y,
                               (uint64_t(b.z) << 32) | b.w};
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            if (first + k < numElements) {
                const uint64_t offset = count == 0 ? r[k] : __umul64hi(r[k], count);
                mem[first + k] = integerOfBits<DATA_TYPE>(lo + offset);
            }
        }
    }
}

}  // namespace

// The range is fillRandom's, already checked against the type (refuseRandomRangeOutsideType) and ordered.
template <typename DATA_TYPE>
void Tensor::launchGpuFillRandom(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream) {
    if (numElements == 0)
        return;
    random_device rd;
    const uint64_t seed = Tensor::getThreadIdHash64(rd());
    const uint64_t steps = (numElements + 3) / 4;
    uint64_t blocks = (steps + kFillRandomThreads - 1) / kFillRandomThreads;
    if (blocks > kFillRandomMostBlocks)
        blocks = kFillRandomMostBlocks;
    const dim3 grid(static_cast<uint32_t>(blocks));
    DATA_TYPE *typed = static_cast<DATA_TYPE *>(mem);

    if constexpr (std::is_integral_v<DATA_TYPE>) {
        uint64_t lo = 0;  // BOOLEAN: {0, 1}
        uint64_t hi = 1;
        if constexpr (std::is_signed_v<DATA_TYPE>) {
            lo = static_cast<uint64_t>(static_cast<int64_t>(std::trunc(minValue)));
            hi = static_cast<uint64_t>(static_cast<int64_t>(std::trunc(maxValue)));
        } else if constexpr (!std::is_same_v<DATA_TYPE, bool>) {
            lo = static_cast<uint64_t>(std::trunc(minValue));
            hi = static_cast<uint64_t>(std::trunc(maxValue));
        }
        const uint64_t count = hi - lo + 1;  // wraps to 0 for the whole 64-bit range
        setRandomIntegerValues<DATA_TYPE><<<grid, kFillRandomThreads, 0, stream>>>(typed, numElements, lo, count, seed);
    } else {
        const double range = maxValue - minValue;
        // FP64 in double; so is a range past FLT_MAX (FP32 and BF16 bounds can make one), which is inf in float.
        if constexpr (std::is_same_v<DATA_TYPE, double> || std::is_same_v<DATA_TYPE, float> ||
                      std::is_same_v<DATA_TYPE, __nv_bfloat16>) {
            if (std::is_same_v<DATA_TYPE, double> || std::fabs(range) > static_cast<double>(numeric_limits<float>::max())) {
                setRandomFloatingValues<DATA_TYPE, double>
                    <<<grid, kFillRandomThreads, 0, stream>>>(typed, numElements, minValue, range, maxValue, seed);
                return;
            }
        }
        if constexpr (!std::is_same_v<DATA_TYPE, double>) {
            setRandomFloatingValues<DATA_TYPE, float><<<grid, kFillRandomThreads, 0, stream>>>(
                typed, numElements, static_cast<float>(minValue), static_cast<float>(range), static_cast<float>(maxValue), seed);
        }
    }
}

template void Tensor::launchGpuFillRandom<half>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<__nv_bfloat16>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<__nv_fp8_e4m3>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<__nv_fp8_e5m2>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<float>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<double>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<int8_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<int16_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<int32_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<int64_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<uint8_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<uint16_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<uint32_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<uint64_t>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);
template void Tensor::launchGpuFillRandom<bool>(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);

// Tensor::fill on the GPU: one grid-stride kernel for every width, on 64-bit indices. Whole 16-byte vectors where the
// pointer is 16-byte aligned (every Thor allocation is), then the tail element by element, so nothing past the last
// element is written; element by element throughout otherwise.
template <typename DATA_TYPE>
__global__ void fillValue(DATA_TYPE value, DATA_TYPE *mem, uint64_t numElements, bool vectors) {
    constexpr uint32_t kPerVector = 16 / sizeof(DATA_TYPE);
    const uint64_t thread = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    uint64_t scalarFirst = 0;
    if (vectors) {
        uint64_t word = 0;  // the value's bits, repeated across 64 bits
        memcpy(&word, &value, sizeof(DATA_TYPE));
#pragma unroll
        for (uint32_t width = 8 * sizeof(DATA_TYPE); width < 64; width *= 2)
            word |= word << width;
        const ulonglong2 pattern = make_ulonglong2(word, word);
        const uint64_t numVectors = numElements / kPerVector;
        ulonglong2 *vectorMem = reinterpret_cast<ulonglong2 *>(mem);
        for (uint64_t v = thread; v < numVectors; v += stride)
            vectorMem[v] = pattern;
        scalarFirst = numVectors * kPerVector;
    }
    for (uint64_t e = scalarFirst + thread; e < numElements; e += stride)
        mem[e] = value;
}

template <typename T>
void Tensor::launchFillValueGpuKernel(T value, T *mem, uint64_t numElements, uint32_t deviceNum, Stream stream) {
    THOR_THROW_IF_FALSE(getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);
    uint32_t gpuNum = getPlacement().getDeviceNum();
    ScopedGpu scopedGpu(gpuNum);
    if (numElements == 0)
        return;

    constexpr uint32_t kThreads = 256;
    constexpr uint64_t kMostBlocks = 4096;
    const bool vectors = reinterpret_cast<uintptr_t>(mem) % 16 == 0;
    const uint64_t work = vectors ? (numElements + 16 / sizeof(T) - 1) / (16 / sizeof(T)) : numElements;
    uint64_t blocks = (work + kThreads - 1) / kThreads;
    if (blocks > kMostBlocks)
        blocks = kMostBlocks;
    fillValue<T><<<dim3(static_cast<uint32_t>(blocks)), kThreads, 0, stream>>>(value, mem, numElements, vectors);
}

template void Tensor::launchFillValueGpuKernel<half>(half value, half *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<__nv_bfloat16>(
    __nv_bfloat16 value, __nv_bfloat16 *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<__nv_fp8_e4m3>(
    __nv_fp8_e4m3 value, __nv_fp8_e4m3 *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<__nv_fp8_e5m2>(
    __nv_fp8_e5m2 value, __nv_fp8_e5m2 *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<float>(float value, float *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<double>(double value, double *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<uint8_t>(
    uint8_t value, uint8_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<uint16_t>(
    uint16_t value, uint16_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<uint32_t>(
    uint32_t value, uint32_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<uint64_t>(
    uint64_t value, uint64_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<int8_t>(int8_t value, int8_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<int16_t>(
    int16_t value, int16_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<int32_t>(
    int32_t value, int32_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<int64_t>(
    int64_t value, int64_t *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
template void Tensor::launchFillValueGpuKernel<bool>(bool value, bool *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);

template <typename DATA_TYPE>
__global__ void fillIdentityOnes(DATA_TYPE *mem, uint32_t N) {
    uint32_t index = blockIdx.x * 256 + threadIdx.x;
    if (index >= N)
        return;

    mem[uint64_t(index) * N + index] = castGpuFillValue<DATA_TYPE>(1.0f);  // N x N passes 2^32 from N = 65536
}

void Tensor::fillGpuIdentityMatrixOnes(Stream stream) {
    THOR_THROW_IF_FALSE(getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
    uint32_t gpuNum = getPlacement().getDeviceNum();
    ScopedGpu scopedGpu(gpuNum);

    DataType dataType = getDataType();
    uint32_t N = getDimensions()[0];

    dim3 blockSize(256);
    dim3 gridSize((N + 255) / 256);
    if (dataType == DataType::FP16) {
        fillIdentityOnes<half><<<gridSize, blockSize, 0, stream>>>(getMemPtr<half>(), N);
    } else if (dataType == DataType::BF16) {
        fillIdentityOnes<__nv_bfloat16><<<gridSize, blockSize, 0, stream>>>(getMemPtr<__nv_bfloat16>(), N);
    } else if (dataType == DataType::FP8_E4M3) {
        fillIdentityOnes<__nv_fp8_e4m3><<<gridSize, blockSize, 0, stream>>>(getMemPtr<__nv_fp8_e4m3>(), N);
    } else if (dataType == DataType::FP8_E5M2) {
        fillIdentityOnes<__nv_fp8_e5m2><<<gridSize, blockSize, 0, stream>>>(getMemPtr<__nv_fp8_e5m2>(), N);
    } else if (dataType == DataType::FP32) {
        fillIdentityOnes<float><<<gridSize, blockSize, 0, stream>>>(getMemPtr<float>(), N);
    } else if (dataType == DataType::FP64) {
        fillIdentityOnes<double><<<gridSize, blockSize, 0, stream>>>(getMemPtr<double>(), N);
    } else if (dataType == DataType::INT8) {
        fillIdentityOnes<int8_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<int8_t>(), N);
    } else if (dataType == DataType::INT16) {
        fillIdentityOnes<int16_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<int16_t>(), N);
    } else if (dataType == DataType::INT32) {
        fillIdentityOnes<int32_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<int32_t>(), N);
    } else if (dataType == DataType::INT64) {
        fillIdentityOnes<int64_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<int64_t>(), N);
    } else if (dataType == DataType::UINT8) {
        fillIdentityOnes<uint8_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<uint8_t>(), N);
    } else if (dataType == DataType::UINT16) {
        fillIdentityOnes<uint16_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<uint16_t>(), N);
    } else if (dataType == DataType::UINT32) {
        fillIdentityOnes<uint32_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<uint32_t>(), N);
    } else if (dataType == DataType::UINT64) {
        fillIdentityOnes<uint64_t><<<gridSize, blockSize, 0, stream>>>(getMemPtr<uint64_t>(), N);
    } else if (dataType == DataType::BOOLEAN) {
        fillIdentityOnes<bool><<<gridSize, blockSize, 0, stream>>>(getMemPtr<bool>(), N);
    } else {
        THOR_UNREACHABLE();
    }
}

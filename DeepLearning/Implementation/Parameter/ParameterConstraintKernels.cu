#include "DeepLearning/Implementation/Parameter/ParameterConstraint.h"

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ThorImplementation {

namespace {

// A scalar bound clamps in place: an element below the minimum becomes the minimum as the dtype stores it
// (Tensor::storageBitsOf), an element above the maximum becomes the maximum, and every other element, NaN included,
// keeps its bits. The kernel reads 16-byte packets and writes back only the packets in which something changed, so a
// constraint that changes little costs about one read of the tensor.
//
// Each element is compared at its own width, in a format it converts to exactly: FP16 and BF16 pairs natively, FP8
// byte pairs as FP16 pairs, FP32 as float, FP64 as double. Comparing with the double bound itself would need FP64
// (1/64 rate on consumer GPUs). The host instead turns each bound into a threshold of the element's own kind:
//   v < min  exactly when  v < the smallest stored value at or above min,
//   v > max  exactly when  v > the largest stored value at or below max,
// for every non-NaN v, since nothing stored lies between the bound and that value. The compares are ordered, so a
// NaN element compares false with both and keeps its bits.
//
// E5M2 bytes are the top bytes of the FP16 values they equal. E4M3 has no FP16 of the same bits, so its bytes compare
// as an order-preserving key: the sign, then the 7 magnitude bits shifted into an FP16 at or above 1.125, which puts
// every E4M3 number on a finite FP16 and the E4M3 NaN (magnitude 0x7F) on an FP16 NaN. The key orders -0 just below
// +0, so a threshold that is a zero is the -0 for a minimum and the +0 for a maximum, which keeps both zeros on the
// same side, as the value compare does.

constexpr uint32_t kThreads = 256;
constexpr uint32_t kPacketsPerThread = 4;
constexpr uint64_t kPacketsPerBlock = static_cast<uint64_t>(kThreads) * kPacketsPerThread;
constexpr uint32_t kPacketBytes = 16;

// Threshold and replacement bits: an element's compare key below `below` takes `belowValue`, above `above` takes
// `aboveValue`. For elements narrower than 32 bits each field is the pattern repeated across 32 bits.
struct ClampBounds {
    uint64_t below;
    uint64_t above;
    uint64_t belowValue;
    uint64_t aboveValue;
};

struct ClampLaunch {
    uint8_t* head;  // the elements before the first 16-byte boundary
    uint4* body;
    uint8_t* tail;  // the elements after the last whole packet
    uint64_t bodyPackets;
    uint32_t headElements;
    uint32_t tailElements;
    ClampBounds bounds;
};

template <typename Pair>
__device__ __forceinline__ Pair pairOf(uint32_t bits) {
    Pair pair;
    memcpy(&pair, &bits, sizeof(pair));
    return pair;
}

__device__ __forceinline__ uint32_t clampedWord(uint32_t word, uint32_t below, uint32_t above, const ClampBounds& bounds) {
    return (word & ~(below | above)) | (static_cast<uint32_t>(bounds.belowValue) & below) |
           (static_cast<uint32_t>(bounds.aboveValue) & above);
}

// FP16 or BF16: two elements per word, compared as a pair. The masks are 0xFFFF in each lane that compares true.
template <typename Pair>
struct PairClamp {
    using Element = uint16_t;

    static __device__ __forceinline__ uint32_t word(uint32_t word, const ClampBounds& bounds, uint32_t& changed) {
        const Pair value = pairOf<Pair>(word);
        const uint32_t below = __hlt2_mask(value, pairOf<Pair>(static_cast<uint32_t>(bounds.below)));
        const uint32_t above = __hgt2_mask(value, pairOf<Pair>(static_cast<uint32_t>(bounds.above)));
        changed |= below | above;
        return clampedWord(word, below, above, bounds);
    }
};

// FP8: four elements per word, as two FP16 pairs of keys (above). The pair masks pack back to one byte per element.
template <bool E4M3>
struct Fp8Clamp {
    using Element = uint8_t;

    // Bytes 0 and 1 (selector 0x4140) or 2 and 3 (0x4342) of the word, each in the low byte of a 16-bit lane, as keys.
    static __device__ __forceinline__ __half2 keys(uint32_t word, uint32_t selector) {
        const uint32_t bytes = __byte_perm(word, 0u, selector);
        if constexpr (E4M3) {
            return pairOf<__half2>(((bytes & 0x00800080u) << 8) | ((bytes & 0x007F007Fu) * 128u + 0x3CC03CC0u));
        } else {
            return pairOf<__half2>(bytes << 8);
        }
    }

    static __device__ __forceinline__ uint32_t word(uint32_t word, const ClampBounds& bounds, uint32_t& changed) {
        const __half2 low = keys(word, 0x4140u);
        const __half2 high = keys(word, 0x4342u);
        const __half2 belowKey = pairOf<__half2>(static_cast<uint32_t>(bounds.below));
        const __half2 aboveKey = pairOf<__half2>(static_cast<uint32_t>(bounds.above));
        // Byte 0 of each lane's mask, lanes in element order.
        const uint32_t below = __byte_perm(__hlt2_mask(low, belowKey), __hlt2_mask(high, belowKey), 0x6420u);
        const uint32_t above = __byte_perm(__hgt2_mask(low, aboveKey), __hgt2_mask(high, aboveKey), 0x6420u);
        changed |= below | above;
        return clampedWord(word, below, above, bounds);
    }
};

struct Fp32Clamp {
    using Element = uint32_t;

    static __device__ __forceinline__ uint32_t word(uint32_t word, const ClampBounds& bounds, uint32_t& changed) {
        const float value = __uint_as_float(word);
        const uint32_t below = value < __uint_as_float(static_cast<uint32_t>(bounds.below)) ? ~0u : 0u;
        const uint32_t above = value > __uint_as_float(static_cast<uint32_t>(bounds.above)) ? ~0u : 0u;
        changed |= below | above;
        return clampedWord(word, below, above, bounds);
    }
};

template <typename Clamp>
__device__ __forceinline__ uint4 clampPacket(uint4 packet, const ClampBounds& bounds, uint32_t& changed) {
    packet.x = Clamp::word(packet.x, bounds, changed);
    packet.y = Clamp::word(packet.y, bounds, changed);
    packet.z = Clamp::word(packet.z, bounds, changed);
    packet.w = Clamp::word(packet.w, bounds, changed);
    return packet;
}

struct Fp64Clamp {
    using Element = uint64_t;

    static __device__ __forceinline__ unsigned long long element(unsigned long long bits, const ClampBounds& bounds, uint32_t& changed) {
        const double value = __longlong_as_double(static_cast<long long>(bits));
        if (value < __longlong_as_double(static_cast<long long>(bounds.below))) {
            changed = 1;
            return bounds.belowValue;
        }
        if (value > __longlong_as_double(static_cast<long long>(bounds.above))) {
            changed = 1;
            return bounds.aboveValue;
        }
        return bits;
    }
};

template <>
__device__ __forceinline__ uint4 clampPacket<Fp64Clamp>(uint4 packet, const ClampBounds& bounds, uint32_t& changed) {
    unsigned long long elements[2];
    memcpy(elements, &packet, sizeof(packet));
    elements[0] = Fp64Clamp::element(elements[0], bounds, changed);
    elements[1] = Fp64Clamp::element(elements[1], bounds, changed);
    memcpy(&packet, elements, sizeof(packet));
    return packet;
}

// Fewer elements than a packet holds, one at a time in and out, through the packet's clamp. Only changed elements
// are stored.
template <typename Clamp>
__device__ void clampPartialPacket(uint8_t* bytes, uint32_t count, const ClampBounds& bounds) {
    using Element = typename Clamp::Element;
    constexpr uint32_t kLanes = kPacketBytes / sizeof(Element);
    Element* elements = reinterpret_cast<Element*>(bytes);
    Element lanes[kLanes] = {};
#pragma unroll
    for (uint32_t i = 0; i < kLanes; ++i) {
        if (i < count) {
            lanes[i] = elements[i];
        }
    }
    uint4 packet;
    memcpy(&packet, lanes, sizeof(packet));
    uint32_t changed = 0;
    packet = clampPacket<Clamp>(packet, bounds, changed);
    Element clamped[kLanes];
    memcpy(clamped, &packet, sizeof(packet));
#pragma unroll
    for (uint32_t i = 0; i < kLanes; ++i) {
        if (i < count && clamped[i] != lanes[i]) {
            elements[i] = clamped[i];
        }
    }
}

template <typename Clamp>
__global__ void __launch_bounds__(kThreads) clampParameterKernel(const __grid_constant__ ClampLaunch launch) {
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * kPacketsPerBlock + threadIdx.x;
    uint4 packets[kPacketsPerThread];
#pragma unroll
    for (uint32_t i = 0; i < kPacketsPerThread; ++i) {
        const uint64_t packet = first + static_cast<uint64_t>(i) * kThreads;
        if (packet < launch.bodyPackets) {
            packets[i] = launch.body[packet];
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < kPacketsPerThread; ++i) {
        const uint64_t packet = first + static_cast<uint64_t>(i) * kThreads;
        if (packet < launch.bodyPackets) {
            uint32_t changed = 0;
            const uint4 clamped = clampPacket<Clamp>(packets[i], launch.bounds, changed);
            if (changed != 0) {
                launch.body[packet] = clamped;
            }
        }
    }
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0 && launch.headElements != 0) {
            clampPartialPacket<Clamp>(launch.head, launch.headElements, launch.bounds);
        } else if (threadIdx.x == 32 && launch.tailElements != 0) {
            clampPartialPacket<Clamp>(launch.tail, launch.tailElements, launch.bounds);
        }
    }
}

// ---- Host: thresholds ----

double storedValueOf(DataType dataType, uint64_t bits) {
    switch (dataType) {
        case DataType::FP16: {
            __half_raw raw;
            raw.x = static_cast<unsigned short>(bits);
            return static_cast<double>(__half2float(half(raw)));
        }
        case DataType::BF16: {
            __nv_bfloat16_raw raw;
            raw.x = static_cast<unsigned short>(bits);
            return static_cast<double>(__bfloat162float(__nv_bfloat16(raw)));
        }
        case DataType::FP8_E4M3: {
            __nv_fp8_e4m3 value;
            value.__x = static_cast<__nv_fp8_storage_t>(bits);
            return static_cast<double>(static_cast<float>(value));
        }
        case DataType::FP8_E5M2: {
            __nv_fp8_e5m2 value;
            value.__x = static_cast<__nv_fp8_storage_t>(bits);
            return static_cast<double>(static_cast<float>(value));
        }
        case DataType::FP32: {
            float value;
            const uint32_t bits32 = static_cast<uint32_t>(bits);
            std::memcpy(&value, &bits32, sizeof(value));
            return static_cast<double>(value);
        }
        case DataType::FP64: {
            double value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
        default:
            THOR_UNREACHABLE();
    }
}

// getElementSizeInBytes is a float (it allows sub-byte types); every dtype here is a whole number of bytes.
uint64_t elementBytesOf(DataType dataType) { return static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dataType)); }

uint64_t signBitOf(DataType dataType) { return 1ULL << (8 * elementBytesOf(dataType) - 1); }

// The bits an element is compared as: its own, except FP8's FP16 keys (above).
uint64_t compareKeyOf(DataType dataType, uint64_t bits) {
    if (dataType == DataType::FP8_E5M2) {
        return bits << 8;
    }
    if (dataType == DataType::FP8_E4M3) {
        return ((bits & 0x80u) << 8) | (((bits & 0x7Fu) << 7) + 0x3CC0u);
    }
    return bits;
}

// The compare key of +infinity or -infinity: above, or below, every number of the dtype.
uint64_t infinityKeyOf(DataType dataType, bool negative) {
    switch (dataType) {
        case DataType::FP16:
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return negative ? 0xFC00u : 0x7C00u;
        case DataType::BF16:
            return negative ? 0xFF80u : 0x7F80u;
        case DataType::FP32:
            return negative ? 0xFF800000u : 0x7F800000u;
        case DataType::FP64: {
            const double infinity = negative ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
            uint64_t bits;
            std::memcpy(&bits, &infinity, sizeof(bits));
            return bits;
        }
        default:
            THOR_UNREACHABLE();
    }
}

// The key of the smallest stored value at or above `bound` (`atOrAbove`), or of the largest at or below it. The bound
// stores (Tensor::storageBitsOf, rounding to nearest, saturating for FP8) on one of the two stored neighbours of its
// value, so at most one step in sign-magnitude bits finds the value. A step past the largest E4M3 lands on its NaN:
// no value lies on that side, and the key is the infinity beyond every number.
uint64_t thresholdKeyOf(DataType dataType, double bound, bool atOrAbove) {
    const uint64_t sign = signBitOf(dataType);
    uint64_t bits = Tensor::storageBitsOf(dataType, bound);
    const double stored = storedValueOf(dataType, bits);
    if (atOrAbove ? stored < bound : stored > bound) {
        if ((bits & ~sign) == 0) {
            bits = atOrAbove ? 0 : sign;  // step from the zero on the side being stepped toward
        }
        bits = ((bits & sign) != 0) == atOrAbove ? bits - 1 : bits + 1;
    }
    if (std::isnan(storedValueOf(dataType, bits))) {
        return infinityKeyOf(dataType, !atOrAbove);
    }
    if ((bits & ~sign) == 0) {
        bits = atOrAbove ? sign : 0;  // -0 for a minimum, +0 for a maximum (E4M3's key order, above)
    }
    return compareKeyOf(dataType, bits);
}

uint64_t repeatedTo32(DataType dataType, uint64_t bits) {
    switch (elementBytesOf(dataType)) {
        case 1:
            return bits * 0x01010101u;
        case 2:
            return bits * 0x00010001u;
        default:
            return bits;
    }
}

uint64_t repeatedKeyTo32(DataType dataType, uint64_t key) {
    // FP8 compares as FP16 pairs.
    return elementBytesOf(dataType) <= 2 ? key * 0x00010001u : key;
}

template <typename Clamp>
void launchClamp(const ClampLaunch& launch, Stream stream) {
    const uint64_t blocks = launch.bodyPackets == 0 ? 1 : (launch.bodyPackets + kPacketsPerBlock - 1) / kPacketsPerBlock;
    THOR_THROW_IF_FALSE(blocks <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    clampParameterKernel<Clamp><<<static_cast<uint32_t>(blocks), kThreads, 0, stream.getStream()>>>(launch);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launchClampParameter(void* values,
                          DataType dataType,
                          uint64_t numElements,
                          bool hasMinValue,
                          double minValue,
                          bool hasMaxValue,
                          double maxValue,
                          int gpuNum,
                          Stream stream) {
    // A NaN bound compares false with everything, and nothing is below -infinity or above +infinity: such a bound
    // clamps nothing.
    hasMinValue = hasMinValue && !std::isnan(minValue) && minValue != -std::numeric_limits<double>::infinity();
    hasMaxValue = hasMaxValue && !std::isnan(maxValue) && maxValue != std::numeric_limits<double>::infinity();
    if (hasMinValue && hasMaxValue && minValue > maxValue) {
        throw std::runtime_error("launchClampParameter requires min_value <= max_value.");
    }
    if (numElements == 0 || (!hasMinValue && !hasMaxValue)) {
        return;
    }

    ClampBounds bounds;
    bounds.below = repeatedKeyTo32(dataType, hasMinValue ? thresholdKeyOf(dataType, minValue, true) : infinityKeyOf(dataType, true));
    bounds.above = repeatedKeyTo32(dataType, hasMaxValue ? thresholdKeyOf(dataType, maxValue, false) : infinityKeyOf(dataType, false));
    bounds.belowValue = hasMinValue ? repeatedTo32(dataType, Tensor::storageBitsOf(dataType, minValue)) : 0;
    bounds.aboveValue = hasMaxValue ? repeatedTo32(dataType, Tensor::storageBitsOf(dataType, maxValue)) : 0;

    const uint64_t elementBytes = elementBytesOf(dataType);
    uint8_t* const begin = static_cast<uint8_t*>(values);
    const uint64_t misalignment = reinterpret_cast<uintptr_t>(begin) % kPacketBytes;
    THOR_THROW_IF_FALSE(misalignment % elementBytes == 0);
    const uint64_t headElements = std::min<uint64_t>(numElements, misalignment == 0 ? 0 : (kPacketBytes - misalignment) / elementBytes);
    const uint64_t packetElements = kPacketBytes / elementBytes;
    const uint64_t bodyPackets = (numElements - headElements) / packetElements;

    ClampLaunch launch;
    launch.head = begin;
    launch.body = reinterpret_cast<uint4*>(begin + headElements * elementBytes);
    launch.tail = begin + (headElements + bodyPackets * packetElements) * elementBytes;
    launch.bodyPackets = bodyPackets;
    launch.headElements = static_cast<uint32_t>(headElements);
    launch.tailElements = static_cast<uint32_t>(numElements - headElements - bodyPackets * packetElements);
    launch.bounds = bounds;

    ScopedGpu scopedGpu(gpuNum);
    switch (dataType) {
        case DataType::FP16:
            launchClamp<PairClamp<__half2>>(launch, stream);
            return;
        case DataType::BF16:
            launchClamp<PairClamp<__nv_bfloat162>>(launch, stream);
            return;
        case DataType::FP8_E4M3:
            launchClamp<Fp8Clamp<true>>(launch, stream);
            return;
        case DataType::FP8_E5M2:
            launchClamp<Fp8Clamp<false>>(launch, stream);
            return;
        case DataType::FP32:
            launchClamp<Fp32Clamp>(launch, stream);
            return;
        case DataType::FP64:
            launchClamp<Fp64Clamp>(launch, stream);
            return;
        default:
            THOR_UNREACHABLE();
    }
}

}  // namespace ThorImplementation

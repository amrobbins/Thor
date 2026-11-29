#pragma once

#include "Utilities/Common/LowPrecisionFloat.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// What the precompiled kernels that convert between element types share: the accesses that move a thread's elements.
// The conversion of one element is ThorLowPrecision::castToStorage, the same as everywhere else, so a tensor converted
// on its way through a concatenate holds the bits that converting it first would give.
namespace ThorImplementation {

// BYTES bytes (1, 2, 4, 8, or a multiple of 16) from memory to a thread's elements, in the widest accesses that fit;
// from is on a boundary of the access (16 bytes for 16, 32 for more).
template <int BYTES>
__device__ __forceinline__ void loadConvertBytes(void *to, const void *from) {
    if constexpr (BYTES >= 16) {
        const uint4 *source = static_cast<const uint4 *>(__builtin_assume_aligned(from, BYTES >= 32 ? 32 : 16));
#pragma unroll
        for (int i = 0; i < BYTES / 16; ++i)
            static_cast<uint4 *>(to)[i] = source[i];
    } else if constexpr (BYTES == 8) {
        *static_cast<uint2 *>(to) = *static_cast<const uint2 *>(from);
    } else if constexpr (BYTES == 4) {
        *static_cast<unsigned int *>(to) = *static_cast<const unsigned int *>(from);
    } else if constexpr (BYTES == 2) {
        *static_cast<unsigned short *>(to) = *static_cast<const unsigned short *>(from);
    } else {
        static_assert(BYTES == 1, "accesses of 1 to 32 bytes");
        *static_cast<unsigned char *>(to) = *static_cast<const unsigned char *>(from);
    }
}

// The same accesses from a thread's elements to memory.
template <int BYTES>
__device__ __forceinline__ void storeConvertBytes(void *to, const void *from) {
    if constexpr (BYTES >= 16) {
        uint4 *dest = static_cast<uint4 *>(__builtin_assume_aligned(to, BYTES >= 32 ? 32 : 16));
#pragma unroll
        for (int i = 0; i < BYTES / 16; ++i)
            dest[i] = static_cast<const uint4 *>(from)[i];
    } else if constexpr (BYTES == 8) {
        *static_cast<uint2 *>(to) = *static_cast<const uint2 *>(from);
    } else if constexpr (BYTES == 4) {
        *static_cast<unsigned int *>(to) = *static_cast<const unsigned int *>(from);
    } else if constexpr (BYTES == 2) {
        *static_cast<unsigned short *>(to) = *static_cast<const unsigned short *>(from);
    } else {
        static_assert(BYTES == 1, "accesses of 1 to 32 bytes");
        *static_cast<unsigned char *>(to) = *static_cast<const unsigned char *>(from);
    }
}

}  // namespace ThorImplementation

#include "Utilities/Expression/TakeAlongAxisBackwardKernel.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/DataTypeConversions/ElementConverter.h"

namespace ThorImplementation {
namespace {

// The positions (first destination, inner, source length) fit 32 bits: the thread's one division pair is 32-bit.
constexpr uint32_t kNarrowPositions = 1u;
// grad_source is on a 16-byte boundary: a thread's whole packet goes out in one store.
constexpr uint32_t kPacketStores = 2u;
// A walk of a last-axis gather's fibers (inner == 1; the FiberWalk's or BlockSums') whose gradient and indices, and
// the FiberWalk's sums, all start on 16-byte boundaries: a thread reads its entries four at a time.
constexpr uint32_t kPacketEntries = 4u;

// A gradient element as FP32 (every widening is exact), as the min/max backward reads its own.
template <typename T>
__device__ inline float gatherBwToFloat(T v);

template <>
__device__ inline float gatherBwToFloat<float>(float v) {
    return v;
}

template <>
__device__ inline float gatherBwToFloat<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ inline float gatherBwToFloat<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ inline float gatherBwToFloat<__nv_fp8_e4m3>(__nv_fp8_e4m3 v) {
    return __half2float(__half(v));
}

template <>
__device__ inline float gatherBwToFloat<__nv_fp8_e5m2>(__nv_fp8_e5m2 v) {
    return __half2float(__half(v));
}

// A fiber walk into a result narrower than FP32 keeps, in each element it has reached, the number of the entry that
// reached it first (plus one; 0 is an element not reached), as the element's raw bits, until the finishing launch
// stores the element's value. So an index axis must fit the element: 65535 entries in 16 bits, 255 in 8.
__device__ inline uint32_t gatherBwOwner(__half v) { return __half_as_ushort(v); }
__device__ inline uint32_t gatherBwOwner(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }
__device__ inline uint32_t gatherBwOwner(__nv_fp8_e4m3 v) { return v.__x; }
__device__ inline uint32_t gatherBwOwner(__nv_fp8_e5m2 v) { return v.__x; }

template <typename T>
__device__ inline T gatherBwFromOwner(uint32_t owner);

template <>
__device__ inline __half gatherBwFromOwner<__half>(uint32_t owner) {
    return __ushort_as_half(static_cast<unsigned short>(owner));
}

template <>
__device__ inline __nv_bfloat16 gatherBwFromOwner<__nv_bfloat16>(uint32_t owner) {
    return __ushort_as_bfloat16(static_cast<unsigned short>(owner));
}

template <>
__device__ inline __nv_fp8_e4m3 gatherBwFromOwner<__nv_fp8_e4m3>(uint32_t owner) {
    return ThorLowPrecision::fp8E4M3FromBits(static_cast<__nv_fp8_storage_t>(owner));
}

template <>
__device__ inline __nv_fp8_e5m2 gatherBwFromOwner<__nv_fp8_e5m2>(uint32_t owner) {
    return ThorLowPrecision::fp8E5M2FromBits(static_cast<__nv_fp8_storage_t>(owner));
}

// In the walk's per-entry FP32 sums: this entry holds no sum (its gradient was added to an earlier entry's, or its
// index is out of range). A signaling NaN, which no addition produces, so it cannot be a sum.
constexpr uint32_t kNoSum = 0x7F800001u;

// The Compare path. The whole gradient in one pass, as the min/max backward's one pass writes its own (reduceMinMaxBackwardFusedKernel),
// with index_count indices a fiber where that has one winner. The result reads [outer, source_length, inner]; each
// thread owns 16 bytes of it and, for each j in order, visits its elements' entries (o, j, i) of the indices, adding
// the gradient there to the element whose k the index names. An element's entry is one fiber_step (index_count * inner)
// from the same element's in the next fiber, and inner from its next j; within a j the walk is carries.
// - inner > 1: a thread's elements are consecutive i, so its index and gradient reads are consecutive too.
// - inner == 1 (a last-axis gather): its elements are consecutive k of one fiber and share each index, read once per j.
// One division pair per thread places it. FP32 sums, converted once on the way out.
// With index_count 0 it stores +0 everywhere and reads nothing: the FiberWalk path's zeroing launch.
template <typename GradT, typename OutT, typename IdxT>
__global__ void __launch_bounds__(256) takeAlongAxisBackwardKernel(const GradT* grad,
                                                                   const IdxT* indices,
                                                                   OutT* grad_source,
                                                                   uint64_t output_numel,
                                                                   uint64_t source_length,
                                                                   uint64_t index_count,
                                                                   uint64_t inner,
                                                                   uint32_t flags) {
    constexpr int E = 16 / static_cast<int>(sizeof(OutT));
    const uint64_t first = (static_cast<uint64_t>(blockIdx.x) * 256 + threadIdx.x) * E;
    if (first >= output_numel) {
        return;
    }
    const int count = output_numel - first < static_cast<uint64_t>(E) ? static_cast<int>(output_numel - first) : E;

    // The thread's first destination (fiber, k0, i0).
    uint64_t fiber;
    uint64_t k0;
    uint64_t i0;
    if (flags & kNarrowPositions) {
        const uint32_t position = static_cast<uint32_t>(first);
        const uint32_t narrow_inner = static_cast<uint32_t>(inner);
        const uint32_t narrow_length = static_cast<uint32_t>(source_length);
        const uint32_t run = position / narrow_inner;
        const uint32_t narrow_fiber = run / narrow_length;
        i0 = position - run * narrow_inner;
        k0 = run - narrow_fiber * narrow_length;
        fiber = narrow_fiber;
    } else {
        const uint64_t run = first / inner;
        fiber = run / source_length;
        i0 = first - run * inner;
        k0 = run - fiber * source_length;
    }
    const uint64_t fiber_step = index_count * inner;

    float sum[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        sum[e] = 0.0f;
    }

    // entry: the first destination's entry of this j, (fiber * index_count + j) * inner + i0.
    uint64_t entry = fiber * fiber_step + i0;
#pragma unroll 1
    for (uint64_t j = 0; j < index_count; ++j, entry += inner) {
        uint64_t at = entry;
        uint64_t i = i0;
        uint64_t k = k0;
        uint64_t loaded = ~uint64_t{0};
        IdxT index = 0;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            if (e < count) {
                if (at != loaded) {
                    index = indices[at];
                    loaded = at;
                }
                if (static_cast<uint64_t>(index) == k) {
                    sum[e] += gatherBwToFloat<GradT>(grad[at]);
                }
                ++i;
                ++at;
                if (i == inner) {
                    i = 0;
                    at -= inner;
                    ++k;
                    if (k == source_length) {
                        k = 0;
                        at += fiber_step;
                    }
                }
            }
        }
    }

    alignas(16) OutT packet[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        packet[e] = ThorLowPrecision::castToStorage<OutT>(sum[e]);
    }
    if (count == E && (flags & kPacketStores)) {
        storeConvertBytes<16>(grad_source + first, packet);
    } else {
        // Off a 16-byte boundary, or the one thread a launch has past the last whole packet.
#pragma unroll 1
        for (int e = 0; e < count; ++e) {
            grad_source[first + e] = packet[e];
        }
    }
}

// Four consecutive entries in the widest loads that fit: one 16-byte load for UINT32 or FP32, two for UINT64, an 8-byte
// one for FP16 / BF16, a 4-byte one for FP8. from is on the boundary four entries make from a 16-byte-aligned tensor.
template <typename T>
__device__ __forceinline__ void gatherBwLoadFour(T* to, const T* from) {
    if constexpr (sizeof(T) == 8) {
        loadConvertBytes<16>(to, from);
        loadConvertBytes<16>(to + 2, from + 2);
    } else {
        loadConvertBytes<4 * static_cast<int>(sizeof(T))>(to, from);
    }
}

// Four entries stride apart, each its own load: a fiber's along an axis that is not the last, where what lies either
// side of each in memory is the neighbouring fibers' entries.
template <typename T>
__device__ __forceinline__ void gatherBwLoadFourApart(T* to, const T* from, uint64_t stride) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        to[e] = from[e * stride];
    }
}

// One entry of a fiber's walk: entry j, whose index names element column[index * inner].
// - An FP32 result: the element is the running sum. Returns nothing of use.
// - A narrower result: returns what belongs at the entry's own place in sums. That is the start of the element's sum
//   (+0 + gradient) when the entry is the first to reach the element, which gets the entry's number. Otherwise it is
//   kNoSum, and the gradient is added to the sum the element's first entry started: in memory, or in pending when that
//   entry is one of the caller's not yet stored (pending[n] is entry pending_first + n; null for none).
template <typename OutT>
__device__ __forceinline__ float fiberWalkStep(OutT* column,
                                               float* sums,
                                               uint64_t first_entry,
                                               uint64_t inner,
                                               uint64_t source_length,
                                               uint64_t j,
                                               uint64_t index,
                                               float gradient,
                                               float* pending,
                                               uint64_t pending_first) {
    if constexpr (std::is_same_v<OutT, float>) {
        if (index < source_length) {
            OutT* const element = column + index * inner;
            *element = *element + gradient;
        }
        return 0.0f;
    } else {
        if (index >= source_length) {
            return __uint_as_float(kNoSum);
        }
        OutT* const element = column + index * inner;
        const uint32_t owner = gatherBwOwner(*element);
        if (owner == 0) {
            *element = gatherBwFromOwner<OutT>(static_cast<uint32_t>(j) + 1);
            return 0.0f + gradient;
        }
        const uint64_t owner_entry = owner - 1;
        if (pending != nullptr && owner_entry >= pending_first) {
            pending[owner_entry - pending_first] = pending[owner_entry - pending_first] + gradient;
        } else {
            float* const sum = sums + (first_entry + owner_entry * inner);
            *sum = *sum + gradient;
        }
        return __uint_as_float(kNoSum);
    }
}

// Four consecutive entries of a fiber's walk into an FP32 column: what four fiberWalkSteps give, without their wait
// on one another. The column holds source_length of the fiber's elements, from first_index on, element_stride apart;
// an index outside them adds nothing. (A column in the result is the whole fiber, from 0; a BlockSums block's may be
// some of its rows.) A step reads its element, adds and stores, and the next step's read, which may be of the same
// element, has to come after that store: a walk of single steps is one read and one store behind another.
// Here the four elements are read together; each entry adds to the latest sum of its element, which is the value
// read, or the result of the latest earlier entry of the four with the same index; and the four results are stored
// in order. The same additions in the same order, so the same bits, however the four indices repeat.
template <typename IdxT>
__device__ __forceinline__ void fiberWalkFourSteps(float* column,
                                                   uint64_t element_stride,
                                                   uint64_t first_index,
                                                   uint64_t source_length,
                                                   const IdxT* index,
                                                   const float* gradient) {
    bool in_range[4];
    uint64_t element[4];
    float sum[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint64_t row = static_cast<uint64_t>(index[e]) - first_index;
        in_range[e] = row < source_length;
        element[e] = row * element_stride;
        sum[e] = 0.0f;
        if (in_range[e]) {
            sum[e] = column[element[e]];
        }
    }
    sum[0] = sum[0] + gradient[0];
#pragma unroll
    for (int e = 1; e < 4; ++e) {
        // An index out of range equals no index in range, and its own sum is not stored.
        float latest = sum[e];
#pragma unroll
        for (int earlier = 0; earlier < e; ++earlier) {
            if (index[earlier] == index[e]) {
                latest = sum[earlier];
            }
        }
        sum[e] = latest + gradient[e];
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        if (in_range[e]) {
            column[element[e]] = sum[e];
        }
    }
}

// kEntries entries of a fiber, from the one at entry, four a load where the fiber's entries are consecutive
// (gatherBwLoadFour: entry is on a packet boundary) and each by itself where they are entry_stride apart (kApart).
template <int kEntries, bool kApart, typename GradT, typename IdxT>
__device__ __forceinline__ void fiberWalkLoadBatch(IdxT* index_batch,
                                                   GradT* grad_batch,
                                                   const GradT* __restrict__ grad,
                                                   const IdxT* __restrict__ indices,
                                                   uint64_t entry,
                                                   uint64_t entry_stride) {
#pragma unroll
    for (int p = 0; p < kEntries; p += 4) {
        if constexpr (kApart) {
            gatherBwLoadFourApart<IdxT>(index_batch + p, indices + (entry + p * entry_stride), entry_stride);
            gatherBwLoadFourApart<GradT>(grad_batch + p, grad + (entry + p * entry_stride), entry_stride);
        } else {
            gatherBwLoadFour<IdxT>(index_batch + p, indices + (entry + p));
            gatherBwLoadFour<GradT>(grad_batch + p, grad + (entry + p));
        }
    }
}

// A fiber's entries from j on, kEntries at a time while that many are left. Entry j is at first_entry +
// j * entry_stride: consecutive (a stride of 1, entry j on a packet boundary) and read four a load, or apart (kApart)
// and read one a load (fiberWalkLoadBatch). A batch is walked in j order into column: four entries at a time into an
// FP32 column (fiberWalkFourSteps, which element_stride and first_index are for; 1 and 0 for a column in the
// result), one at a time otherwise (fiberWalkStep). Returns the first entry not walked.
// What a batch is for: a walker waits about one trip to memory (0.2 us on an RTX 5090) each time it has issued loads
// of entries and turns back to its sums, however many loads it issued together and wherever in the loop they sit. So
// the entries are loaded in as few groups as the registers allow. Loading them earlier does not hide the trip:
// a ring of packets, each slot reloaded a whole lap ahead of its use and compiled as written, waited a trip a packet
// and was 2.3 times slower than these batches (the tenth census, log 104). The next batch's loads are written ahead
// of this batch's steps; where the compiler puts them makes no difference that has been measured.
// A result narrower than FP32 summed in sums (the FiberWalk path) takes batches of one packet, whose four places in
// sums go out in one store.
template <int kEntries, bool kApart, typename GradT, typename OutT, typename IdxT>
__device__ __forceinline__ uint64_t fiberWalkBatches(const GradT* __restrict__ grad,
                                                     const IdxT* __restrict__ indices,
                                                     OutT* column,
                                                     float* sums,
                                                     uint64_t first_entry,
                                                     uint64_t entry_stride,
                                                     uint64_t element_stride,
                                                     uint64_t first_index,
                                                     uint64_t source_length,
                                                     uint64_t index_count,
                                                     uint64_t j) {
    constexpr bool keeps_sums = !std::is_same_v<OutT, float>;
    static_assert(kEntries % 4 == 0 && (!keeps_sums || kEntries == 4), "whole packets; one packet when sums are kept");
    static_assert(!kApart || !keeps_sums, "sums are kept for consecutive entries only");
    if (j + kEntries <= index_count) {
        alignas(16) IdxT next_indices[kEntries];
        alignas(16) GradT next_grads[kEntries];
        fiberWalkLoadBatch<kEntries, kApart, GradT, IdxT>(next_indices, next_grads, grad, indices,
                                                          first_entry + j * entry_stride, entry_stride);
#pragma unroll 1
        for (bool more = true; more; j += kEntries) {
            const uint64_t entry = first_entry + j * entry_stride;
            IdxT index_batch[kEntries];
            GradT grad_batch[kEntries];
#pragma unroll
            for (int e = 0; e < kEntries; ++e) {
                index_batch[e] = next_indices[e];
                grad_batch[e] = next_grads[e];
            }
            more = j + 2 * kEntries <= index_count;
            if (more) {
                fiberWalkLoadBatch<kEntries, kApart, GradT, IdxT>(next_indices, next_grads, grad, indices,
                                                                  entry + kEntries * entry_stride, entry_stride);
            }
            if constexpr (keeps_sums) {
                alignas(16) float pending[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    pending[e] = fiberWalkStep<OutT>(column, sums, first_entry, 1, source_length, j + e,
                                                     static_cast<uint64_t>(index_batch[e]),
                                                     gatherBwToFloat<GradT>(grad_batch[e]), pending, j);
                }
                storeConvertBytes<16>(sums + entry, pending);
            } else {
#pragma unroll
                for (int p = 0; p < kEntries; p += 4) {
                    float gradients[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        gradients[e] = gatherBwToFloat<GradT>(grad_batch[p + e]);
                    }
                    fiberWalkFourSteps<IdxT>(column, element_stride, first_index, source_length, index_batch + p, gradients);
                }
            }
        }
    }
    return j;
}

// A fiber's index_count entries, entry j at first_entry + j * entry_stride, walked in j order into column
// (fiberWalkStep), whose elements are element_stride apart and are the fiber's from first_index on, source_length of
// them. The entries go in batches of kBatchEntries (fiberWalkBatches), then four at a time, then one at a time.
// - Consecutive entries (a last-axis gather: the strides 1, first_index 0): the first head entries are read one at
//   a time, and from there an entry is on a packet boundary and the batches read four entries a load. A caller whose
//   gradient or indices are off a 16-byte boundary passes a head of index_count: every entry by itself.
// - Entries apart (kApart, a BlockSums block along another axis, into FP32 sums only): every entry is its own load,
//   so there is no boundary to reach: a head of 0.
template <int kBatchEntries, bool kApart, typename GradT, typename OutT, typename IdxT>
__device__ __forceinline__ void fiberWalkEntries(const GradT* __restrict__ grad,
                                                 const IdxT* __restrict__ indices,
                                                 OutT* column,
                                                 float* sums,
                                                 uint64_t first_entry,
                                                 uint64_t entry_stride,
                                                 uint64_t element_stride,
                                                 uint64_t first_index,
                                                 uint64_t source_length,
                                                 uint64_t index_count,
                                                 uint64_t head) {
    constexpr bool keeps_sums = !std::is_same_v<OutT, float>;
    static_assert(!kApart || !keeps_sums, "sums are kept for consecutive entries only");
    uint64_t j = 0;
#pragma unroll 1
    for (; j < head && j < index_count; ++j) {
        const uint64_t entry = first_entry + j * entry_stride;
        [[maybe_unused]] const float own = fiberWalkStep<OutT>(
            column, sums, first_entry, element_stride, source_length, j, static_cast<uint64_t>(indices[entry]) - first_index,
            gatherBwToFloat<GradT>(grad[entry]), nullptr, 0);
        if constexpr (keeps_sums) {
            sums[entry] = own;
        }
    }
    if constexpr (kBatchEntries > 4) {
        j = fiberWalkBatches<kBatchEntries, kApart, GradT, OutT, IdxT>(grad, indices, column, sums, first_entry, entry_stride,
                                                                       element_stride, first_index, source_length, index_count, j);
    }
    j = fiberWalkBatches<4, kApart, GradT, OutT, IdxT>(grad, indices, column, sums, first_entry, entry_stride, element_stride,
                                                       first_index, source_length, index_count, j);
#pragma unroll 1
    for (; j < index_count; ++j) {
        const uint64_t entry = first_entry + j * entry_stride;
        [[maybe_unused]] const float own = fiberWalkStep<OutT>(
            column, sums, first_entry, element_stride, source_length, j, static_cast<uint64_t>(indices[entry]) - first_index,
            gatherBwToFloat<GradT>(grad[entry]), nullptr, 0);
        if constexpr (keeps_sums) {
            sums[entry] = own;
        }
    }
}

// The FiberWalk path, after the result has been zeroed (the kernel above with no indices). Each thread owns one fiber:
// the (o, i) column of the result, source_length elements inner apart, and its index_count entries of the gradient and
// the indices, inner apart too. It walks the entries in j order (fiberWalkStep).
//
// An FP32 result is the running sum: element = element + gradient, from the +0 it was zeroed to, in j order, which is
// the Compare path's sum to the bit. sums is unused.
//
// A narrower result cannot hold the FP32 running sum, so the sums are kept per entry in sums (FP32, laid out as the
// gradient): the first entry to reach an element starts the element's sum at its own place and leaves its number in
// the element (gatherBwOwner); a later entry of the element finds that number and adds its gradient to that sum.
// Every other entry's place is marked kNoSum. One step an entry, however the indices repeat, and each sum is the
// Compare path's: from +0, in j order, in FP32. The finishing launch below stores them.
//
// How a thread reads its entries:
// - inner > 1: one at a time. Neighbouring threads are neighbouring i, so with an inner of a warp or more a warp's
//   reads are consecutive, and its stores are when its indices agree. The next entry is read before the current one
//   is used, so its loads do not wait behind the element's.
// - inner == 1 (kPacketEntries): a thread's entries are consecutive, and its neighbours' are a fiber away, so every
//   load is the thread's own access. It reads four entries a load, from the first that is on a packet boundary
//   (fiberWalkEntries).
//
// The block size is the launch's (fiberWalkBlockThreads): a walk of few fibers is spread over the device in small blocks.
template <typename GradT, typename OutT, typename IdxT>
__global__ void __launch_bounds__(256) takeAlongAxisBackwardFiberWalkKernel(const GradT* __restrict__ grad,
                                                                            const IdxT* __restrict__ indices,
                                                                            OutT* __restrict__ grad_source,
                                                                            float* __restrict__ sums,
                                                                            uint64_t fibers,
                                                                            uint64_t source_length,
                                                                            uint64_t index_count,
                                                                            uint64_t inner,
                                                                            uint32_t flags) {
    constexpr bool keeps_sums = !std::is_same_v<OutT, float>;
    const uint64_t fiber = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (fiber >= fibers) {
        return;
    }
    // The fiber (o, i).
    uint64_t o;
    uint64_t i;
    if (flags & kNarrowPositions) {
        const uint32_t narrow_fiber = static_cast<uint32_t>(fiber);
        const uint32_t narrow_inner = static_cast<uint32_t>(inner);
        const uint32_t narrow_o = narrow_fiber / narrow_inner;
        i = narrow_fiber - narrow_o * narrow_inner;
        o = narrow_o;
    } else {
        o = fiber / inner;
        i = fiber - o * inner;
    }
    // Entry j is at first_entry + j * inner; element k is column[k * inner].
    const uint64_t first_entry = o * index_count * inner + i;
    OutT* const column = grad_source + (o * source_length * inner + i);

    if (flags & kPacketEntries) {
        // inner == 1: entry j is first_entry + j, and it is on a packet boundary when that is a multiple of four.
        fiberWalkEntries<4, false, GradT, OutT, IdxT>(grad, indices, column, sums, first_entry, 1, 1, 0, source_length,
                                                      index_count, (4 - (first_entry & 3)) & 3);
        return;
    }

    uint64_t next_entry = first_entry;
    IdxT next_index = indices[next_entry];
    GradT next_grad = grad[next_entry];
#pragma unroll 1
    for (uint64_t j = 0; j < index_count; ++j) {
        const uint64_t entry = next_entry;
        const uint64_t index = static_cast<uint64_t>(next_index);
        const float gradient = gatherBwToFloat<GradT>(next_grad);
        next_entry += inner;
        if (j + 1 < index_count) {
            next_index = indices[next_entry];
            next_grad = grad[next_entry];
        }
        [[maybe_unused]] const float own =
            fiberWalkStep<OutT>(column, sums, first_entry, inner, source_length, j, index, gradient, nullptr, 0);
        if constexpr (keeps_sums) {
            sums[entry] = own;
        }
    }
}

// The FiberWalk path's last launch, for a result narrower than FP32: each entry that holds a sum stores it, converted
// once, in the element its index names, over the entry number the walk left there. An element has one such entry, so
// no two threads store to one element; an element no index names keeps the +0 it was zeroed to. Each thread owns four
// consecutive entries (16 bytes of sums), so the reads are consecutive; one division pair places it and the rest is
// carries.
template <typename OutT, typename IdxT>
__global__ void __launch_bounds__(256) takeAlongAxisBackwardFiberWalkFinishKernel(const float* __restrict__ sums,
                                                                                  const IdxT* __restrict__ indices,
                                                                                  OutT* __restrict__ grad_source,
                                                                                  uint64_t entries,
                                                                                  uint64_t source_length,
                                                                                  uint64_t index_count,
                                                                                  uint64_t inner,
                                                                                  uint32_t flags) {
    constexpr int E = 4;
    const uint64_t first = (static_cast<uint64_t>(blockIdx.x) * 256 + threadIdx.x) * E;
    if (first >= entries) {
        return;
    }
    const int count = entries - first < static_cast<uint64_t>(E) ? static_cast<int>(entries - first) : E;

    // The thread's first entry (o, j, i).
    uint64_t o;
    uint64_t j;
    uint64_t i;
    if (flags & kNarrowPositions) {
        const uint32_t position = static_cast<uint32_t>(first);
        const uint32_t narrow_inner = static_cast<uint32_t>(inner);
        const uint32_t narrow_count = static_cast<uint32_t>(index_count);
        const uint32_t run = position / narrow_inner;
        const uint32_t narrow_o = run / narrow_count;
        i = position - run * narrow_inner;
        j = run - narrow_o * narrow_count;
        o = narrow_o;
    } else {
        const uint64_t run = first / inner;
        o = run / index_count;
        i = first - run * inner;
        j = run - o * index_count;
    }
    // Element k of (o, i) is grad_source[block + k * inner + i].
    const uint64_t block_step = source_length * inner;
    uint64_t block = o * block_step;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        if (e < count) {
            const float sum = sums[first + e];
            if (__float_as_uint(sum) != kNoSum) {
                const uint64_t index = static_cast<uint64_t>(indices[first + e]);
                grad_source[block + index * inner + i] = ThorLowPrecision::castToStorage<OutT>(sum);
            }
            ++i;
            if (i == inner) {
                i = 0;
                ++j;
                if (j == index_count) {
                    j = 0;
                    block += block_step;
                }
            }
        }
    }
}

// The BlockSums path's block: kBlockSumsThreads threads and at most kBlockSumsFloats FP32 sums of shared memory (48 KB,
// the most a block may have on every device without asking for more).
constexpr uint32_t kBlockSumsThreads = 128;
constexpr uint32_t kBlockSumsFloats = 12288;
// The entries a BlockSums walker loads together (fiberWalkBatches). Each group of loads costs it a trip to memory,
// about 0.2 us on an RTX 5090, and a step about 20 ns: four entries a group were 68 ns a step, sixteen 40 (with
// single steps), and 32 with four steps at a time 26 (the seventh to ninth censuses, logs 101 to 103). 32 are a whole
// 128 bytes of 32-bit indices; with 64-bit indices that many would be near the registers a thread may have, so they
// stay at 16.
template <typename IdxT>
constexpr int kBlockSumsBatchEntries = sizeof(IdxT) == 8 ? 16 : 32;
// The result's type, which the BlockSums kernel takes as an argument: its walk does not depend on it, so the kernel is
// compiled for each gradient and index type only.
constexpr uint32_t kBlockSumsFp32 = 0;
constexpr uint32_t kBlockSumsFp16 = 1;
constexpr uint32_t kBlockSumsBf16 = 2;
constexpr uint32_t kBlockSumsFp8E4m3 = 3;
constexpr uint32_t kBlockSumsFp8E5m2 = 4;

// One 16-byte chunk of a BlockSums block's stores: sums [begin, end), converted once, to the same places of to. The
// whole chunk in one store where it is all the block's (E elements) and the result is on a 16-byte boundary
// (packet_stores); an element at a time otherwise.
template <typename OutT>
__device__ __forceinline__ void blockSumsStoreChunk(OutT* __restrict__ to,
                                                    const float* __restrict__ sums,
                                                    uint32_t begin,
                                                    uint32_t end,
                                                    bool packet_stores) {
    constexpr uint32_t E = 16 / static_cast<uint32_t>(sizeof(OutT));
    if (packet_stores && begin + E == end) {
        alignas(16) OutT packet[E];
#pragma unroll
        for (uint32_t e = 0; e < E; ++e) {
            packet[e] = ThorLowPrecision::castToStorage<OutT>(sums[begin + e]);
        }
        storeConvertBytes<16>(to + begin, packet);
    } else {
#pragma unroll 1
        for (uint32_t e = begin; e < end; ++e) {
            to[e] = ThorLowPrecision::castToStorage<OutT>(sums[e]);
        }
    }
}

// A BlockSums block's last step: its elements sums, converted once, to the result from first_element on. The threads
// share the stores out in chunks of 16 bytes of the result, a warp's consecutive. With the result on a 16-byte
// boundary (packet_stores), chunk q is the 16 bytes q chunks on from the boundary at or before the block's first
// element, lead elements back: every whole chunk is one store, and the elements of a chunk that reaches into a
// neighbouring block's (the first and the last can) are stored one at a time, each block storing only its own.
// Otherwise every element is stored by itself.
template <typename OutT>
__device__ __forceinline__ void blockSumsStore(void* __restrict__ grad_source,
                                               uint64_t first_element,
                                               const float* __restrict__ block_sums,
                                               uint32_t elements,
                                               bool packet_stores) {
    constexpr uint32_t E = 16 / static_cast<uint32_t>(sizeof(OutT));
    OutT* const to = static_cast<OutT*>(grad_source) + first_element;
    const uint32_t lead = packet_stores ? static_cast<uint32_t>(first_element % E) : 0;
    const uint32_t chunks = (lead + elements + E - 1) / E;
#pragma unroll 1
    for (uint32_t q = threadIdx.x; q < chunks; q += kBlockSumsThreads) {
        // The chunk is elements [q * E - lead, q * E - lead + E) of the block, those of them it has.
        const uint32_t begin = q * E < lead ? 0 : q * E - lead;
        const uint32_t past = q * E + E - lead;
        const uint32_t end = past < elements ? past : elements;
        blockSumsStoreChunk<OutT>(to, block_sums, begin, end, packet_stores);
    }
}

// The last step of a BlockSums block along an axis that is not the last (the kernel below): rows rows of sums,
// row_elements wide and sums_row_stride apart in block_sums, converted once, to rows of the result that start at
// first_element and are row_stride elements apart. Each row is shared out as blockSumsStore shares a block's
// elements: 16-byte chunks from the boundary at or before the row's first element, lead elements back, when the
// result is on a 16-byte boundary. A row has row_chunks chunks, or one fewer where its lead is shorter than the
// longest (rows start in different places of a chunk unless row_stride is a whole number of chunks). Thread x starts
// at chunk x of the block's rows * row_chunks, a warp's chunks consecutive in a row, and goes on a block's threads at
// a time, by additions: the two divisions are once a thread.
template <typename OutT>
__device__ __forceinline__ void blockSumsStoreRows(void* __restrict__ grad_source,
                                                   uint64_t first_element,
                                                   uint64_t row_stride,
                                                   const float* __restrict__ block_sums,
                                                   uint32_t sums_row_stride,
                                                   uint32_t rows,
                                                   uint32_t row_elements,
                                                   bool packet_stores) {
    constexpr uint32_t E = 16 / static_cast<uint32_t>(sizeof(OutT));
    const uint32_t longest_lead = !packet_stores ? 0 : row_stride % E == 0 ? static_cast<uint32_t>(first_element % E) : E - 1;
    const uint32_t row_chunks = (longest_lead + row_elements + E - 1) / E;
    const uint32_t rows_a_step = kBlockSumsThreads / row_chunks;
    const uint32_t chunks_a_step = kBlockSumsThreads - rows_a_step * row_chunks;
    uint32_t row = threadIdx.x / row_chunks;
    uint32_t chunk = threadIdx.x - row * row_chunks;
#pragma unroll 1
    while (row < rows) {
        const uint64_t row_first = first_element + static_cast<uint64_t>(row) * row_stride;
        const uint32_t lead = packet_stores ? static_cast<uint32_t>(row_first % E) : 0;
        // The chunk is elements [chunk * E - lead, chunk * E - lead + E) of the row, those of them it has.
        const uint32_t begin = chunk * E < lead ? 0 : chunk * E - lead;
        const uint32_t past = chunk * E + E - lead;
        const uint32_t end = past < row_elements ? past : row_elements;
        if (begin < end) {
            blockSumsStoreChunk<OutT>(static_cast<OutT*>(grad_source) + row_first, block_sums + row * sums_row_stride, begin, end,
                                      packet_stores);
        }
        row += rows_a_step;
        chunk += chunks_a_step;
        if (chunk >= row_chunks) {
            chunk -= row_chunks;
            ++row;
        }
    }
}

// The BlockSums path, for a last-axis gather (inner == 1) whose fibers are short enough that several fit a block's
// shared memory: one launch, nothing zeroed first and no scratch. A block owns block_fibers consecutive fibers, whose
// elements are consecutive in the result, and keeps their FP32 sums in shared memory:
// 1. every thread zeroes its share of the sums;
// 2. the block's first threads each walk one fiber's entries in j order (fiberWalkEntries; with
//    kPacketEntries four entries a load, kBlockSumsBatchEntries loaded together, and the steps four at a time:
//    fiberWalkFourSteps), adding each gradient to its own fiber's sum of the element the index names. This is
//    the FiberWalk's FP32 walk with the fiber's column in shared memory, so the sums are the Compare path's: from +0,
//    in j order, in FP32, however the indices repeat and however long the index axis is;
// 3. every thread stores its share of the sums, converted once, in consecutive 16-byte stores (blockSumsStore).
// The only accesses of memory outside the block are the consecutive reads of the entries and the consecutive stores
// of the result: an element's read-add-store, the FiberWalk's access a step, stays in the block.
template <typename GradT, typename IdxT>
__global__ void __launch_bounds__(kBlockSumsThreads) takeAlongAxisBackwardBlockSumsKernel(const GradT* __restrict__ grad,
                                                                                          const IdxT* __restrict__ indices,
                                                                                          void* __restrict__ grad_source,
                                                                                          uint64_t fibers,
                                                                                          uint64_t source_length,
                                                                                          uint64_t index_count,
                                                                                          uint32_t block_fibers,
                                                                                          uint32_t result_kind,
                                                                                          uint32_t flags) {
    extern __shared__ __align__(16) float take_along_axis_block_sums[];
    float* const block_sums = take_along_axis_block_sums;
    // The launch's grid is the fibers over block_fibers, rounded up, so every block has a fiber.
    const uint64_t first_fiber = static_cast<uint64_t>(blockIdx.x) * block_fibers;
    const uint64_t fibers_left = fibers - first_fiber;
    const uint32_t fibers_here = fibers_left < block_fibers ? static_cast<uint32_t>(fibers_left) : block_fibers;
    // block_fibers * source_length <= kBlockSumsFloats.
    const uint32_t length = static_cast<uint32_t>(source_length);
    const uint32_t elements = fibers_here * length;
    const uint64_t first_element = first_fiber * source_length;
    const bool packet_stores = (flags & kPacketStores) != 0;

#pragma unroll 1
    for (uint32_t e = threadIdx.x; e < elements; e += kBlockSumsThreads) {
        block_sums[e] = 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < fibers_here) {
        const uint64_t first_entry = (first_fiber + threadIdx.x) * index_count;
        const uint64_t head = (flags & kPacketEntries) ? (4 - (first_entry & 3)) & 3 : index_count;
        fiberWalkEntries<kBlockSumsBatchEntries<IdxT>, false, GradT, float, IdxT>(
            grad, indices, block_sums + threadIdx.x * length, nullptr, first_entry, 1, 1, 0, source_length, index_count, head);
    }
    __syncthreads();
    switch (result_kind) {
        case kBlockSumsFp32:
            blockSumsStore<float>(grad_source, first_element, block_sums, elements, packet_stores);
            break;
        case kBlockSumsFp16:
            blockSumsStore<__half>(grad_source, first_element, block_sums, elements, packet_stores);
            break;
        case kBlockSumsBf16:
            blockSumsStore<__nv_bfloat16>(grad_source, first_element, block_sums, elements, packet_stores);
            break;
        case kBlockSumsFp8E4m3:
            blockSumsStore<__nv_fp8_e4m3>(grad_source, first_element, block_sums, elements, packet_stores);
            break;
        default:
            blockSumsStore<__nv_fp8_e5m2>(grad_source, first_element, block_sums, elements, packet_stores);
            break;
    }
}

// The BlockSums path along an axis that is not the last (inner > 1). A fiber's elements are inner apart in the result
// and its entries inner apart in the gradient and the indices; what is consecutive in memory is the same element, or
// the same entry, of consecutive fibers. So a block owns block_fibers consecutive inner positions of one outer
// position, and tile_rows of the gather axis's source_length elements (blockIdx.y says which: all of them in a launch
// of one tile): a rectangle of the result whose rows are block_fibers consecutive elements, inner apart. Its sums are
// laid out the same way, a row after a row, so the walkers of a warp that add to one row are in consecutive words of
// shared memory. The tile is the grid's second axis, so the launch runs tile by tile, and blocks next to one another
// in it store next to one another. With the tiles of a block of fibers next to one another instead (one grid axis,
// tried so that they would read those fibers' entries together) no launch in tiles was faster on an RTX 5090 and
// most were slower: by 4% to 18% by 64 indices in 2 to 11 tiles, and by 39% by 1024 in 11 (the fifteenth census,
// log 109). The same three steps:
// 1. every thread zeroes its share of the sums;
// 2. the block's first threads each walk one fiber's entries in j order (fiberWalkEntries, entries apart: each
//    entry is its own load, kBlockSumsBatchEntries loaded together, a warp's loads of an entry consecutive across
//    its fibers; the steps four at a time), adding each gradient whose index is one of the block's rows to its
//    fiber's sum in that row. An index in another tile's rows, or out of range, adds nothing: each tile's blocks
//    read all of their fibers' entries;
// 3. every thread stores its share of the rows, converted once (blockSumsStoreRows).
// The sums are the Compare path's as the last-axis kernel's are: each from +0, in j order, in FP32.
template <typename GradT, typename IdxT>
__global__ void __launch_bounds__(kBlockSumsThreads) takeAlongAxisBackwardBlockSumsRowsKernel(const GradT* __restrict__ grad,
                                                                                              const IdxT* __restrict__ indices,
                                                                                              void* __restrict__ grad_source,
                                                                                              uint64_t source_length,
                                                                                              uint64_t index_count,
                                                                                              uint64_t inner,
                                                                                              uint32_t outer_blocks,
                                                                                              uint32_t block_fibers,
                                                                                              uint32_t tile_rows,
                                                                                              uint32_t result_kind,
                                                                                              uint32_t flags) {
    extern __shared__ __align__(16) float take_along_axis_block_sums[];
    float* const block_sums = take_along_axis_block_sums;
    // The launch's grid is outer_blocks blocks (inner over block_fibers, rounded up) for each outer position, by the
    // tiles (source_length over tile_rows, rounded up): every block has a fiber and a row.
    const uint32_t outer_position = blockIdx.x / outer_blocks;
    const uint64_t first_inner = static_cast<uint64_t>(blockIdx.x - outer_position * outer_blocks) * block_fibers;
    const uint64_t fibers_left = inner - first_inner;
    const uint32_t fibers_here = fibers_left < block_fibers ? static_cast<uint32_t>(fibers_left) : block_fibers;
    const uint64_t first_row = static_cast<uint64_t>(blockIdx.y) * tile_rows;
    const uint64_t rows_left = source_length - first_row;
    const uint32_t rows_here = rows_left < tile_rows ? static_cast<uint32_t>(rows_left) : tile_rows;
    // block_fibers * tile_rows <= kBlockSumsFloats.
    const uint32_t sums_here = rows_here * block_fibers;
    const bool packet_stores = (flags & kPacketStores) != 0;

#pragma unroll 1
    for (uint32_t e = threadIdx.x; e < sums_here; e += kBlockSumsThreads) {
        block_sums[e] = 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < fibers_here) {
        const uint64_t first_entry = outer_position * index_count * inner + first_inner + threadIdx.x;
        fiberWalkEntries<kBlockSumsBatchEntries<IdxT>, true, GradT, float, IdxT>(
            grad, indices, block_sums + threadIdx.x, nullptr, first_entry, inner, block_fibers, first_row, rows_here, index_count, 0);
    }
    __syncthreads();
    const uint64_t first_element = (outer_position * source_length + first_row) * inner + first_inner;
    switch (result_kind) {
        case kBlockSumsFp32:
            blockSumsStoreRows<float>(grad_source, first_element, inner, block_sums, block_fibers, rows_here, fibers_here, packet_stores);
            break;
        case kBlockSumsFp16:
            blockSumsStoreRows<__half>(grad_source, first_element, inner, block_sums, block_fibers, rows_here, fibers_here, packet_stores);
            break;
        case kBlockSumsBf16:
            blockSumsStoreRows<__nv_bfloat16>(grad_source, first_element, inner, block_sums, block_fibers, rows_here, fibers_here,
                                              packet_stores);
            break;
        case kBlockSumsFp8E4m3:
            blockSumsStoreRows<__nv_fp8_e4m3>(grad_source, first_element, inner, block_sums, block_fibers, rows_here, fibers_here,
                                              packet_stores);
            break;
        default:
            blockSumsStoreRows<__nv_fp8_e5m2>(grad_source, first_element, inner, block_sums, block_fibers, rows_here, fibers_here,
                                              packet_stores);
            break;
    }
}

// The path every launch takes while a detail::ScopedTakeAlongAxisBackwardPath lives: -1 none.
std::atomic<int> forced_path{-1};

// One launch's pointers and settings, handed down the dtype dispatch.
struct TakeAlongAxisBackwardLaunch {
    const void* grad;
    const void* indices;
    void* grad_source;
    float* sums;  // the caller's scratch: per-entry FP32 sums, for a FiberWalk into a result narrower than FP32
    const TakeAlongAxisBackwardGeometry& geometry;
    TakeAlongAxisBackwardPath path;
    bool wide_positions;
    cudaStream_t stream;
    // Set only by describeTakeAlongAxisBackwardLaunch: fill it in and launch nothing.
    TakeAlongAxisBackwardLaunchReport* report;
};

// The index-axis length a FiberWalk into this result type can take: the walk leaves entry numbers in the elements of a
// result narrower than FP32 (gatherBwOwner). FP32 sums in place, so any.
uint64_t fiberWalkMaxIndexCount(DataType grad_source_dtype) {
    switch (grad_source_dtype) {
        case DataType::FP32:
            return std::numeric_limits<uint64_t>::max();
        case DataType::FP16:
        case DataType::BF16:
            return 65535;
        default:
            return 255;
    }
}

// The fibers a BlockSums block of a last-axis gather owns: as many as fit its shared memory, up to one a thread. 0
// for a gather along another axis (blockSumsRows), or a fiber longer than a block's shared memory.
uint32_t blockSumsFibers(const TakeAlongAxisBackwardGeometry& geometry) {
    if (geometry.inner != 1 || geometry.source_length > kBlockSumsFloats) {
        return 0;
    }
    const uint64_t fit = kBlockSumsFloats / geometry.source_length;
    return static_cast<uint32_t>(fit < kBlockSumsThreads ? fit : kBlockSumsThreads);
}

// What a BlockSums block owns of a gather along an axis that is not the last (source_length <= kBlockSumsFloats):
// block_fibers consecutive inner positions, a row of its sums, and tile_rows of the source_length elements of the
// gather axis; the launch has tiles such blocks along that axis.
struct BlockSumsRows {
    uint32_t block_fibers;
    uint32_t tile_rows;
    uint32_t tiles;
};

// The bytes of an element of a result of this type.
uint32_t resultElementBytes(DataType grad_source_dtype) {
    switch (grad_source_dtype) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        default:
            return 1;
    }
}

// A block's rows are whole 64-byte lines of the result wherever inner is at least a line of elements:
// - as many fibers as have their whole length fit the block's shared memory, up to one a thread, rounded down to
//   whole lines, in one tile;
// - where fewer fibers than a line fit, a line of them and only as many rows as fit, in as few tiles of equal height
//   as that takes. Each tile's blocks read all of their fibers' entries, so the entries are read tiles times. Against
//   owning the few whole fibers that fit, whose rows are parts of lines that other blocks complete: 1.13x ahead in
//   3 tiles (BF16, fibers of 819: 32 fibers a block against 8) and 1.07x in 2 (FP32: 16 against 12), on an RTX 5090
//   (the twelfth census, log 106).
// With an inner shorter than a line: every inner position if their whole fibers fit (the block's part of the result
// is then consecutive: 3.7x ahead of the FiberWalk on a BF16 [2048, 256, 16] by 32 and 3.1x on [4096, 256, 8]), or
// else as many as do, rounded down to whole 16-byte stores when that is at least one (2.5x ahead on a BF16
// [1024, 819, 24] by 64, 8 fibers a block). The thirteenth and fourteenth censuses, logs 107 and 108.
BlockSumsRows blockSumsRows(const TakeAlongAxisBackwardGeometry& geometry, uint32_t element_bytes) {
    const uint32_t length = static_cast<uint32_t>(geometry.source_length);
    const uint32_t packet = 16 / element_bytes;
    const uint32_t line = 64 / element_bytes;
    const uint64_t fit = std::min<uint64_t>({kBlockSumsFloats / length, kBlockSumsThreads, geometry.inner});
    if (fit < line && geometry.inner >= line) {
        const uint32_t most_rows = kBlockSumsFloats / line;
        const uint32_t most_tiles = (length + most_rows - 1) / most_rows;
        const uint32_t tile_rows = (length + most_tiles - 1) / most_tiles;
        return {line, tile_rows, (length + tile_rows - 1) / tile_rows};
    }
    uint32_t fibers = static_cast<uint32_t>(fit);
    if (fibers < geometry.inner) {
        fibers = fibers >= line ? fibers / line * line : fibers >= packet ? fibers / packet * packet : fibers;
    }
    return {fibers, length, 1};
}

// The path a launch takes: the forced one if a scope set one, else the choice; the FiberWalk where BlockSums cannot
// run (a fiber longer than a block's shared memory), and Compare where the FiberWalk cannot.
TakeAlongAxisBackwardPath resolvePath(const TakeAlongAxisBackwardGeometry& geometry, DataType grad_source_dtype) {
    const int forced = forced_path.load(std::memory_order_relaxed);
    TakeAlongAxisBackwardPath path =
        forced >= 0 ? static_cast<TakeAlongAxisBackwardPath>(forced) : chooseTakeAlongAxisBackwardPath(geometry, grad_source_dtype);
    if (path == TakeAlongAxisBackwardPath::BlockSums && geometry.source_length > kBlockSumsFloats) {
        path = TakeAlongAxisBackwardPath::FiberWalk;
    }
    if (path == TakeAlongAxisBackwardPath::FiberWalk && geometry.index_count > fiberWalkMaxIndexCount(grad_source_dtype)) {
        path = TakeAlongAxisBackwardPath::Compare;
    }
    return path;
}

// outer * index_count * inner, which takeAlongAxisBackwardGeometry has checked does not overflow.
uint64_t entryCount(const TakeAlongAxisBackwardGeometry& geometry) {
    return geometry.outer * geometry.index_count * geometry.inner;
}

// A grid of blocks of block_threads for this many threads.
uint32_t blocksFor(uint64_t threads, uint64_t block_threads = 256) {
    const uint64_t blocks = (threads + block_threads - 1) / block_threads;
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("take_along_axis backward gradient is too large for one launch.");
    }
    return static_cast<uint32_t>(blocks);
}

// The walk's threads a block. A walk of few fibers in blocks of 256 threads reaches only as many multiprocessors as it
// has blocks, so under 65,536 fibers it goes out a warp a block. Measured on an RTX 5090 (the censuses of 2026-12-08,
// logs 94 and 95): 8,192 fibers of 1,024 entries took 0.705 ms in 32 blocks of 256 and 0.271 ms in 256 blocks of 32;
// at 32,768 fibers the small blocks are level or ahead; at 65,536 and more, blocks of 256 are.
uint32_t fiberWalkBlockThreads(uint64_t fibers) {
    constexpr uint64_t kFiberWalkSmallBlockFibers = 65536;
    return fibers < kFiberWalkSmallBlockFibers ? 32 : 256;
}

// On a 16-byte boundary, as the walk's four-entry loads and stores need their tensors to be.
bool onPacketBoundary(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; }

// The BlockSums kernel's name for a result type.
template <typename OutT>
constexpr uint32_t blockSumsResultKind() {
    if constexpr (std::is_same_v<OutT, float>) {
        return kBlockSumsFp32;
    } else if constexpr (std::is_same_v<OutT, __half>) {
        return kBlockSumsFp16;
    } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        return kBlockSumsBf16;
    } else if constexpr (std::is_same_v<OutT, __nv_fp8_e4m3>) {
        return kBlockSumsFp8E4m3;
    } else {
        static_assert(std::is_same_v<OutT, __nv_fp8_e5m2>);
        return kBlockSumsFp8E5m2;
    }
}

// The devices a BlockSums kernel has asked for shared memory on, a bit a device: kRows for the kernel along an axis
// that is not the last.
template <bool kRows, typename GradT, typename IdxT>
std::atomic<uint64_t>& blockSumsAskedForSharedMemory() {
    static std::atomic<uint64_t> asked{0};
    return asked;
}

// A BlockSums kernel is asked to run with as much of a multiprocessor's memory as shared memory as the device
// gives (the rest is its first-level cache), once a device (asked: the kernel's own): how many fibers walk at once is
// how many blocks of sums a multiprocessor holds, and the driver's own split need not hold a second 48 KB block. A
// preference: a device that does not take it runs with the driver's split.
template <typename KernelT>
void preferSharedMemoryForBlockSums(KernelT kernel, std::atomic<uint64_t>& asked) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const uint64_t bit = device >= 0 && device < 64 ? uint64_t{1} << device : 0;
    if ((asked.load(std::memory_order_relaxed) & bit) != 0) {
        return;
    }
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    asked.fetch_or(bit, std::memory_order_relaxed);
}

// A BlockSums launch of either kernel: its grid (tiles is its second axis), what a block owns, and the kernel's
// flags.
struct BlockSumsLaunch {
    uint32_t grid_x;
    uint32_t tiles;
    uint32_t block_fibers;
    uint32_t block_rows;
    uint32_t flags;
    // block_fibers * block_rows FP32 sums.
    size_t sharedBytes() const { return static_cast<size_t>(block_fibers) * block_rows * sizeof(float); }
};

// What describeTakeAlongAxisBackwardLaunch says of a BlockSums launch of kernel into a result of element_bytes.
template <typename KernelT>
void reportBlockSums(const TakeAlongAxisBackwardLaunch& launch, KernelT kernel, const BlockSumsLaunch& blocks, size_t element_bytes) {
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    TakeAlongAxisBackwardLaunchReport& report = *launch.report;
    report.path = launch.path;
    report.grid_x = blocks.grid_x;
    report.tiles = blocks.tiles;
    report.block_x = kBlockSumsThreads;
    report.block_fibers = blocks.block_fibers;
    report.block_rows = blocks.block_rows;
    report.dynamic_shared_bytes = static_cast<int>(blocks.sharedBytes());
    report.elements_per_thread = static_cast<uint32_t>(16 / element_bytes);
    report.packet_stores = (blocks.flags & kPacketStores) != 0;
    report.packet_entries = (blocks.flags & kPacketEntries) != 0;
    report.registers_per_thread = attributes.numRegs;
    report.local_bytes_per_thread = static_cast<int>(attributes.localSizeBytes);
    report.static_shared_bytes = static_cast<int>(attributes.sharedSizeBytes);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &report.blocks_per_multiprocessor, kernel, static_cast<int>(kBlockSumsThreads), blocks.sharedBytes()));
}

// The BlockSums path's one launch along an axis that is not the last: for each outer position a block for every
// block_fibers inner positions, by the tiles (blockSumsRows). Whole 16-byte stores where the result starts on a
// 16-byte boundary; the entries are each their own load whatever the gradient's and the indices' alignment.
template <typename GradT, typename OutT, typename IdxT>
void launchTypedBlockSumsRows(const TakeAlongAxisBackwardLaunch& launch) {
    const TakeAlongAxisBackwardGeometry& geometry = launch.geometry;
    const BlockSumsRows rows = blockSumsRows(geometry, sizeof(OutT));
    const uint64_t outer_blocks = (geometry.inner + rows.block_fibers - 1) / rows.block_fibers;
    const BlockSumsLaunch blocks{blocksFor(geometry.outer * outer_blocks, 1), rows.tiles, rows.block_fibers, rows.tile_rows,
                                 onPacketBoundary(launch.grad_source) ? kPacketStores : 0};
    if (launch.report != nullptr) {
        reportBlockSums(launch, takeAlongAxisBackwardBlockSumsRowsKernel<GradT, IdxT>, blocks, sizeof(OutT));
        return;
    }
    preferSharedMemoryForBlockSums(takeAlongAxisBackwardBlockSumsRowsKernel<GradT, IdxT>,
                                   blockSumsAskedForSharedMemory<true, GradT, IdxT>());
    takeAlongAxisBackwardBlockSumsRowsKernel<GradT, IdxT>
        <<<dim3(blocks.grid_x, blocks.tiles), kBlockSumsThreads, blocks.sharedBytes(), launch.stream>>>(
        static_cast<const GradT*>(launch.grad),
        static_cast<const IdxT*>(launch.indices),
        launch.grad_source,
        geometry.source_length,
        geometry.index_count,
        geometry.inner,
        static_cast<uint32_t>(outer_blocks),
        blocks.block_fibers,
        blocks.block_rows,
        blockSumsResultKind<OutT>(),
        blocks.flags);
    CUDA_CHECK(cudaGetLastError());
}

// The BlockSums path's one launch. A last-axis gather: a block for every block_fibers fibers, with their sums' shared
// memory.
template <typename GradT, typename OutT, typename IdxT>
void launchTypedBlockSums(const TakeAlongAxisBackwardLaunch& launch) {
    const TakeAlongAxisBackwardGeometry& geometry = launch.geometry;
    if (geometry.inner != 1) {
        launchTypedBlockSumsRows<GradT, OutT, IdxT>(launch);
        return;
    }
    const uint32_t block_fibers = blockSumsFibers(geometry);  // not 0: resolvePath
    // Whole 16-byte stores where the result starts on a 16-byte boundary; four entries a load where the gradient and
    // the indices do. (Describing a launch, the null gradient and indices count as aligned.)
    uint32_t flags = 0;
    if (onPacketBoundary(launch.grad_source)) {
        flags |= kPacketStores;
    }
    if (onPacketBoundary(launch.grad) && onPacketBoundary(launch.indices)) {
        flags |= kPacketEntries;
    }
    const BlockSumsLaunch blocks{blocksFor(geometry.outer, block_fibers), 1, block_fibers,
                                 static_cast<uint32_t>(geometry.source_length), flags};
    if (launch.report != nullptr) {
        reportBlockSums(launch, takeAlongAxisBackwardBlockSumsKernel<GradT, IdxT>, blocks, sizeof(OutT));
        return;
    }
    preferSharedMemoryForBlockSums(takeAlongAxisBackwardBlockSumsKernel<GradT, IdxT>,
                                   blockSumsAskedForSharedMemory<false, GradT, IdxT>());
    takeAlongAxisBackwardBlockSumsKernel<GradT, IdxT><<<blocks.grid_x, kBlockSumsThreads, blocks.sharedBytes(), launch.stream>>>(
        static_cast<const GradT*>(launch.grad),
        static_cast<const IdxT*>(launch.indices),
        launch.grad_source,
        geometry.outer,
        geometry.source_length,
        geometry.index_count,
        block_fibers,
        blockSumsResultKind<OutT>(),
        flags);
    CUDA_CHECK(cudaGetLastError());
}

template <typename GradT, typename OutT, typename IdxT>
void launchTypedTakeAlongAxisBackward(const TakeAlongAxisBackwardLaunch& launch) {
    if (launch.path == TakeAlongAxisBackwardPath::BlockSums) {
        launchTypedBlockSums<GradT, OutT, IdxT>(launch);
        return;
    }
    const TakeAlongAxisBackwardGeometry& geometry = launch.geometry;
    const bool walk = launch.path == TakeAlongAxisBackwardPath::FiberWalk;
    // A walk into a result narrower than FP32 sums per entry in the caller's scratch, and a last launch stores the sums.
    constexpr bool narrow_result = !std::is_same_v<OutT, float>;
    const bool finish = walk && narrow_result;
    constexpr uint64_t elements_per_thread = 16 / sizeof(OutT);
    // The Compare kernel's grid: every thread stores 16 bytes of the result. The FiberWalk path zeroes with it.
    const uint32_t store_blocks = blocksFor((geometry.output_numel + elements_per_thread - 1) / elements_per_thread);
    // The walk's: one thread a fiber. fibers <= output_numel, so it cannot overflow.
    const uint64_t fibers = geometry.outer * geometry.inner;
    const uint32_t walk_block_threads = fiberWalkBlockThreads(fibers);
    const uint32_t walk_blocks = walk ? blocksFor(fibers, walk_block_threads) : 0;
    // The finish's: four entries a thread.
    const uint64_t entries = entryCount(geometry);
    const uint32_t finish_blocks = finish ? blocksFor((entries + 3) / 4) : 0;
    uint32_t flags = 0;
    if (!launch.wide_positions && geometry.output_numel <= std::numeric_limits<uint32_t>::max()) {
        flags |= kNarrowPositions;  // then the fibers, inner and source_length fit too
    }
    if (onPacketBoundary(launch.grad_source)) {
        flags |= kPacketStores;
    }
    // The walk's own flags: a last-axis gather reads its entries four at a time where every tensor it reads or writes
    // that way starts on a 16-byte boundary. (Describing a launch, the null gradient, indices and sums count as aligned.)
    uint32_t walk_flags = flags & kNarrowPositions;
    if (walk && geometry.inner == 1 && onPacketBoundary(launch.grad) && onPacketBoundary(launch.indices) &&
        (!finish || onPacketBoundary(launch.sums))) {
        walk_flags |= kPacketEntries;
    }
    if (launch.report != nullptr) {
        cudaFuncAttributes attributes{};
        if (walk) {
            CUDA_CHECK(cudaFuncGetAttributes(&attributes, takeAlongAxisBackwardFiberWalkKernel<GradT, OutT, IdxT>));
        } else {
            CUDA_CHECK(cudaFuncGetAttributes(&attributes, takeAlongAxisBackwardKernel<GradT, OutT, IdxT>));
        }
        TakeAlongAxisBackwardLaunchReport& report = *launch.report;
        report.path = launch.path;
        report.grid_x = walk ? walk_blocks : store_blocks;
        report.block_x = walk ? walk_block_threads : 256;
        report.zero_fill_grid_x = walk ? store_blocks : 0;
        report.finish_grid_x = finish_blocks;
        report.scratch_bytes = finish ? entries * sizeof(float) : 0;
        report.elements_per_thread = static_cast<uint32_t>(elements_per_thread);
        report.narrow_positions = (flags & kNarrowPositions) != 0;
        report.packet_stores = (flags & kPacketStores) != 0;
        report.packet_entries = (walk_flags & kPacketEntries) != 0;
        report.registers_per_thread = attributes.numRegs;
        report.local_bytes_per_thread = static_cast<int>(attributes.localSizeBytes);
        report.static_shared_bytes = static_cast<int>(attributes.sharedSizeBytes);
        return;
    }
    if (finish && (launch.sums == nullptr || reinterpret_cast<uintptr_t>(launch.sums) % alignof(float) != 0)) {
        throw std::runtime_error(
            "launchTakeAlongAxisBackward needs takeAlongAxisBackwardScratchBytes of 4-byte aligned scratch for this launch.");
    }
    // Compare: the whole gradient. FiberWalk: no indices, so +0 everywhere and nothing read.
    takeAlongAxisBackwardKernel<GradT, OutT, IdxT><<<store_blocks, 256, 0, launch.stream>>>(
        static_cast<const GradT*>(launch.grad),
        static_cast<const IdxT*>(launch.indices),
        static_cast<OutT*>(launch.grad_source),
        geometry.output_numel,
        geometry.source_length,
        walk ? 0 : geometry.index_count,
        geometry.inner,
        flags);
    CUDA_CHECK(cudaGetLastError());
    if (!walk) {
        return;
    }
    takeAlongAxisBackwardFiberWalkKernel<GradT, OutT, IdxT><<<walk_blocks, walk_block_threads, 0, launch.stream>>>(
        static_cast<const GradT*>(launch.grad),
        static_cast<const IdxT*>(launch.indices),
        static_cast<OutT*>(launch.grad_source),
        finish ? launch.sums : nullptr,
        fibers,
        geometry.source_length,
        geometry.index_count,
        geometry.inner,
        walk_flags);
    CUDA_CHECK(cudaGetLastError());
    if constexpr (narrow_result) {
        // The entries can outnumber the elements, so they have their own position width.
        const uint32_t finish_flags =
            !launch.wide_positions && entries <= std::numeric_limits<uint32_t>::max() ? kNarrowPositions : 0;
        takeAlongAxisBackwardFiberWalkFinishKernel<OutT, IdxT><<<finish_blocks, 256, 0, launch.stream>>>(
            launch.sums,
            static_cast<const IdxT*>(launch.indices),
            static_cast<OutT*>(launch.grad_source),
            entries,
            geometry.source_length,
            geometry.index_count,
            geometry.inner,
            finish_flags);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename GradT, typename OutT>
void dispatchTakeAlongAxisBackwardIndices(const TakeAlongAxisBackwardLaunch& launch, DataType index_dtype) {
    switch (index_dtype) {
        case DataType::UINT32:
            launchTypedTakeAlongAxisBackward<GradT, OutT, uint32_t>(launch);
            break;
        case DataType::UINT64:
            launchTypedTakeAlongAxisBackward<GradT, OutT, uint64_t>(launch);
            break;
        default:
            throw std::runtime_error("launchTakeAlongAxisBackward indices must be UINT32 or UINT64.");
    }
}

template <typename GradT>
void dispatchTakeAlongAxisBackwardOutput(const TakeAlongAxisBackwardLaunch& launch, DataType index_dtype, DataType grad_source_dtype) {
    switch (grad_source_dtype) {
        case DataType::FP32:
            dispatchTakeAlongAxisBackwardIndices<GradT, float>(launch, index_dtype);
            break;
        case DataType::FP16:
            dispatchTakeAlongAxisBackwardIndices<GradT, __half>(launch, index_dtype);
            break;
        case DataType::BF16:
            dispatchTakeAlongAxisBackwardIndices<GradT, __nv_bfloat16>(launch, index_dtype);
            break;
        case DataType::FP8_E4M3:
            dispatchTakeAlongAxisBackwardIndices<GradT, __nv_fp8_e4m3>(launch, index_dtype);
            break;
        case DataType::FP8_E5M2:
            dispatchTakeAlongAxisBackwardIndices<GradT, __nv_fp8_e5m2>(launch, index_dtype);
            break;
        default:
            throw std::runtime_error("launchTakeAlongAxisBackward received an unsupported result dtype.");
    }
}

// What a caller asks for; the path is decided here.
struct TakeAlongAxisBackwardRequest {
    const void* grad;
    DataType grad_dtype;
    const void* indices;
    DataType index_dtype;
    void* grad_source;
    DataType grad_source_dtype;
    void* scratch;
    bool wide_positions;
    cudaStream_t stream;
    TakeAlongAxisBackwardLaunchReport* report;
};

void launchTakeAlongAxisBackwardImpl(const TakeAlongAxisBackwardRequest& request, const TakeAlongAxisBackwardGeometry& geometry) {
    if (geometry.output_numel == 0 || geometry.index_count == 0 || geometry.inner == 0 ||
        geometry.output_numel != geometry.outer * geometry.source_length * geometry.inner) {
        throw std::runtime_error("launchTakeAlongAxisBackward needs a geometry from takeAlongAxisBackwardGeometry.");
    }
    const TakeAlongAxisBackwardLaunch launch{request.grad,
                                             request.indices,
                                             request.grad_source,
                                             static_cast<float*>(request.scratch),
                                             geometry,
                                             resolvePath(geometry, request.grad_source_dtype),
                                             request.wide_positions,
                                             request.stream,
                                             request.report};
    const DataType index_dtype = request.index_dtype;
    const DataType grad_source_dtype = request.grad_source_dtype;
    switch (request.grad_dtype) {
        case DataType::FP32:
            dispatchTakeAlongAxisBackwardOutput<float>(launch, index_dtype, grad_source_dtype);
            break;
        case DataType::FP16:
            dispatchTakeAlongAxisBackwardOutput<__half>(launch, index_dtype, grad_source_dtype);
            break;
        case DataType::BF16:
            dispatchTakeAlongAxisBackwardOutput<__nv_bfloat16>(launch, index_dtype, grad_source_dtype);
            break;
        case DataType::FP8_E4M3:
            dispatchTakeAlongAxisBackwardOutput<__nv_fp8_e4m3>(launch, index_dtype, grad_source_dtype);
            break;
        case DataType::FP8_E5M2:
            dispatchTakeAlongAxisBackwardOutput<__nv_fp8_e5m2>(launch, index_dtype, grad_source_dtype);
            break;
        default:
            throw std::runtime_error("launchTakeAlongAxisBackward received an unsupported gradient dtype.");
    }
}

}  // namespace

TakeAlongAxisBackwardGeometry takeAlongAxisBackwardGeometry(const std::vector<uint64_t>& indices_dims,
                                                            uint64_t axis,
                                                            uint64_t source_length) {
    if (axis >= indices_dims.size()) {
        throw std::runtime_error("take_along_axis backward axis is outside the indices' dimensions.");
    }
    if (source_length == 0) {
        throw std::runtime_error("take_along_axis backward needs the input's non-zero length on the gather axis.");
    }
    auto checkedProduct = [](uint64_t a, uint64_t b) {
        if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b) {
            throw std::runtime_error("take_along_axis backward dimensions overflow uint64_t.");
        }
        return a * b;
    };

    TakeAlongAxisBackwardGeometry geometry;
    geometry.outer = 1;
    geometry.inner = 1;
    for (uint64_t d = 0; d < indices_dims.size(); ++d) {
        if (indices_dims[d] == 0) {
            throw std::runtime_error("take_along_axis backward dimensions must be non-zero.");
        }
        if (d < axis) {
            geometry.outer = checkedProduct(geometry.outer, indices_dims[d]);
        } else if (d > axis) {
            geometry.inner = checkedProduct(geometry.inner, indices_dims[d]);
        }
    }
    geometry.index_count = indices_dims[axis];
    geometry.source_length = source_length;
    (void)checkedProduct(checkedProduct(geometry.outer, geometry.index_count), geometry.inner);
    geometry.output_numel = checkedProduct(checkedProduct(geometry.outer, source_length), geometry.inner);
    return geometry;
}

void launchTakeAlongAxisBackward(const void* grad,
                                 DataType grad_dtype,
                                 const void* indices,
                                 DataType index_dtype,
                                 void* grad_source,
                                 DataType grad_source_dtype,
                                 const TakeAlongAxisBackwardGeometry& geometry,
                                 void* scratch,
                                 cudaStream_t stream) {
    launchTakeAlongAxisBackwardImpl(
        {grad, grad_dtype, indices, index_dtype, grad_source, grad_source_dtype, scratch, false, stream, nullptr}, geometry);
}

// The bounds are the RTX 5090 censuses' of 2026-12-08 to 2026-12-10 (logs 93, 95, 100, 101 and 106 to 113): see the
// header.
TakeAlongAxisBackwardPath chooseTakeAlongAxisBackwardPath(const TakeAlongAxisBackwardGeometry& geometry,
                                                          DataType grad_source_dtype) {
    constexpr uint64_t kMinIndexCount = 4;
    constexpr uint64_t kMinSourceLength = 64;
    constexpr uint64_t kMinComparesPerFiber = 512;
    constexpr uint64_t kMinElements = uint64_t{1} << 20;
    // A smaller result walks when its fibers are long.
    constexpr uint64_t kLongFiberCompares = uint64_t{1} << 14;
    constexpr uint64_t kMinElementsOfLongFibers = uint64_t{1} << 16;
    // index_count * source_length >= bound, without a product that could overflow.
    const auto comparesPerFiberAtLeast = [&geometry](uint64_t bound) {
        return geometry.index_count >= bound || geometry.source_length >= bound ||
               geometry.index_count * geometry.source_length >= bound;
    };
    const bool long_enough = geometry.index_count >= kMinIndexCount && geometry.source_length >= kMinSourceLength &&
                             comparesPerFiberAtLeast(kMinComparesPerFiber);
    const bool large_enough = geometry.output_numel >= kMinElements ||
                              (geometry.output_numel >= kMinElementsOfLongFibers && comparesPerFiberAtLeast(kLongFiberCompares));
    if (!long_enough || !large_enough) {
        return TakeAlongAxisBackwardPath::Compare;
    }
    // A last-axis gather takes BlockSums wherever a block holds a fiber (source_length <= 12288). At 2 fibers a block
    // it is 1.2x ahead of the walk by 64 indices and 1.75x by 1024; at one, 1.3x to 1.4x by 64 and 1.8x to 2.3x by
    // 1024, on 1024 fibers and on 4096 whose result is past the device's cache (logs 112 and 113).
    // A gather along another axis whose blocks' rows are whole lines of the result, in at most this many tiles: the
    // most a BF16 result has, and as far as is measured (6, 11, 22 and 32 tiles, by 64 indices a fiber and by 1024).
    // A launch in tiles walks every entry once a tile, and with many indices that is its time; the walk's is
    // longer still on every shape measured, by 1.6x to 3.1x.
    constexpr uint32_t kMaxBlockSumsTiles = 32;
    // With an inner shorter than a line: blocks of at least this many fibers that sum at least this many elements,
    // and whose rows are whole 16-byte stores or the whole inner. The least measured: an inner of 2 by fibers of 256
    // (every inner position a block: 1.15x ahead of the walk, and of 4: 1.6x, a block being mostly idle threads),
    // and 8 fibers a block of an inner of 24 by fibers of 819, which the blocks split.
    constexpr uint32_t kMinShortInnerBlockFibers = 2;
    constexpr uint64_t kMinShortInnerBlockSums = 512;
    if (geometry.inner == 1) {
        if (blockSumsFibers(geometry) != 0) {
            return TakeAlongAxisBackwardPath::BlockSums;
        }
    } else if (geometry.source_length <= kBlockSumsFloats) {
        const uint32_t element_bytes = resultElementBytes(grad_source_dtype);
        const BlockSumsRows rows = blockSumsRows(geometry, element_bytes);
        const bool whole_lines = geometry.inner >= 64 / element_bytes;
        const bool whole_stores = rows.block_fibers == geometry.inner || rows.block_fibers % (16 / element_bytes) == 0;
        const bool short_inner_blocks = rows.block_fibers >= kMinShortInnerBlockFibers && whole_stores &&
                                        rows.block_fibers * geometry.source_length >= kMinShortInnerBlockSums;
        if (whole_lines ? rows.tiles <= kMaxBlockSumsTiles : short_inner_blocks) {
            return TakeAlongAxisBackwardPath::BlockSums;
        }
    }
    return geometry.index_count <= fiberWalkMaxIndexCount(grad_source_dtype) ? TakeAlongAxisBackwardPath::FiberWalk
                                                                             : TakeAlongAxisBackwardPath::Compare;
}

uint64_t takeAlongAxisBackwardScratchBytes(const TakeAlongAxisBackwardGeometry& geometry, DataType grad_source_dtype) {
    if (grad_source_dtype == DataType::FP32 || resolvePath(geometry, grad_source_dtype) != TakeAlongAxisBackwardPath::FiberWalk) {
        return 0;
    }
    const uint64_t entries = entryCount(geometry);
    if (entries > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
        throw std::runtime_error("take_along_axis backward scratch size overflows uint64_t.");
    }
    return entries * sizeof(float);
}

detail::ScopedTakeAlongAxisBackwardPath::ScopedTakeAlongAxisBackwardPath(TakeAlongAxisBackwardPath path) {
    if (forced_path.exchange(static_cast<int>(path)) != -1) {
        forced_path.store(-1);
        throw std::runtime_error("ScopedTakeAlongAxisBackwardPath does not nest.");
    }
}

detail::ScopedTakeAlongAxisBackwardPath::~ScopedTakeAlongAxisBackwardPath() { forced_path.store(-1); }

TakeAlongAxisBackwardLaunchReport describeTakeAlongAxisBackwardLaunch(DataType grad_dtype,
                                                                     DataType index_dtype,
                                                                     const void* grad_source,
                                                                     DataType grad_source_dtype,
                                                                     const TakeAlongAxisBackwardGeometry& geometry) {
    TakeAlongAxisBackwardLaunchReport report;
    launchTakeAlongAxisBackwardImpl(
        {nullptr, grad_dtype, nullptr, index_dtype, const_cast<void*>(grad_source), grad_source_dtype, nullptr, false, nullptr, &report},
        geometry);
    return report;
}

void detail::launchTakeAlongAxisBackwardWithWidePositionsForTests(const void* grad,
                                                                  DataType grad_dtype,
                                                                  const void* indices,
                                                                  DataType index_dtype,
                                                                  void* grad_source,
                                                                  DataType grad_source_dtype,
                                                                  const TakeAlongAxisBackwardGeometry& geometry,
                                                                  void* scratch,
                                                                  cudaStream_t stream) {
    launchTakeAlongAxisBackwardImpl(
        {grad, grad_dtype, indices, index_dtype, grad_source, grad_source_dtype, scratch, true, stream, nullptr}, geometry);
}

}  // namespace ThorImplementation

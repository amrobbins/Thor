#include "benchmarks/PrecompiledBatchNorm.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "Utilities/Common/LowPrecisionFloat.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>

// Utilities/TensorOperations/DeepLearning/BatchNormKernels.cu and BatchNormDevice.h as they were in 2457, less the plan.

namespace PrecompiledBatchNorm {

using namespace ThorImplementation;

namespace {

// How the passes over the rows divide [rows, packets] (a packet: VEC elements, 16 bytes or one element). The channels
// are cut into `slices` slices of `slicePackets` packets (the last may be narrower), the rows into `rowBlocks` blocks of
// `rowsPerBlock` contiguous rows (the last may be shorter, none is empty); a launch block takes one slice of one row
// block. In a block, thread t takes packet column t % slicePackets of its slice and the rows lane, lane + step, ...
// (lane = t / slicePackets, step = 256 / slicePackets; threads past step * slicePackets take none).
//
// Samples: a grid of gridDim.y rows normalizes gridDim.y tensors of [rows, packets] one after another in memory, each
// with statistics of its own (instance normalization: a sample's rows are its spatial positions). Grid row s takes
// sample s: its rows from s * rows, its statistics and coefficients from s times their per-sample sizes, its partials
// from s * channels * rowBlocks. Batch normalization is one sample.
// Plain data: the host fills it (BatchNormKernels.cu's partitionOf) and passes it to a kernel by value.
struct Partition {
    unsigned long long rows;
    unsigned long long rowsPerBlock;
    unsigned int packets;
    unsigned int slicePackets;
    unsigned int slices;
    unsigned int rowBlocks;
    unsigned int applyInOrder;  // the apply passes take a row block's rows first to last (0: last to first)
};

inline constexpr unsigned int kThreads = 256;
inline constexpr unsigned int kMaxPacketElements = 8;
// Rows a thread has in flight in the passes over the rows: a step's loads are issued before the first is used, and the
// rows are taken in order, so a sum is the one of one row a step.
inline constexpr int kRowsInFlight = 4;

struct ThreadRows {
    unsigned long long first;  // the row block's first row
    unsigned long long end;    // one past its last
    unsigned long long row;    // this thread's first row
    unsigned int step;
    unsigned int packet;  // this thread's packet column
    unsigned int column;  // the column in the slice
    unsigned int lane;
    unsigned int rowBlock;
    bool active;  // a column of the tensor and a lane of the step
};

__device__ __forceinline__ ThreadRows threadRows(const Partition& part) {
    ThreadRows t;
    t.rowBlock = blockIdx.x / part.slices;
    const unsigned int slice = blockIdx.x % part.slices;
    t.column = threadIdx.x % part.slicePackets;
    t.lane = threadIdx.x / part.slicePackets;
    t.step = kThreads / part.slicePackets;
    t.packet = slice * part.slicePackets + t.column;
    t.first = static_cast<unsigned long long>(t.rowBlock) * part.rowsPerBlock;
    t.end = t.first + part.rowsPerBlock < part.rows ? t.first + part.rowsPerBlock : part.rows;
    t.row = t.first + t.lane;
    t.active = t.lane < t.step && t.packet < part.packets;
    return t;
}

// The i-th of a thread's `count` rows an apply pass takes: last to first unless the partition asks for in order.
__device__ __forceinline__ unsigned long long applyRow(const Partition& part, unsigned long long count, unsigned long long i) {
    return part.applyInOrder != 0 ? i : count - 1 - i;
}

// An element type's conversions: toFloat, fromFloat (round to nearest even, Rounding.h's), and a 16-byte packet of the
// type from its values (Rounding.h's pairs for the 16-bit types).
template <typename T>
struct Format;

template <>
struct Format<float> {
    static constexpr int kPacketElements = 4;
    static __device__ __forceinline__ float toFloat(float value) { return value; }
    static __device__ __forceinline__ float fromFloat(float value) { return value; }
    static __device__ __forceinline__ uint4 toPacket(const float* values) {
        uint4 packet;
        float* out = reinterpret_cast<float*>(&packet);
#pragma unroll
        for (int e = 0; e < 4; ++e)
            out[e] = values[e];
        return packet;
    }
};

template <>
struct Format<__half> {
    static constexpr int kPacketElements = 8;
    static __device__ __forceinline__ float toFloat(__half value) { return __half2float(value); }
    static __device__ __forceinline__ __half fromFloat(float value) { return thor::rounding::toFp16(value); }
    static __device__ __forceinline__ uint4 toPacket(const float* values) {
        uint4 packet;
        __half2* out = reinterpret_cast<__half2*>(&packet);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            out[k] = thor::rounding::toFp16x2(values[2 * k], values[2 * k + 1]);
        return packet;
    }
};

template <>
struct Format<__nv_bfloat16> {
    static constexpr int kPacketElements = 8;
    static __device__ __forceinline__ float toFloat(__nv_bfloat16 value) { return __bfloat162float(value); }
    static __device__ __forceinline__ __nv_bfloat16 fromFloat(float value) { return thor::rounding::toBf16(value); }
    static __device__ __forceinline__ uint4 toPacket(const float* values) {
        uint4 packet;
        __nv_bfloat162* out = reinterpret_cast<__nv_bfloat162*>(&packet);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            out[k] = thor::rounding::toBf16x2(values[2 * k], values[2 * k + 1]);
        return packet;
    }
};

template <bool CONDITION, typename A, typename B>
struct Select {
    using type = A;
};
template <typename A, typename B>
struct Select<false, A, B> {
    using type = B;
};

// What a thread loads and stores at once: a 16-byte packet (VEC = the type's packet elements) or one element (VEC = 1).
template <typename T, int VEC>
using RawPacket = typename Select<(VEC > 1), uint4, T>::type;

template <typename T, int VEC>
__device__ __forceinline__ void unpack(const RawPacket<T, VEC>& raw, float* out) {
    static_assert(VEC == 1 || VEC == Format<T>::kPacketElements, "a packet is 16 bytes or one element");
    if constexpr (VEC == 1) {
        out[0] = Format<T>::toFloat(raw);
    } else {
        const T* values = reinterpret_cast<const T*>(&raw);
#pragma unroll
        for (int e = 0; e < VEC; ++e)
            out[e] = Format<T>::toFloat(values[e]);
    }
}

template <typename T, int VEC>
__device__ __forceinline__ RawPacket<T, VEC> pack(const float* values) {
    if constexpr (VEC > 1) {
        return Format<T>::toPacket(values);
    } else {
        return Format<T>::fromFloat(values[0]);
    }
}

// The VEC coefficients of a packet's channels from a [channels] FP32 array (16-byte loads when VEC is a multiple of 4:
// the array 16-byte aligned and channels a multiple of 4 then).
template <int VEC>
__device__ __forceinline__ void loadChannels(const float* __restrict__ values, unsigned int channel, float* out) {
    if constexpr (VEC % 4 == 0) {
#pragma unroll
        for (int e = 0; e < VEC; e += 4)
            *reinterpret_cast<float4*>(out + e) = *reinterpret_cast<const float4*>(values + channel + e);
    } else {
#pragma unroll
        for (int e = 0; e < VEC; ++e)
            out[e] = values[channel + e];
    }
}

// This grid row's sample (above) and the offset of its first row, in packets.
__device__ __forceinline__ unsigned long long sampleOf() { return blockIdx.y; }
__device__ __forceinline__ unsigned long long sampleRowsOffset(const Partition& part) {
    return sampleOf() * part.rows * part.packets;
}

// No activation: the forward stores the normalized value.
struct IdentityEpilogue {
    static __device__ __forceinline__ float result(float z) { return z; }
    static __device__ __forceinline__ float derivative(float) { return 1.0f; }
};

// y = epilogue(a * (x - mean) + beta) over the passes' partition, each row block's rows last to first: after the
// statistics pass (which reads every row block front to back at once) what L2 holds is the last rows of every block, so
// this pass starts there. A thread keeps its column's coefficients for all its rows. coef: a, mean, beta, each
// [channels] (a sample's: see Partition). The forward on the running statistics runs it too (after the coefficients
// kernel).
template <typename T, int VEC, typename EPILOGUE>
__device__ __forceinline__ void applyBody(const RawPacket<T, VEC>* __restrict__ x,
                                          RawPacket<T, VEC>* __restrict__ y,
                                          const float* __restrict__ coef,
                                          const Partition& part) {
    using Raw = RawPacket<T, VEC>;
    const ThreadRows t = threadRows(part);
    if (!t.active || t.row >= t.end)
        return;
    const unsigned int channels = part.packets * VEC;
    x += sampleRowsOffset(part);
    y += sampleRowsOffset(part);
    coef += sampleOf() * 3 * channels;
    alignas(16) float a[VEC], mean[VEC], beta[VEC];
    loadChannels<VEC>(coef, t.packet * VEC, a);
    loadChannels<VEC>(coef + channels, t.packet * VEC, mean);
    loadChannels<VEC>(coef + 2 * channels, t.packet * VEC, beta);
    // This thread's rows are row + k * step, k < count, taken from k = count - 1 down (or from 0 up, in order).
    const unsigned long long count = (t.end - t.row + t.step - 1) / t.step;
    for (unsigned long long i = 0; i < count; i += kRowsInFlight) {
        Raw v[kRowsInFlight];
#pragma unroll
        for (int u = 0; u < kRowsInFlight; ++u) {
            if (i + u < count)
                v[u] = x[(t.row + applyRow(part, count, i + u) * t.step) * part.packets + t.packet];
        }
#pragma unroll
        for (int u = 0; u < kRowsInFlight; ++u) {
            if (i + u >= count)
                break;
            float values[VEC];
            unpack<T, VEC>(v[u], values);
            alignas(16) float out[VEC];
#pragma unroll
            for (int e = 0; e < VEC; ++e)
                out[e] = EPILOGUE::result(__fmaf_rn(values[e] - mean[e], a[e], beta[e]));
            y[(t.row + applyRow(part, count, i + u) * t.step) * part.packets + t.packet] = pack<T, VEC>(out);
        }
    }
}

// Backward sums of a row block, per channel of the block's slice: g = dy * epilogue'(a * (x - mean) + beta) and
// g * xhat, xhat = (x - mean) * invStd. The partition, the rows in flight and the order of the sums are the statistics
// kernel's. partialG, partialGX: [channels, rowBlocks]. sharedG, sharedGX: the block's shared memory, each
// kThreads * kMaxPacketElements floats (the kernel declares them).
template <typename T, int VEC, typename EPILOGUE>
__device__ __forceinline__ void backwardSumsBody(const RawPacket<T, VEC>* __restrict__ x,
                                                 const RawPacket<T, VEC>* __restrict__ dy,
                                                 const float* __restrict__ gamma,
                                                 const float* __restrict__ beta,
                                                 const float* __restrict__ saveMean,
                                                 const float* __restrict__ saveInvStd,
                                                 float* __restrict__ partialG,
                                                 float* __restrict__ partialGX,
                                                 const Partition& part,
                                                 float* sharedG,
                                                 float* sharedGX) {
    using Raw = RawPacket<T, VEC>;
    const ThreadRows t = threadRows(part);
    {
        const unsigned long long channels = part.packets * VEC;
        x += sampleRowsOffset(part);
        dy += sampleRowsOffset(part);
        saveMean += sampleOf() * channels;
        saveInvStd += sampleOf() * channels;
        partialG += sampleOf() * channels * part.rowBlocks;
        partialGX += sampleOf() * channels * part.rowBlocks;
    }

    float mean[VEC], invStd[VEC], a[VEC], b[VEC], sg[VEC], sgx[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e) {
        sg[e] = 0.0f;
        sgx[e] = 0.0f;
    }
    if (t.active) {
        const unsigned int channel = t.packet * VEC;
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
            mean[e] = saveMean[channel + e];
            invStd[e] = saveInvStd[channel + e];
            a[e] = gamma[channel + e] * invStd[e];
            b[e] = beta[channel + e];
        }
        const unsigned long long stride = static_cast<unsigned long long>(kRowsInFlight) * t.step;
        for (unsigned long long row = t.row; row < t.end; row += stride) {
            Raw xv[kRowsInFlight], dv[kRowsInFlight];
#pragma unroll
            for (int u = 0; u < kRowsInFlight; ++u) {
                if (row + static_cast<unsigned long long>(u) * t.step < t.end) {
                    const unsigned long long q = (row + static_cast<unsigned long long>(u) * t.step) * part.packets + t.packet;
                    xv[u] = x[q];
                    dv[u] = dy[q];
                }
            }
#pragma unroll
            for (int u = 0; u < kRowsInFlight; ++u) {
                if (row + static_cast<unsigned long long>(u) * t.step >= t.end)
                    break;
                float xs[VEC], ds[VEC];
                unpack<T, VEC>(xv[u], xs);
                unpack<T, VEC>(dv[u], ds);
#pragma unroll
                for (int e = 0; e < VEC; ++e) {
                    const float g = ds[e] * EPILOGUE::derivative(__fmaf_rn(xs[e] - mean[e], a[e], b[e]));
                    sg[e] += g;
                    sgx[e] = __fmaf_rn(g, (xs[e] - mean[e]) * invStd[e], sgx[e]);
                }
            }
        }
        const unsigned int slot = t.lane * part.slicePackets + t.column;
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
            sharedG[slot * VEC + e] = sg[e];
            sharedGX[slot * VEC + e] = sgx[e];
        }
    }
    __syncthreads();
    if (t.lane == 0 && t.packet < part.packets) {
        for (unsigned int k = 1; k < t.step; ++k) {
            const unsigned int other = k * part.slicePackets + t.column;
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                sg[e] += sharedG[other * VEC + e];
                sgx[e] += sharedGX[other * VEC + e];
            }
        }
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
            const unsigned long long at = static_cast<unsigned long long>(t.packet * VEC + e) * part.rowBlocks + t.rowBlock;
            partialG[at] = sg[e];
            partialGX[at] = sgx[e];
        }
    }
}

// dx = a * g - k2 - xhat * k3 over the passes' partition, each row block's rows last to first (as the forward's apply,
// for x and dy), g at the forward's pre-activation computed as the forward computed it. k2 and k3 are the finish
// kernel's: a * dbias / rows and a * dscale / rows where a channel has statistics of its own (dx = a * (g - dbias / rows
// - xhat * dscale / rows)), and its group's sums where the statistics are a group's (group normalization: invStd *
// sum over the group's channels of gamma * dbias, over the group's elements, and the same of dscale). The products
// with a are the finish's, not this pass's, so a channel whose gamma is 0 still passes its group's terms.
// coef: a, beta, mean, invStd, k2, k3, each [channels] (a sample's).
template <typename T, int VEC, typename EPILOGUE>
__device__ __forceinline__ void backwardApplyBody(const RawPacket<T, VEC>* __restrict__ x,
                                                  const RawPacket<T, VEC>* __restrict__ dy,
                                                  RawPacket<T, VEC>* __restrict__ dx,
                                                  const float* __restrict__ coef,
                                                  const Partition& part) {
    using Raw = RawPacket<T, VEC>;
    const ThreadRows t = threadRows(part);
    if (!t.active || t.row >= t.end)
        return;
    const unsigned int channels = part.packets * VEC;
    x += sampleRowsOffset(part);
    dy += sampleRowsOffset(part);
    dx += sampleRowsOffset(part);
    coef += sampleOf() * 6 * channels;
    alignas(16) float a[VEC], b[VEC], mean[VEC], invStd[VEC], k2[VEC], k3[VEC];
    loadChannels<VEC>(coef, t.packet * VEC, a);
    loadChannels<VEC>(coef + channels, t.packet * VEC, b);
    loadChannels<VEC>(coef + 2 * channels, t.packet * VEC, mean);
    loadChannels<VEC>(coef + 3 * channels, t.packet * VEC, invStd);
    loadChannels<VEC>(coef + 4 * channels, t.packet * VEC, k2);
    loadChannels<VEC>(coef + 5 * channels, t.packet * VEC, k3);
    const unsigned long long count = (t.end - t.row + t.step - 1) / t.step;
    for (unsigned long long i = 0; i < count; i += kRowsInFlight) {
        Raw xv[kRowsInFlight], dv[kRowsInFlight];
#pragma unroll
        for (int u = 0; u < kRowsInFlight; ++u) {
            if (i + u < count) {
                const unsigned long long q = (t.row + applyRow(part, count, i + u) * t.step) * part.packets + t.packet;
                xv[u] = x[q];
                dv[u] = dy[q];
            }
        }
#pragma unroll
        for (int u = 0; u < kRowsInFlight; ++u) {
            if (i + u >= count)
                break;
            float xs[VEC], ds[VEC];
            unpack<T, VEC>(xv[u], xs);
            unpack<T, VEC>(dv[u], ds);
            alignas(16) float out[VEC];
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const float g = ds[e] * EPILOGUE::derivative(__fmaf_rn(xs[e] - mean[e], a[e], b[e]));
                const float xhat = (xs[e] - mean[e]) * invStd[e];
                out[e] = __fmaf_rn(-xhat, k3[e], __fmaf_rn(a[e], g, -k2[e]));
            }
            dx[(t.row + applyRow(part, count, i + u) * t.step) * part.packets + t.packet] = pack<T, VEC>(out);
        }
    }
}

// Blocks' partials a lane of a finish kernel has in flight.
constexpr int kFinishBlocksInFlight = 4;

// The finish kernels' two forms, by LANES. 32: a warp a channel of a sample, lane l taking row blocks l, l + 32, ... --
// for many row blocks (batch normalization: the wave's blocks). 1: a thread a channel of a sample, taking every row
// block -- for at most kFinishBlocksInFlight of them (one round of loads), which is what many samples leave each
// sample (instance normalization: the samples share the wave). There a warp a channel was samples * channels warps
// with one to four lanes at work: 512 samples of 1024 channels were 65536 blocks, and the forward took 124 us against
// the 23 of the same bytes at 8 samples; the time followed samples * channels at 0.19 us a thousand (the 2413 sweep,
// Log 205).
template <int LANES>
__device__ __forceinline__ uint64_t finishIndex() {
    return LANES == 32 ? static_cast<uint64_t>(blockIdx.x) * (kThreads / 32) + threadIdx.x / 32
                       : static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x;
}

// The rows of row block b (none is empty).
__device__ __forceinline__ float rowBlockCount(uint64_t rows, uint64_t rowsPerBlock, uint32_t b) {
    const uint64_t first = static_cast<uint64_t>(b) * rowsPerBlock;
    return static_cast<float>(rows - first < rowsPerBlock ? rows - first : rowsPerBlock);
}

// A finish lane's part of one channel's join over its row blocks: the lane takes row blocks lane, lane + lanes, ... in
// order, kFinishBlocksInFlight in flight. laneMoments: the sums of (x - shift) and of (x - shift)^2 from the blocks'
// means and M2s, every block's mean shifted by one value (the channel's mean in row block 0), so the blocks' moments
// about it simply add (no division a block). laneSums: the backward's sums of g and of g * xhat.
__device__ __forceinline__ void laneMoments(const float* __restrict__ meanOf,
                                            const float* __restrict__ m2Of,
                                            uint64_t rows,
                                            uint64_t rowsPerBlock,
                                            uint32_t rowBlocks,
                                            uint32_t lane,
                                            uint32_t lanes,
                                            float shift,
                                            float& s1,
                                            float& s2) {
    for (uint32_t b = lane; b < rowBlocks; b += kFinishBlocksInFlight * lanes) {
        float meanB[kFinishBlocksInFlight], m2B[kFinishBlocksInFlight];
#pragma unroll
        for (int u = 0; u < kFinishBlocksInFlight; ++u) {
            const uint32_t block = b + static_cast<uint32_t>(u) * lanes;
            if (block < rowBlocks) {
                meanB[u] = meanOf[block];
                m2B[u] = m2Of[block];
            }
        }
#pragma unroll
        for (int u = 0; u < kFinishBlocksInFlight; ++u) {
            const uint32_t block = b + static_cast<uint32_t>(u) * lanes;
            if (block >= rowBlocks)
                break;
            const float nB = rowBlockCount(rows, rowsPerBlock, block);
            const float d = meanB[u] - shift;
            s1 = __fmaf_rn(nB, d, s1);
            s2 += __fmaf_rn(nB * d, d, m2B[u]);
        }
    }
}

__device__ __forceinline__ void laneSums(const float* __restrict__ gOf,
                                         const float* __restrict__ gxOf,
                                         uint32_t rowBlocks,
                                         uint32_t lane,
                                         uint32_t lanes,
                                         float& sg,
                                         float& sgx) {
    for (uint32_t b = lane; b < rowBlocks; b += kFinishBlocksInFlight * lanes) {
        float gB[kFinishBlocksInFlight], gxB[kFinishBlocksInFlight];
#pragma unroll
        for (int u = 0; u < kFinishBlocksInFlight; ++u) {
            const uint32_t block = b + static_cast<uint32_t>(u) * lanes;
            if (block < rowBlocks) {
                gB[u] = gOf[block];
                gxB[u] = gxOf[block];
            }
        }
#pragma unroll
        for (int u = 0; u < kFinishBlocksInFlight; ++u) {
            if (b + static_cast<uint32_t>(u) * lanes >= rowBlocks)
                break;
            sg += gB[u];
            sgx += gxB[u];
        }
    }
}

// The per-channel mean and M2 of a row block, for the block's slice of the channels. Every thread of a column shifts by
// the same value, the channel's in the row block's first row, so the threads' shifted sums add (in lane order, by the
// threads of the first lane): one mean and one M2 a row block and channel, from the block's sums. partialMean,
// partialM2: [channels, rowBlocks] (channel-major, so a finish lane's loads of one channel are contiguous).
template <typename T, int VEC>
__global__ void __launch_bounds__(256) batchNormStatsKernel(const RawPacket<T, VEC>* __restrict__ x,
                                                            float* __restrict__ partialMean,
                                                            float* __restrict__ partialM2,
                                                            Partition part) {
    using Raw = RawPacket<T, VEC>;
    __shared__ float sharedS1[kThreads * kMaxPacketElements];
    __shared__ float sharedS2[kThreads * kMaxPacketElements];
    const ThreadRows t = threadRows(part);
    x += sampleRowsOffset(part);  // this grid row's sample (Partition)
    partialMean += sampleOf() * part.packets * VEC * part.rowBlocks;
    partialM2 += sampleOf() * part.packets * VEC * part.rowBlocks;

    float shift[VEC], s1[VEC], s2[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e) {
        shift[e] = 0.0f;
        s1[e] = 0.0f;
        s2[e] = 0.0f;
    }
    if (t.active) {
        unpack<T, VEC>(x[t.first * part.packets + t.packet], shift);
        const uint64_t stride = static_cast<uint64_t>(kRowsInFlight) * t.step;
        for (uint64_t row = t.row; row < t.end; row += stride) {
            Raw v[kRowsInFlight];
#pragma unroll
            for (int u = 0; u < kRowsInFlight; ++u) {
                if (row + static_cast<uint64_t>(u) * t.step < t.end)
                    v[u] = x[(row + static_cast<uint64_t>(u) * t.step) * part.packets + t.packet];
            }
#pragma unroll
            for (int u = 0; u < kRowsInFlight; ++u) {
                if (row + static_cast<uint64_t>(u) * t.step >= t.end)
                    break;
                float values[VEC];
                unpack<T, VEC>(v[u], values);
#pragma unroll
                for (int e = 0; e < VEC; ++e) {
                    const float d = values[e] - shift[e];
                    s1[e] += d;
                    s2[e] = __fmaf_rn(d, d, s2[e]);
                }
            }
        }
        const uint32_t slot = t.lane * part.slicePackets + t.column;
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
            sharedS1[slot * VEC + e] = s1[e];
            sharedS2[slot * VEC + e] = s2[e];
        }
    }
    __syncthreads();
    if (t.lane == 0 && t.packet < part.packets) {
        for (uint32_t k = 1; k < t.step; ++k) {
            const uint32_t other = k * part.slicePackets + t.column;
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                s1[e] += sharedS1[other * VEC + e];
                s2[e] += sharedS2[other * VEC + e];
            }
        }
        const float n = static_cast<float>(t.end - t.first);
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
            const uint64_t at = static_cast<uint64_t>(t.packet * VEC + e) * part.rowBlocks + t.rowBlock;
            const float offset = s1[e] / n;  // the row block's mean, from the shift
            const float m2 = __fmaf_rn(-s1[e], offset, s2[e]);
            partialMean[at] = shift[e] + offset;
            partialM2[at] = m2 > 0.0f ? m2 : 0.0f;
        }
    }
}

// A warp or a thread (LANES, above) a channel of a sample: joins the row blocks' partials and writes the saved
// statistics ([samples, channels]), the running statistics (batch normalization: one sample; none when runningMean is
// null) and the coefficients: a = gamma * invStd, the mean and beta (coef: three [channels] arrays a sample). Each
// lane takes its part of the row blocks (laneMoments), then the lanes' sums add toward lane 0. The pre-activation is
// a * (x - mean) + beta: x - mean first, so a channel whose mean is large against its spread keeps its precision.
template <int LANES>
__global__ void __launch_bounds__(256) batchNormForwardFinishKernel(const float* __restrict__ partialMean,
                                                                    const float* __restrict__ partialM2,
                                                                    const float* __restrict__ gamma,
                                                                    const float* __restrict__ beta,
                                                                    float* __restrict__ runningMean,
                                                                    float* __restrict__ runningVariance,
                                                                    float* __restrict__ saveMean,
                                                                    float* __restrict__ saveInvStd,
                                                                    float* __restrict__ coef,
                                                                    uint64_t rows,
                                                                    uint64_t rowsPerBlock,
                                                                    uint32_t rowBlocks,
                                                                    uint32_t channels,
                                                                    uint32_t samples,
                                                                    float factor,
                                                                    float epsilon) {
    const uint64_t index = finishIndex<LANES>();  // sample * channels + channel
    const uint32_t lane = threadIdx.x % LANES;
    if (index >= static_cast<uint64_t>(samples) * channels)
        return;  // a warp leaves together
    const uint64_t sample = index / channels;
    const uint32_t channel = static_cast<uint32_t>(index % channels);
    const float* meanOf = partialMean + index * rowBlocks;
    const float* m2Of = partialM2 + index * rowBlocks;
    const float shift = meanOf[0];
    float s1 = 0.0f, s2 = 0.0f;  // the sums of (x - shift) and of (x - shift)^2 over this lane's row blocks
    laneMoments(meanOf, m2Of, rows, rowsPerBlock, rowBlocks, lane, LANES, shift, s1, s2);
    if constexpr (LANES == 32) {
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            s1 += __shfl_down_sync(0xffffffffu, s1, offset);
            s2 += __shfl_down_sync(0xffffffffu, s2, offset);
        }
    }
    if (lane != 0)
        return;
    const float n = static_cast<float>(rows);
    const float fromShift = s1 / n;  // the mean, from the shift
    const float mean = shift + fromShift;
    const float aboutMean = __fmaf_rn(-s1, fromShift, s2);
    const float m2 = aboutMean > 0.0f ? aboutMean : 0.0f;
    const float variance = m2 / n;
    const float invStd = rsqrtf(variance + epsilon);
    saveMean[index] = mean;
    saveInvStd[index] = invStd;
    if (runningMean != nullptr) {
        const float unbiased = n > 1.0f ? m2 / (n - 1.0f) : variance;
        runningMean[channel] = __fmaf_rn(factor, mean - runningMean[channel], runningMean[channel]);
        runningVariance[channel] = __fmaf_rn(factor, unbiased - runningVariance[channel], runningVariance[channel]);
    }
    float* sampleCoef = coef + sample * 3 * channels;
    sampleCoef[channel] = gamma[channel] * invStd;
    sampleCoef[channels + channel] = mean;
    sampleCoef[2 * channels + channel] = beta[channel];
}

// The forward on the running statistics: the coefficients, a channel a thread.
__global__ void __launch_bounds__(256) batchNormInferenceCoefficientsKernel(const float* __restrict__ gamma,
                                                                            const float* __restrict__ beta,
                                                                            const float* __restrict__ runningMean,
                                                                            const float* __restrict__ runningVariance,
                                                                            float* __restrict__ coef,
                                                                            uint32_t channels,
                                                                            float epsilon) {
    const uint32_t channel = blockIdx.x * kThreads + threadIdx.x;
    if (channel >= channels)
        return;
    coef[channel] = gamma[channel] * rsqrtf(runningVariance[channel] + epsilon);
    coef[channels + channel] = runningMean[channel];
    coef[2 * channels + channel] = beta[channel];
}

// A warp or a thread (LANES, above) a channel of a sample: joins the sample's row blocks' partials (sums of g and of
// g * xhat, row blocks in a fixed order, four in flight) and writes its backward-apply coefficients (a, beta, mean,
// invStd, a * sum g / rows, a * sum g * xhat / rows: six [channels] arrays a sample; the apply is dx = a * g - k2 -
// xhat * k3). One sample (batch normalization): the sums are dbias and dscale. Several: they go to sampleSums ([2,
// samples, channels]) and batchNormSampleGradientSumsKernel adds them over the samples.
template <int LANES>
__global__ void __launch_bounds__(256) batchNormBackwardFinishKernel(const float* __restrict__ partialG,
                                                                     const float* __restrict__ partialGX,
                                                                     const float* __restrict__ gamma,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ saveMean,
                                                                     const float* __restrict__ saveInvStd,
                                                                     float* __restrict__ dGamma,
                                                                     float* __restrict__ dBeta,
                                                                     float* __restrict__ sampleSums,
                                                                     float* __restrict__ coef,
                                                                     uint32_t rowBlocks,
                                                                     uint32_t channels,
                                                                     uint32_t samples,
                                                                     float invRows) {
    const uint64_t index = finishIndex<LANES>();  // sample * channels + channel
    const uint32_t lane = threadIdx.x % LANES;
    if (index >= static_cast<uint64_t>(samples) * channels)
        return;
    const uint64_t sample = index / channels;
    const uint32_t channel = static_cast<uint32_t>(index % channels);
    const float* gOf = partialG + index * rowBlocks;
    const float* gxOf = partialGX + index * rowBlocks;
    float sg = 0.0f, sgx = 0.0f;
    laneSums(gOf, gxOf, rowBlocks, lane, LANES, sg, sgx);
    if constexpr (LANES == 32) {
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            sg += __shfl_down_sync(0xffffffffu, sg, offset);
            sgx += __shfl_down_sync(0xffffffffu, sgx, offset);
        }
    }
    if (lane != 0)
        return;
    if (samples == 1) {
        dBeta[channel] = sg;
        dGamma[channel] = sgx;
    } else {
        sampleSums[index] = sg;
        sampleSums[static_cast<uint64_t>(samples) * channels + index] = sgx;
    }
    const float mean = saveMean[index];
    const float invStd = saveInvStd[index];
    float* sampleCoef = coef + sample * 6 * channels;
    const float a = gamma[channel] * invStd;
    sampleCoef[channel] = a;
    sampleCoef[channels + channel] = beta[channel];
    sampleCoef[2 * channels + channel] = mean;
    sampleCoef[3 * channels + channel] = invStd;
    sampleCoef[4 * channels + channel] = a * (sg * invRows);
    sampleCoef[5 * channels + channel] = a * (sgx * invRows);
}

// Several samples: dbias and dscale a channel are the sums of the samples' sums, in a fixed order (the same bits run to
// run). A block takes 32 neighbouring channels, a lane each (a sample's sums of neighbouring channels are neighbours, so
// a warp's load of one sample is one line); its warp w adds samples w, w + 32, ... in that order,
// kSampleSumsInFlight of them in flight, and the first warp adds the warps' sums in warp order. Until 2416 a thread
// took a channel and every sample in turn: one chain of loads samples long, about 12 us at 512 samples whatever the
// channels (the backward's time over the forward's in the 2413 sweep, against about 9 at 8 samples). From 2416 to
// 2419 the block was 8 warps: 512 samples were eight rounds of loads a warp; with 32 warps they are two.
constexpr int kSampleSumsInFlight = 8;
constexpr uint32_t kSampleSumsChannels = 32;  // a block's
constexpr uint32_t kSampleSumsThreads = 1024;

__global__ void __launch_bounds__(kSampleSumsThreads) batchNormSampleGradientSumsKernel(const float* __restrict__ sampleSums,
                                                                         float* __restrict__ dGamma,
                                                                         float* __restrict__ dBeta,
                                                                         uint32_t channels,
                                                                         uint32_t samples) {
    constexpr uint32_t kWarps = kSampleSumsThreads / 32;
    __shared__ float sharedG[kSampleSumsThreads];
    __shared__ float sharedGX[kSampleSumsThreads];
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t channel = blockIdx.x * kSampleSumsChannels + lane;
    float sg = 0.0f, sgx = 0.0f;
    if (channel < channels) {
        const float* gOf = sampleSums + channel;
        const float* gxOf = sampleSums + static_cast<uint64_t>(samples) * channels + channel;
        for (uint32_t first = warp; first < samples; first += kSampleSumsInFlight * kWarps) {
            float g[kSampleSumsInFlight], gx[kSampleSumsInFlight];
#pragma unroll
            for (int u = 0; u < kSampleSumsInFlight; ++u) {
                const uint32_t sample = first + static_cast<uint32_t>(u) * kWarps;
                if (sample < samples) {
                    g[u] = gOf[static_cast<uint64_t>(sample) * channels];
                    gx[u] = gxOf[static_cast<uint64_t>(sample) * channels];
                }
            }
#pragma unroll
            for (int u = 0; u < kSampleSumsInFlight; ++u) {
                if (first + static_cast<uint32_t>(u) * kWarps >= samples)
                    break;
                sg += g[u];
                sgx += gx[u];
            }
        }
    }
    sharedG[threadIdx.x] = sg;
    sharedGX[threadIdx.x] = sgx;
    __syncthreads();
    if (warp == 0 && channel < channels) {
#pragma unroll
        for (uint32_t w = 1; w < kWarps; ++w) {
            sg += sharedG[w * 32 + lane];
            sgx += sharedGX[w * 32 + lane];
        }
        dBeta[channel] = sg;
        dGamma[channel] = sgx;
    }
}

// ---- Group normalization's finishes ----
// A group is `groupChannels` neighbouring channels of a sample (channels-last: its channels at every row), normalized by
// one mean and variance over all of them. The passes over the rows are the ones above, unchanged: the statistics pass
// leaves a partial mean and M2 a row block and channel, and those join into a group's statistics exactly; the apply and
// the backward passes take a coefficient a channel of a sample, which here carries the channel's group's statistics
// (saveMean and saveInvStd are [samples, channels] too, a group's value at each of its channels). So what a group needs
// is these kernels in the finishes' place.
//
// Their layout (the host's groupFinishOf): a block takes `groupsPerBlock` whole groups of one sample (grid row: the
// sample). Its threads are 2^laneShift lanes (at most 32: the lanes of a slot are neighbours in a warp) for each of 256
// / lanes slots; a slot takes the block's channels slot, slot + slots, ... one a round, its lanes that channel's row
// blocks (laneMoments, laneSums), joined toward the slot's lane 0 as the finishes above join a warp's. The host cuts the
// groups so that either every slot has one channel (the block's groups are at most `slots` channels: one round) or the
// block is one group (wider than `slots`: several rounds), so a slot's channels are all one group's. Every thread runs
// every round (a slot past the channels with nothing to add): the lanes of a warp shuffle together.
//
// A group's slots then add in two levels of at most kGroupFan terms each, in shared memory: every kGroupFan-th slot of
// the group adds the slots up to the next such one, then the group's first slot adds those. Every sum is in a fixed
// order.
//
// All of it is FP32. 2429 took the group's sums in FP64 and added a group's slots one after another: on the RTX 5090
// an FP64 add in a chain was 14 ns, so one group of 256 channels took 11 us to add, the FP64 division and square root
// of a group's statistics about 1.5 us a block, and the FP64 work of a thread a channel at many samples the rest:
// GroupNorm ran 1.4 to 37 us behind InstanceNorm on the same tensors (16 MB: 32 groups 2.2 us behind in the median
// forward, one group 14.5; the 2429 variants run, Log 214).
//
// A round of a block is a round of the channel's loads and the lanes' shuffles, 0.7 to 1.3 us with 16 or 32 lanes (the
// same run: one group of 64 to 1280 channels, 1 to 8 samples), while a launch more cost 0.7. So a wide group of many
// row blocks takes two launches (the host's groupFinishInStages): a warp a channel joins the channel's row blocks into
// its first partials, in place (groupNormChannelMomentsKernel, groupNormChannelSumsKernel: the wave's blocks), then
// these kernels join the channels (`joined`).
constexpr unsigned int kGroupFan = 16;

struct GroupFinish {
    unsigned int groupChannels;
    unsigned int groups;
    unsigned int groupsPerBlock;
    unsigned int laneShift;      // 2^laneShift lanes a slot
    unsigned int rowBlocks;      // partials of a channel these kernels join (not read when joined)
    unsigned int partialStride;  // the partial arrays' row blocks a channel
    unsigned int joined;         // 1: the channels' own launch has joined each channel's row blocks
};

// a + b exactly, as the rounded sum and its error (Knuth's two-sum). __fadd_rn: never contracted into an FMA, whose
// unrounded product would make the error term count part of the sum twice.
__device__ __forceinline__ float twoSum(float a, float b, float& error) {
    const float sum = __fadd_rn(a, b);
    const float bPart = __fadd_rn(sum, -a);
    error = __fadd_rn(__fadd_rn(a, -__fadd_rn(sum, -bPart)), __fadd_rn(b, -bPart));
    return sum;
}

// A sum kept as two floats, hi + lo: about 46 bits, for the sums whose difference is a group's variance between its
// channels (the forward finish).
struct WideSum {
    float hi;
    float lo;
};
__device__ __forceinline__ void wideAdd(WideSum& sum, float hi, float lo) {
    float error;
    sum.hi = twoSum(sum.hi, hi, error);
    sum.lo += error + lo;
}

// The first of two launches: a warp a channel of a sample joins the channel's row blocks' means and M2s. The channel's
// mean stays in two parts, as the one-launch form has it: its shift (its mean in row block 0, where it is) and the
// mean's offset from it, written over its second partial mean; its M2 over its first partial M2. At least two row
// blocks.
__global__ void __launch_bounds__(256) groupNormChannelMomentsKernel(float* __restrict__ partialMean,
                                                                     float* __restrict__ partialM2,
                                                                     uint64_t rows,
                                                                     uint64_t rowsPerBlock,
                                                                     uint32_t rowBlocks,
                                                                     uint32_t channels,
                                                                     uint32_t samples) {
    const uint64_t index = finishIndex<32>();  // sample * channels + channel
    const uint32_t lane = threadIdx.x % 32;
    if (index >= static_cast<uint64_t>(samples) * channels)
        return;  // a warp leaves together
    float* meanOf = partialMean + index * rowBlocks;
    float* m2Of = partialM2 + index * rowBlocks;
    const float shift = meanOf[0];
    float s1 = 0.0f, s2 = 0.0f;
    laneMoments(meanOf, m2Of, rows, rowsPerBlock, rowBlocks, lane, 32, shift, s1, s2);
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        s1 += __shfl_down_sync(0xffffffffu, s1, offset);
        s2 += __shfl_down_sync(0xffffffffu, s2, offset);
    }
    if (lane != 0)
        return;
    const float fromShift = s1 / static_cast<float>(rows);
    const float aboutMean = __fmaf_rn(-s1, fromShift, s2);
    meanOf[1] = fromShift;
    m2Of[0] = aboutMean > 0.0f ? aboutMean : 0.0f;
}

// The backward's: the channel's sums of g and of g * xhat, written over its first partials.
__global__ void __launch_bounds__(256) groupNormChannelSumsKernel(float* __restrict__ partialG,
                                                                  float* __restrict__ partialGX,
                                                                  uint32_t rowBlocks,
                                                                  uint32_t channels,
                                                                  uint32_t samples) {
    const uint64_t index = finishIndex<32>();
    const uint32_t lane = threadIdx.x % 32;
    if (index >= static_cast<uint64_t>(samples) * channels)
        return;
    float* gOf = partialG + index * rowBlocks;
    float* gxOf = partialGX + index * rowBlocks;
    float sg = 0.0f, sgx = 0.0f;
    laneSums(gOf, gxOf, rowBlocks, lane, 32, sg, sgx);
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sg += __shfl_down_sync(0xffffffffu, sg, offset);
        sgx += __shfl_down_sync(0xffffffffu, sgx, offset);
    }
    if (lane != 0)
        return;
    gOf[0] = sg;
    gxOf[0] = sgx;
}

// What a thread of a group finish block is, from the layout.
struct GroupThread {
    uint32_t firstChannel;  // the block's first channel
    uint32_t span;          // the block's channels (whole groups)
    uint32_t slots;
    uint32_t slot;
    uint32_t lane;
    uint32_t rounds;
    uint32_t groupSlots;  // slots whose sums are one group's: its channels (one round) or every slot (the block's one group)
    uint32_t group;       // this slot's group in the block
    uint32_t member;      // and the slot's place in it
    bool live;            // a slot's lane 0 with channels
};

__device__ __forceinline__ GroupThread groupThread(const GroupFinish& layout) {
    GroupThread t;
    const uint32_t firstGroup = blockIdx.x * layout.groupsPerBlock;
    const uint32_t blockGroups = layout.groups - firstGroup < layout.groupsPerBlock ? layout.groups - firstGroup : layout.groupsPerBlock;
    t.firstChannel = firstGroup * layout.groupChannels;
    t.span = blockGroups * layout.groupChannels;
    t.slots = kThreads >> layout.laneShift;
    t.slot = threadIdx.x >> layout.laneShift;
    t.lane = threadIdx.x & ((1u << layout.laneShift) - 1u);
    t.rounds = (t.span + t.slots - 1) / t.slots;
    t.groupSlots = t.rounds == 1 ? layout.groupChannels : t.slots;
    t.group = t.slot / t.groupSlots;
    t.member = t.slot - t.group * t.groupSlots;
    t.live = t.lane == 0 && t.slot < t.span;
    return t;
}

// The forward's. A channel's mean and M2 from its partials as batchNormForwardFinishKernel takes them, about the
// channel's own shift; then the group's. The channels of a group have means of their own (that spread is part of what
// the group's variance measures): with d a channel's mean less one value for the group (its first channel's mean in row
// block 0, which every thread can load), the group's mean is that value + sum d / channels and the spread of the means
// sum d^2 - (sum d)^2 / channels, a difference that cancels when the group's shift is far from its mean (as far as its
// first channel is from the others). So those two sums are kept as two floats each (WideSum; d^2 with its rounding
// error, by an FMA) and the difference taken with its low parts: the spread of the means to FP32's precision wherever
// the shift is. Writes the group's mean and 1 / sqrt(variance + epsilon) at each of its channels (saveMean,
// saveInvStd) and the apply's coefficients: a = gamma * invStd, the mean, beta.
__global__ void __launch_bounds__(256) groupNormForwardFinishKernel(const float* __restrict__ partialMean,
                                                                    const float* __restrict__ partialM2,
                                                                    const float* __restrict__ gamma,
                                                                    const float* __restrict__ beta,
                                                                    float* __restrict__ saveMean,
                                                                    float* __restrict__ saveInvStd,
                                                                    float* __restrict__ coef,
                                                                    uint64_t rows,
                                                                    uint64_t rowsPerBlock,
                                                                    uint32_t channels,
                                                                    GroupFinish layout,
                                                                    float epsilon) {
    __shared__ float sharedSumHi[kThreads];      // a slot's channels' d, summed: hi
    __shared__ float sharedSumLo[kThreads];      // and lo
    __shared__ float sharedSquaresHi[kThreads];  // their d^2
    __shared__ float sharedSquaresLo[kThreads];
    __shared__ float sharedM2[kThreads];         // their M2s
    __shared__ float sharedMean[kThreads];       // a group's mean
    __shared__ float sharedInvStd[kThreads];     // and inverse standard deviation
    const GroupThread t = groupThread(layout);
    const uint64_t sample = blockIdx.y;
    const uint64_t sampleChannel = sample * channels + t.firstChannel;  // the block's first channel of this sample
    const float n = static_cast<float>(rows);
    // The group's shift: its first channel's mean in row block 0.
    const float groupShift =
        t.slot < t.span ? partialMean[(sampleChannel + t.group * layout.groupChannels) * layout.partialStride] : 0.0f;
    WideSum sum{0.0f, 0.0f}, squares{0.0f, 0.0f};
    float m2s = 0.0f;
    for (uint32_t round = 0; round < t.rounds; ++round) {
        const uint32_t c = round * t.slots + t.slot;
        float shift = 0.0f, fromShift = 0.0f, aboutMean = 0.0f;
        if (layout.joined != 0) {
            // A thread a channel: the channel's shift, its mean's offset from it and its M2, as their launch left them.
            if (c < t.span) {
                const float* meanOf = partialMean + (sampleChannel + c) * layout.partialStride;
                shift = meanOf[0];
                fromShift = meanOf[1];
                aboutMean = partialM2[(sampleChannel + c) * layout.partialStride];
            }
        } else {
            float s1 = 0.0f, s2 = 0.0f;  // the sums of (x - shift) and of (x - shift)^2 over this lane's row blocks
            if (c < t.span) {
                const float* meanOf = partialMean + (sampleChannel + c) * layout.partialStride;
                shift = meanOf[0];
                laneMoments(meanOf, partialM2 + (sampleChannel + c) * layout.partialStride, rows, rowsPerBlock, layout.rowBlocks, t.lane,
                            1u << layout.laneShift, shift, s1, s2);
            }
            for (uint32_t offset = (1u << layout.laneShift) / 2; offset > 0; offset /= 2) {
                s1 += __shfl_down_sync(0xffffffffu, s1, offset);
                s2 += __shfl_down_sync(0xffffffffu, s2, offset);
            }
            fromShift = s1 / n;  // the channel's mean, from its shift
            aboutMean = __fmaf_rn(-s1, fromShift, s2);
        }
        if (t.lane == 0 && c < t.span) {
            // The channel's mean less the group's shift: the shifts' difference first (close values), then the offset.
            const float d = __fadd_rn(__fadd_rn(shift, -groupShift), fromShift);
            const float square = __fmul_rn(d, d);
            wideAdd(sum, d, 0.0f);
            wideAdd(squares, square, __fmaf_rn(d, d, -square));
            m2s += aboutMean > 0.0f ? aboutMean : 0.0f;
        }
    }
    if (t.lane == 0) {
        sharedSumHi[t.slot] = sum.hi;
        sharedSumLo[t.slot] = sum.lo;
        sharedSquaresHi[t.slot] = squares.hi;
        sharedSquaresLo[t.slot] = squares.lo;
        sharedM2[t.slot] = m2s;
    }
    __syncthreads();
    // Every kGroupFan-th slot of a group adds the slots up to the next one, itself first, over its own.
    if (t.live && t.member % kGroupFan == 0) {
        const uint32_t count = t.groupSlots - t.member < kGroupFan ? t.groupSlots - t.member : kGroupFan;
        for (uint32_t k = 1; k < count; ++k) {
            wideAdd(sum, sharedSumHi[t.slot + k], sharedSumLo[t.slot + k]);
            wideAdd(squares, sharedSquaresHi[t.slot + k], sharedSquaresLo[t.slot + k]);
            m2s += sharedM2[t.slot + k];
        }
        sharedSumHi[t.slot] = sum.hi;
        sharedSumLo[t.slot] = sum.lo;
        sharedSquaresHi[t.slot] = squares.hi;
        sharedSquaresLo[t.slot] = squares.lo;
        sharedM2[t.slot] = m2s;
    }
    __syncthreads();
    // The group's first slot adds those, and has the group's statistics.
    if (t.live && t.member == 0) {
        for (uint32_t k = kGroupFan; k < t.groupSlots; k += kGroupFan) {
            wideAdd(sum, sharedSumHi[t.slot + k], sharedSumLo[t.slot + k]);
            wideAdd(squares, sharedSquaresHi[t.slot + k], sharedSquaresLo[t.slot + k]);
            m2s += sharedM2[t.slot + k];
        }
        const float count = static_cast<float>(layout.groupChannels);
        // sum / count as two floats: the quotient and what it leaves.
        const float offsetHi = sum.hi / count;
        const float offsetLo = (__fmaf_rn(-offsetHi, count, sum.hi) + sum.lo) / count;
        // squares - sum * (sum / count): the leading product with its rounding error, the leading difference with its
        // own, then the low parts.
        const float product = __fmul_rn(sum.hi, offsetHi);
        const float productError = __fmaf_rn(sum.hi, offsetHi, -product);
        float differenceError;
        const float difference = twoSum(squares.hi, -product, differenceError);
        const float low = differenceError - productError + squares.lo - sum.hi * offsetLo - sum.lo * offsetHi;
        const float between = difference + low;  // the sum of squares of the channels' means about the group's
        const float m2 = m2s + n * (between > 0.0f ? between : 0.0f);
        const float variance = m2 / (n * count);
        // The mean: the shift and the leading offset may nearly cancel, so that sum with its error, then the low parts.
        float meanError;
        const float meanHi = twoSum(groupShift, offsetHi, meanError);
        sharedMean[t.group] = meanHi + (meanError + offsetLo);
        sharedInvStd[t.group] = rsqrtf(variance + epsilon);
    }
    __syncthreads();
    float* sampleCoef = coef + sample * 3 * channels;
    for (uint32_t c = threadIdx.x; c < t.span; c += kThreads) {
        const uint32_t channel = t.firstChannel + c;
        const float mean = sharedMean[c / layout.groupChannels];
        const float invStd = sharedInvStd[c / layout.groupChannels];
        saveMean[sample * channels + channel] = mean;
        saveInvStd[sample * channels + channel] = invStd;
        sampleCoef[channel] = gamma[channel] * invStd;
        sampleCoef[channels + channel] = mean;
        sampleCoef[2 * channels + channel] = beta[channel];
    }
}

// The backward's: a channel's sums of g and of g * xhat from its partials (dbias and dscale of one sample: written
// where there is one, to sampleSums for batchNormSampleGradientSumsKernel where there are several), then the group's
// terms of dx from its channels': dx = invStd * (gamma * g - mean over the group's elements of gamma * g - xhat * mean
// of gamma * g * xhat), so k2 = invStd * sum over the group's channels of gamma * (sum g) / (rows * groupChannels), k3
// the same of gamma * (sum g * xhat), a group's value at each of its channels; a = gamma * invStd is the channel's.
// The backward apply's coefficients: a, beta, mean, invStd, k2, k3. After the channels' own launch (`joined`) a
// channel's sums are its first partials: one "row block" a channel.
__global__ void __launch_bounds__(256) groupNormBackwardFinishKernel(const float* __restrict__ partialG,
                                                                     const float* __restrict__ partialGX,
                                                                     const float* __restrict__ gamma,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ saveMean,
                                                                     const float* __restrict__ saveInvStd,
                                                                     float* __restrict__ dGamma,
                                                                     float* __restrict__ dBeta,
                                                                     float* __restrict__ sampleSums,
                                                                     float* __restrict__ coef,
                                                                     uint32_t channels,
                                                                     uint32_t samples,
                                                                     GroupFinish layout,
                                                                     float invRows) {
    __shared__ float sharedG[kThreads];   // a slot's channels' gamma * (sum of g), summed
    __shared__ float sharedGX[kThreads];  // their gamma * (sum of g * xhat)
    __shared__ float sharedK2[kThreads];  // a group's k2
    __shared__ float sharedK3[kThreads];  // and k3
    const GroupThread t = groupThread(layout);
    const uint64_t sample = blockIdx.y;
    const uint32_t joinBlocks = layout.joined != 0 ? 1u : layout.rowBlocks;
    float scaledG = 0.0f, scaledGX = 0.0f;
    for (uint32_t round = 0; round < t.rounds; ++round) {
        const uint32_t c = round * t.slots + t.slot;
        const uint32_t channel = t.firstChannel + c;
        const uint64_t index = sample * channels + channel;
        float sg = 0.0f, sgx = 0.0f;
        if (c < t.span)
            laneSums(partialG + index * layout.partialStride, partialGX + index * layout.partialStride, joinBlocks, t.lane,
                     1u << layout.laneShift, sg, sgx);
        for (uint32_t offset = (1u << layout.laneShift) / 2; offset > 0; offset /= 2) {
            sg += __shfl_down_sync(0xffffffffu, sg, offset);
            sgx += __shfl_down_sync(0xffffffffu, sgx, offset);
        }
        if (t.lane == 0 && c < t.span) {
            if (samples == 1) {
                dBeta[channel] = sg;
                dGamma[channel] = sgx;
            } else {
                sampleSums[index] = sg;
                sampleSums[static_cast<uint64_t>(samples) * channels + index] = sgx;
            }
            scaledG = __fmaf_rn(gamma[channel], sg, scaledG);
            scaledGX = __fmaf_rn(gamma[channel], sgx, scaledGX);
        }
    }
    if (t.lane == 0) {
        sharedG[t.slot] = scaledG;
        sharedGX[t.slot] = scaledGX;
    }
    __syncthreads();
    if (t.live && t.member % kGroupFan == 0) {
        const uint32_t count = t.groupSlots - t.member < kGroupFan ? t.groupSlots - t.member : kGroupFan;
        for (uint32_t k = 1; k < count; ++k) {
            scaledG += sharedG[t.slot + k];
            scaledGX += sharedGX[t.slot + k];
        }
        sharedG[t.slot] = scaledG;
        sharedGX[t.slot] = scaledGX;
    }
    __syncthreads();
    if (t.live && t.member == 0) {
        for (uint32_t k = kGroupFan; k < t.groupSlots; k += kGroupFan) {
            scaledG += sharedG[t.slot + k];
            scaledGX += sharedGX[t.slot + k];
        }
        // This slot's first channel is the group's first: the group's invStd is saved at each of its channels.
        const float perElement = saveInvStd[sample * channels + t.firstChannel + t.slot] * invRows / static_cast<float>(layout.groupChannels);
        sharedK2[t.group] = scaledG * perElement;
        sharedK3[t.group] = scaledGX * perElement;
    }
    __syncthreads();
    float* sampleCoef = coef + sample * 6 * channels;
    for (uint32_t c = threadIdx.x; c < t.span; c += kThreads) {
        const uint32_t channel = t.firstChannel + c;
        const float invStd = saveInvStd[sample * channels + channel];
        sampleCoef[channel] = gamma[channel] * invStd;
        sampleCoef[channels + channel] = beta[channel];
        sampleCoef[2 * channels + channel] = saveMean[sample * channels + channel];
        sampleCoef[3 * channels + channel] = invStd;
        sampleCoef[4 * channels + channel] = sharedK2[c / layout.groupChannels];
        sampleCoef[5 * channels + channel] = sharedK3[c / layout.groupChannels];
    }
}

// The kernels that take an epilogue (BatchNormDevice.h's bodies), compiled here for no activation. With an activation
// they are JIT kernels of the same bodies (Utilities/Expression/BatchNormEpilogueKernels.h).
template <typename T, int VEC>
__global__ void __launch_bounds__(256) batchNormApplyKernel(const RawPacket<T, VEC>* __restrict__ x,
                                                            RawPacket<T, VEC>* __restrict__ y,
                                                            const float* __restrict__ coef,
                                                            Partition part) {
    applyBody<T, VEC, IdentityEpilogue>(x, y, coef, part);
}

template <typename T, int VEC>
__global__ void __launch_bounds__(256) batchNormBackwardSumsKernel(const RawPacket<T, VEC>* __restrict__ x,
                                                                   const RawPacket<T, VEC>* __restrict__ dy,
                                                                   const float* __restrict__ gamma,
                                                                   const float* __restrict__ beta,
                                                                   const float* __restrict__ saveMean,
                                                                   const float* __restrict__ saveInvStd,
                                                                   float* __restrict__ partialG,
                                                                   float* __restrict__ partialGX,
                                                                   Partition part) {
    __shared__ float sharedG[kThreads * kMaxPacketElements];
    __shared__ float sharedGX[kThreads * kMaxPacketElements];
    backwardSumsBody<T, VEC, IdentityEpilogue>(x, dy, gamma, beta, saveMean, saveInvStd, partialG, partialGX, part, sharedG, sharedGX);
}

template <typename T, int VEC>
__global__ void __launch_bounds__(256) batchNormBackwardApplyKernel(const RawPacket<T, VEC>* __restrict__ x,
                                                                    const RawPacket<T, VEC>* __restrict__ dy,
                                                                    RawPacket<T, VEC>* __restrict__ dx,
                                                                    const float* __restrict__ coef,
                                                                    Partition part) {
    backwardApplyBody<T, VEC, IdentityEpilogue>(x, dy, dx, coef, part);
}
uint32_t elementBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
            return 4;
        default:
            return 0;
    }
}

uint64_t align16(uint64_t bytes) { return (bytes + 15) / 16 * 16; }

// A grid's rows (CUDA's limit on gridDim.y): samples a plan takes.
constexpr uint64_t kMaxSamples = 65535;

Partition partitionOf(const BatchNormKernelPlan& plan) {
    return Partition{plan.rows, plan.rowsPerBlock, plan.packets, plan.slicePackets, plan.slices, plan.rowBlocks, plan.applyInOrder ? 1u : 0u};
}

struct Workspace {
    float* partialA;
    float* partialB;
    float* coef;
    float* sampleSums;  // several samples: the backward's sums a sample, [2, samples, channels]
};

uint64_t partialBytesOf(uint64_t samples, uint64_t rowBlocks, uint64_t channels) {
    return align16(samples * rowBlocks * channels * sizeof(float));
}

Workspace carve(const BatchNormKernelPlan& plan, const Tensor& workspace) {
    uint8_t* base = static_cast<uint8_t*>(const_cast<Tensor&>(workspace).getMemPtr());
    const uint64_t partialBytes = partialBytesOf(plan.samples, plan.rowBlocks, plan.channels);
    Workspace w;
    w.partialA = reinterpret_cast<float*>(base);
    w.partialB = reinterpret_cast<float*>(base + partialBytes);
    w.coef = reinterpret_cast<float*>(base + 2 * partialBytes);
    w.sampleSums = reinterpret_cast<float*>(base + 2 * partialBytes + align16(plan.samples * 6 * plan.channels * sizeof(float)));
    return w;
}

void requirePlan(const BatchNormKernelPlan& plan) {
    if (plan.packets == 0 || plan.slicePackets == 0 || plan.slices == 0 || plan.rowBlocks == 0 || plan.rowsPerBlock == 0 ||
        plan.statsBlocks != plan.rowBlocks * plan.slices || plan.vec * plan.packets != plan.channels || plan.samples == 0 ||
        plan.samples > kMaxSamples || plan.groupChannels == 0 || plan.channels % plan.groupChannels != 0)
        throw std::invalid_argument("Thor batch normalization: the plan is not one planBatchNormKernels made.");
}

void requireFp32Channels(const Tensor& t, uint64_t channels, const Tensor& x, const char* name) {
    if (!t.isInitialized() || t.getDataType() != DataType::FP32 || t.getTotalNumElements() < channels ||
        t.getPlacement() != x.getPlacement()) {
        throw std::invalid_argument(std::string("Thor batch normalization: ") + name +
                                    " must be an FP32 tensor of at least `channels` values on x's GPU.");
    }
}

void requireRows(const Tensor& t, const BatchNormKernelPlan& plan, const Tensor& x, const char* name) {
    const uint64_t alignment = plan.form == BatchNormKernelForm::Packets ? 16 : elementBytes(plan.dtype);
    if (!t.isInitialized() || t.getDataType() != plan.dtype || t.getTotalNumElements() < plan.samples * plan.rows * plan.channels ||
        t.getPlacement() != x.getPlacement() || !t.isAligned(alignment)) {
        throw std::invalid_argument(std::string("Thor batch normalization: ") + name + " must be a " +
                                    TensorDescriptor::getElementTypeName(plan.dtype) + " tensor of [samples * rows, channels] on x's GPU" +
                                    (plan.form == BatchNormKernelForm::Packets ? ", 16-byte aligned (the plan's packet form)." : "."));
    }
}

void requireWorkspace(const BatchNormKernelPlan& plan, const Tensor& workspace, const Tensor& x) {
    requirePlan(plan);
    if (!workspace.isInitialized() || workspace.getArraySizeInBytes() < plan.workspaceBytes || !workspace.isAligned(16) ||
        workspace.getPlacement() != x.getPlacement()) {
        throw std::invalid_argument("Thor batch normalization: the workspace is smaller than the plan's, misaligned or elsewhere.");
    }
}

// The finish kernels' form for a plan: a thread a channel of a sample where one round of its loads takes every row
// block, a warp otherwise (see kFinishBlocksInFlight).
bool finishByThread(const BatchNormKernelPlan& plan) { return plan.rowBlocks <= static_cast<uint32_t>(kFinishBlocksInFlight); }

// Their blocks: `items` channels (of every sample), a warp or a thread each.
uint32_t finishBlocks(uint64_t items, bool byThread) {
    const uint64_t perBlock = byThread ? kThreads : kThreads / 32;
    return static_cast<uint32_t>((items + perBlock - 1) / perBlock);
}

dim3 passGrid(const BatchNormKernelPlan& plan) { return dim3(plan.statsBlocks, plan.samples, 1); }

// Group normalization's finishes (the kernels' comment). Joining a channel's row blocks themselves: lanes for them,
// one round of their loads where 32 lanes or fewer do it. After the channels' own launch (joined): a lane a channel.
// As many whole groups a block as its slots take, at least one.
GroupFinish groupFinishOf(const BatchNormKernelPlan& plan, bool joined) {
    GroupFinish layout;
    layout.groupChannels = plan.groupChannels;
    layout.groups = static_cast<uint32_t>(plan.channels / plan.groupChannels);
    layout.rowBlocks = plan.rowBlocks;
    layout.partialStride = plan.rowBlocks;
    layout.joined = joined ? 1u : 0u;
    layout.laneShift = 0;
    while (!joined && layout.laneShift < 5 && (static_cast<uint32_t>(kFinishBlocksInFlight) << layout.laneShift) < plan.rowBlocks)
        ++layout.laneShift;
    const uint32_t slots = kThreads >> layout.laneShift;
    layout.groupsPerBlock = std::min(layout.groups, std::max<uint32_t>(1, slots / layout.groupChannels));
    return layout;
}

// Whether a plan's group finishes are two launches (GroupFinish's comment): where a block joining its group's
// channels' row blocks itself would take kGroupFinishStagesFromRounds rounds or more with 8 lanes or more a slot (two
// or more rounds of a lane's loads and three or more shuffles of each sum a round), and from
// kGroupFinishStagesFromShortRounds with fewer. From the 2429 variants run with its FP64 sums' serial cost taken off
// (43 ns a slot the first slot of a group added): at 16 lanes and 4 rounds two launches were 1.3 us faster, at 4 lanes
// and 4 rounds the same, at 2 lanes and 3 rounds 1.5 us slower. A lane a channel (at most kFinishBlocksInFlight row
// blocks) has nothing for a first launch to save, and the channels' launch needs two row blocks to write to.
constexpr uint32_t kGroupFinishStagesFromRounds = 3;
constexpr uint32_t kGroupFinishStagesFromShortRounds = 5;

bool groupFinishInStages(const BatchNormKernelPlan& plan) {
    if (plan.rowBlocks < 2)
        return false;
    if (plan.groupFinishStages != 0)
        return plan.groupFinishStages == 2;
    const GroupFinish whole = groupFinishOf(plan, false);
    const uint32_t slots = kThreads >> whole.laneShift;
    const uint32_t rounds = (whole.groupsPerBlock * whole.groupChannels + slots - 1) / slots;
    return whole.laneShift > 0 && rounds >= (whole.laneShift >= 3 ? kGroupFinishStagesFromRounds : kGroupFinishStagesFromShortRounds);
}

dim3 groupFinishGrid(const BatchNormKernelPlan& plan, const GroupFinish& layout) {
    return dim3((layout.groups + layout.groupsPerBlock - 1) / layout.groupsPerBlock, plan.samples, 1);
}

// The launches with running statistics are batch normalization's: one sample, a channel's own statistics.
void requireOneSample(const BatchNormKernelPlan& plan, const char* what) {
    if (plan.samples != 1)
        throw std::invalid_argument(std::string("Thor batch normalization: ") + what +
                                    " is batch normalization's (one sample); this plan normalizes each of " +
                                    std::to_string(plan.samples) + " samples on its own.");
    if (plan.groupChannels != 1)
        throw std::invalid_argument(std::string("Thor batch normalization: ") + what +
                                    " is batch normalization's (a channel's own statistics); this plan normalizes groups of " +
                                    std::to_string(plan.groupChannels) + " channels.");
}

// fn.template operator()<T, VEC>() for the plan's type and form.
template <typename Fn>
void dispatch(const BatchNormKernelPlan& plan, Fn&& fn) {
    const bool packets = plan.form == BatchNormKernelForm::Packets;
    switch (plan.dtype) {
        case DataType::FP32:
            packets ? fn.template operator()<float, 4>() : fn.template operator()<float, 1>();
            return;
        case DataType::FP16:
            packets ? fn.template operator()<__half, 8>() : fn.template operator()<__half, 1>();
            return;
        case DataType::BF16:
            packets ? fn.template operator()<__nv_bfloat16, 8>() : fn.template operator()<__nv_bfloat16, 1>();
            return;
        default:
            throw std::invalid_argument("Thor batch normalization takes FP16, BF16 or FP32 rows.");
    }
}

void requireStream(const Tensor& x, Stream& stream) { THOR_THROW_IF_FALSE(stream.getGpuNum() == x.getPlacement().getDeviceNum()); }

// The statistics pass and the forward finish. running: batch normalization's running statistics (one sample), or none.
void launchStatisticsAndFinish(const BatchNormKernelPlan& plan,
                               const Tensor& x,
                               const Tensor& gamma,
                               const Tensor& beta,
                               float* runningMean,
                               float* runningVariance,
                               Tensor& saveMean,
                               Tensor& saveInvStd,
                               double exponentialAverageFactor,
                               double epsilon,
                               const Tensor& workspace,
                               Stream& stream) {
    requireWorkspace(plan, workspace, x);
    requireRows(x, plan, x, "x");
    requireFp32Channels(gamma, plan.channels, x, "gamma");
    requireFp32Channels(beta, plan.channels, x, "beta");
    requireFp32Channels(saveMean, plan.samples * plan.channels, x, "saved mean");
    requireFp32Channels(saveInvStd, plan.samples * plan.channels, x, "saved inverse standard deviation");
    THOR_THROW_IF_FALSE(epsilon > 0.0);
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const Partition part = partitionOf(plan);
    ScopedGpu scopedGpu(plan.gpuNum);
    dispatch(plan, [&]<typename T, int VEC>() {
        batchNormStatsKernel<T, VEC><<<passGrid(plan), kThreads, 0, stream.getStream()>>>(
            static_cast<const RawPacket<T, VEC>*>(x.getMemPtr()), w.partialA, w.partialB, part);
    });
    CUDA_CHECK(cudaGetLastError());
    if (plan.groupChannels > 1) {
        THOR_THROW_IF_FALSE(runningMean == nullptr && runningVariance == nullptr);
        const uint32_t channels = static_cast<uint32_t>(plan.channels);
        const bool inStages = groupFinishInStages(plan);
        if (inStages) {
            groupNormChannelMomentsKernel<<<finishBlocks(plan.samples * plan.channels, false), kThreads, 0, stream.getStream()>>>(
                w.partialA, w.partialB, plan.rows, plan.rowsPerBlock, plan.rowBlocks, channels, plan.samples);
            CUDA_CHECK(cudaGetLastError());
        }
        const GroupFinish layout = groupFinishOf(plan, inStages);
        groupNormForwardFinishKernel<<<groupFinishGrid(plan, layout), kThreads, 0, stream.getStream()>>>(
            w.partialA, w.partialB, gamma.getMemPtr<float>(), beta.getMemPtr<float>(), saveMean.getMemPtr<float>(),
            saveInvStd.getMemPtr<float>(), w.coef, plan.rows, plan.rowsPerBlock, channels, layout, static_cast<float>(epsilon));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool byThread = finishByThread(plan);
    const uint32_t blocks = finishBlocks(plan.samples * plan.channels, byThread);
    if (byThread) {
        batchNormForwardFinishKernel<1><<<blocks, kThreads, 0, stream.getStream()>>>(
            w.partialA, w.partialB, gamma.getMemPtr<float>(), beta.getMemPtr<float>(), runningMean, runningVariance,
            saveMean.getMemPtr<float>(), saveInvStd.getMemPtr<float>(), w.coef, plan.rows, plan.rowsPerBlock, plan.rowBlocks,
            static_cast<uint32_t>(plan.channels), plan.samples, static_cast<float>(exponentialAverageFactor), static_cast<float>(epsilon));
    } else {
        batchNormForwardFinishKernel<32><<<blocks, kThreads, 0, stream.getStream()>>>(
            w.partialA, w.partialB, gamma.getMemPtr<float>(), beta.getMemPtr<float>(), runningMean, runningVariance,
            saveMean.getMemPtr<float>(), saveInvStd.getMemPtr<float>(), w.coef, plan.rows, plan.rowsPerBlock, plan.rowBlocks,
            static_cast<uint32_t>(plan.channels), plan.samples, static_cast<float>(exponentialAverageFactor), static_cast<float>(epsilon));
    }
    CUDA_CHECK(cudaGetLastError());
}

void launchPrecompiledStatistics(const BatchNormKernelPlan& plan,
                                 const Tensor& x,
                                 const Tensor& gamma,
                                 const Tensor& beta,
                                 Tensor& runningMean,
                                 Tensor& runningVariance,
                                 Tensor& saveMean,
                                 Tensor& saveInvStd,
                                 double exponentialAverageFactor,
                                 double epsilon,
                                 const Tensor& workspace,
                                 Stream stream) {
    requireOneSample(plan, "a training forward with running statistics");
    requireFp32Channels(runningMean, plan.channels, x, "running mean");
    requireFp32Channels(runningVariance, plan.channels, x, "running variance");
    launchStatisticsAndFinish(plan, x, gamma, beta, runningMean.getMemPtr<float>(), runningVariance.getMemPtr<float>(), saveMean, saveInvStd,
                              exponentialAverageFactor, epsilon, workspace, stream);
}

void launchPrecompiledSampleStatistics(const BatchNormKernelPlan& plan,
                                       const Tensor& x,
                                       const Tensor& gamma,
                                       const Tensor& beta,
                                       Tensor& saveMean,
                                       Tensor& saveInvStd,
                                       double epsilon,
                                       const Tensor& workspace,
                                       Stream stream) {
    launchStatisticsAndFinish(plan, x, gamma, beta, nullptr, nullptr, saveMean, saveInvStd, 0.0, epsilon, workspace, stream);
}

void launchPrecompiledInferenceCoefficients(const BatchNormKernelPlan& plan,
                                            const Tensor& x,
                                            const Tensor& gamma,
                                            const Tensor& beta,
                                            const Tensor& runningMean,
                                            const Tensor& runningVariance,
                                            double epsilon,
                                            const Tensor& workspace,
                                            Stream stream) {
    requireWorkspace(plan, workspace, x);
    requireOneSample(plan, "the forward on the running statistics");
    for (const auto& [tensor, name] : {std::pair<const Tensor*, const char*>{&gamma, "gamma"},
                                       {&beta, "beta"},
                                       {&runningMean, "running mean"},
                                       {&runningVariance, "running variance"}})
        requireFp32Channels(*tensor, plan.channels, x, name);
    THOR_THROW_IF_FALSE(epsilon > 0.0);
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const uint32_t channels = static_cast<uint32_t>(plan.channels);
    ScopedGpu scopedGpu(plan.gpuNum);
    batchNormInferenceCoefficientsKernel<<<(channels + kThreads - 1) / kThreads, kThreads, 0, stream.getStream()>>>(
        gamma.getMemPtr<float>(), beta.getMemPtr<float>(), runningMean.getMemPtr<float>(), runningVariance.getMemPtr<float>(), w.coef,
        channels, static_cast<float>(epsilon));
    CUDA_CHECK(cudaGetLastError());
}

void launchPrecompiledApply(const BatchNormKernelPlan& plan, const Tensor& x, Tensor& y, const Tensor& workspace, Stream stream) {
    requireWorkspace(plan, workspace, x);
    requireRows(x, plan, x, "x");
    requireRows(y, plan, x, "y");
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const Partition part = partitionOf(plan);
    ScopedGpu scopedGpu(plan.gpuNum);
    dispatch(plan, [&]<typename T, int VEC>() {
        batchNormApplyKernel<T, VEC><<<passGrid(plan), kThreads, 0, stream.getStream()>>>(
            static_cast<const RawPacket<T, VEC>*>(x.getMemPtr()), static_cast<RawPacket<T, VEC>*>(y.getMemPtr()), w.coef, part);
    });
    CUDA_CHECK(cudaGetLastError());
}

void launchPrecompiledBackwardFinish(const BatchNormKernelPlan& plan,
                                     const Tensor& x,
                                     const Tensor& gamma,
                                     const Tensor& beta,
                                     const Tensor& saveMean,
                                     const Tensor& saveInvStd,
                                     Tensor& dGamma,
                                     Tensor& dBeta,
                                     const Tensor& workspace,
                                     Stream stream) {
    requireWorkspace(plan, workspace, x);
    for (const auto& [tensor, name] : {std::pair<const Tensor*, const char*>{&gamma, "gamma"},
                                       {&beta, "beta"},
                                       {&dGamma, "dgamma"},
                                       {&dBeta, "dbeta"}})
        requireFp32Channels(*tensor, plan.channels, x, name);
    requireFp32Channels(saveMean, plan.samples * plan.channels, x, "saved mean");
    requireFp32Channels(saveInvStd, plan.samples * plan.channels, x, "saved inverse standard deviation");
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    ScopedGpu scopedGpu(plan.gpuNum);
    const uint32_t channels = static_cast<uint32_t>(plan.channels);
    const bool byThread = finishByThread(plan);
    const uint32_t blocks = finishBlocks(plan.samples * plan.channels, byThread);
    if (plan.groupChannels > 1) {
        const bool inStages = groupFinishInStages(plan);
        if (inStages) {
            groupNormChannelSumsKernel<<<finishBlocks(plan.samples * plan.channels, false), kThreads, 0, stream.getStream()>>>(
                w.partialA, w.partialB, plan.rowBlocks, channels, plan.samples);
            CUDA_CHECK(cudaGetLastError());
        }
        const GroupFinish layout = groupFinishOf(plan, inStages);
        groupNormBackwardFinishKernel<<<groupFinishGrid(plan, layout), kThreads, 0, stream.getStream()>>>(
            w.partialA, w.partialB, gamma.getMemPtr<float>(), beta.getMemPtr<float>(), saveMean.getMemPtr<float>(),
            saveInvStd.getMemPtr<float>(), dGamma.getMemPtr<float>(), dBeta.getMemPtr<float>(), w.sampleSums, w.coef, channels, plan.samples,
            layout, 1.0f / static_cast<float>(plan.rows));
    } else if (byThread) {
        batchNormBackwardFinishKernel<1><<<blocks, kThreads, 0, stream.getStream()>>>(
            w.partialA, w.partialB, gamma.getMemPtr<float>(), beta.getMemPtr<float>(), saveMean.getMemPtr<float>(),
            saveInvStd.getMemPtr<float>(), dGamma.getMemPtr<float>(), dBeta.getMemPtr<float>(), w.sampleSums, w.coef, plan.rowBlocks, channels,
            plan.samples, 1.0f / static_cast<float>(plan.rows));
    } else {
        batchNormBackwardFinishKernel<32><<<blocks, kThreads, 0, stream.getStream()>>>(
            w.partialA, w.partialB, gamma.getMemPtr<float>(), beta.getMemPtr<float>(), saveMean.getMemPtr<float>(),
            saveInvStd.getMemPtr<float>(), dGamma.getMemPtr<float>(), dBeta.getMemPtr<float>(), w.sampleSums, w.coef, plan.rowBlocks, channels,
            plan.samples, 1.0f / static_cast<float>(plan.rows));
    }
    CUDA_CHECK(cudaGetLastError());
    if (plan.samples > 1) {
        batchNormSampleGradientSumsKernel<<<(channels + kSampleSumsChannels - 1) / kSampleSumsChannels, kSampleSumsThreads, 0, stream.getStream()>>>(
            w.sampleSums, dGamma.getMemPtr<float>(), dBeta.getMemPtr<float>(), channels, plan.samples);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

void launchPrecompiledForwardTraining(const BatchNormKernelPlan& plan,
                                      const Tensor& x,
                                      Tensor& y,
                                      const Tensor& gamma,
                                      const Tensor& beta,
                                      Tensor& runningMean,
                                      Tensor& runningVariance,
                                      Tensor& saveMean,
                                      Tensor& saveInvStd,
                                      double exponentialAverageFactor,
                                      double epsilon,
                                      const Tensor& workspace,
                                      Stream stream) {
    requireRows(y, plan, x, "y");
    launchPrecompiledStatistics(plan, x, gamma, beta, runningMean, runningVariance, saveMean, saveInvStd, exponentialAverageFactor, epsilon,
                              workspace, stream);
    launchPrecompiledApply(plan, x, y, workspace, stream);
}

void launchPrecompiledForwardInference(const BatchNormKernelPlan& plan,
                                       const Tensor& x,
                                       Tensor& y,
                                       const Tensor& gamma,
                                       const Tensor& beta,
                                       const Tensor& runningMean,
                                       const Tensor& runningVariance,
                                       double epsilon,
                                       const Tensor& workspace,
                                       Stream stream) {
    requireRows(x, plan, x, "x");
    requireRows(y, plan, x, "y");
    launchPrecompiledInferenceCoefficients(plan, x, gamma, beta, runningMean, runningVariance, epsilon, workspace, stream);
    launchPrecompiledApply(plan, x, y, workspace, stream);
}

void launchPrecompiledInstanceNormForward(const BatchNormKernelPlan& plan,
                                          const Tensor& x,
                                          Tensor& y,
                                          const Tensor& gamma,
                                          const Tensor& beta,
                                          Tensor& saveMean,
                                          Tensor& saveInvStd,
                                          double epsilon,
                                          const Tensor& workspace,
                                          Stream stream) {
    requireRows(y, plan, x, "y");
    launchPrecompiledSampleStatistics(plan, x, gamma, beta, saveMean, saveInvStd, epsilon, workspace, stream);
    launchPrecompiledApply(plan, x, y, workspace, stream);
}

void launchPrecompiledBackward(const BatchNormKernelPlan& plan,
                               const Tensor& x,
                               const Tensor& dy,
                               std::optional<Tensor> dx,
                               const Tensor& gamma,
                               const Tensor& beta,
                               const Tensor& saveMean,
                               const Tensor& saveInvStd,
                               Tensor& dGamma,
                               Tensor& dBeta,
                               const Tensor& workspace,
                               Stream stream) {
    requireWorkspace(plan, workspace, x);
    requireRows(x, plan, x, "x");
    requireRows(dy, plan, x, "dy");
    if (dx.has_value())
        requireRows(dx.value(), plan, x, "dx");
    requireFp32Channels(gamma, plan.channels, x, "gamma");
    requireFp32Channels(beta, plan.channels, x, "beta");
    requireFp32Channels(saveMean, plan.samples * plan.channels, x, "saved mean");
    requireFp32Channels(saveInvStd, plan.samples * plan.channels, x, "saved inverse standard deviation");
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const Partition part = partitionOf(plan);
    {
        ScopedGpu scopedGpu(plan.gpuNum);
        dispatch(plan, [&]<typename T, int VEC>() {
            using Raw = RawPacket<T, VEC>;
            batchNormBackwardSumsKernel<T, VEC><<<passGrid(plan), kThreads, 0, stream.getStream()>>>(
                static_cast<const Raw*>(x.getMemPtr()), static_cast<const Raw*>(dy.getMemPtr()), gamma.getMemPtr<float>(),
                beta.getMemPtr<float>(), saveMean.getMemPtr<float>(), saveInvStd.getMemPtr<float>(), w.partialA, w.partialB, part);
        });
        CUDA_CHECK(cudaGetLastError());
    }
    launchPrecompiledBackwardFinish(plan, x, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    if (!dx.has_value())
        return;  // the parameter gradients alone
    ScopedGpu scopedGpu(plan.gpuNum);
    dispatch(plan, [&]<typename T, int VEC>() {
        using Raw = RawPacket<T, VEC>;
        batchNormBackwardApplyKernel<T, VEC><<<passGrid(plan), kThreads, 0, stream.getStream()>>>(
            static_cast<const Raw*>(x.getMemPtr()), static_cast<const Raw*>(dy.getMemPtr()), static_cast<Raw*>(dx.value().getMemPtr()), w.coef,
            part);
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace PrecompiledBatchNorm

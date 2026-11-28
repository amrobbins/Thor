#pragma once

// Device code and layout arithmetic of the packed LayerNorm backward (PackedLayerNormBackwardKernel.cu includes this;
// nothing else in the library does). Kept apart so the kernels can also be compiled for a host emulation.
//
// Per active row r of x, dY [rows, H] (FP32 statistics mean[r], inv_std[r]; FP32 gamma[H]):
//   q_j = dY_j gamma_j, z_j = (x_j - mean) inv_std
//   dX_j = inv_std (q_j - sum(q) / H - z_j sum(q z) / H)
//   dGamma_j = sum over rows of dY_j z_j, dBeta_j = sum over rows of dY_j
//
// Main kernel: a group of W threads processes one row at a time; thread t of a group owns the same columns in every
// row: for chunk c < kChunks, vector k < kVecs, the VW consecutive columns starting at
//   strip start + ((c kVecs + k) W + t) VW
// so a warp's loads of one (c, k) are contiguous 16-byte vectors (VW = 16 / sizeof(T)), or contiguous scalars
// (VW = 1, used when H is not a multiple of 16 bytes). With kChunks = 1 the row's x and dY stay in registers between
// the row sums and dX (each element read once); with kChunks > 1 (wide rows) the second pass reads the row again
// (from L1 / L2: the group read it just before). The thread's dGamma / dBeta partials accumulate in
// registers over all the rows its group processes, so x and dY are read once for all three outputs.
//
// W <= 32: W is a power of two; W > 32: W a multiple of 32. A block holds as many groups (rows at a time) as fit 256
// threads (at least one). Row sums: within the warp by xor butterfly (every lane ends with bitwise the same value),
// then for W > 32 across the group's warps in shared memory (two slots alternating by row, so one barrier a row).
//
// A block b processes the contiguous rows [b R, (b + 1) R), its groups taking rows b R + g, b R + g + groups, ...; every
// warp runs the same number of iterations (rows past the end are predicated off) so the shuffles and barriers are
// uniform. At the end the block writes its dGamma / dBeta partial row [b][H] (groups combined first, in group order).
// The finalize kernel sums the partial rows per column in a fixed order. No atomics: the results are the same bits run
// to run for one GPU, shape and grid.
//
// Wide rows (more columns than 1024 threads hold, strips > 1): gridDim.y = strips, each block a column strip of
// W x C columns; the row sums come from the row-sums kernel first (kSumsGiven).

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace ThorImplementation {
namespace PackedLayerNormBackwardDetail {

inline constexpr uint32_t kGroupBlockThreads = 256;  // a block's thread target
inline constexpr uint32_t kRowSumsThreads = 256;
inline constexpr uint32_t kFinalizeThreads = 512;       // 16 warps
// The claim state at the start of the workspace: [0] the slice counter, [1] and [2] a tag. The finalize kernel leaves
// {0, tag} behind after every launch; a main kernel claims slices only when it finds the tag (so a workspace that was
// never initialized runs its first launch interleaved, which hands out the same slices statically).
inline constexpr uint32_t kClaimTagA = 0x7C1A9E35u;
inline constexpr uint32_t kClaimTagB = 0xC4D2F00Du;
inline constexpr uint32_t kFinalizeRowsAtOnce = 16;  // most rows of a lane's loads in flight together (two loads a row)

// ---------------------------------------------------------------------------------------------------------------------
// Host-side layout (pure arithmetic, shared with the emulation).

struct Layout {
    uint32_t vecWidth = 1;       // VW: elements a vector
    uint32_t vecs = 1;           // kVecs
    uint32_t chunks = 1;         // kChunks
    uint32_t threadsPerRow = 0;  // W
    uint32_t groups = 1;         // rows a block holds at a time
    uint32_t blockThreads = 0;   // groups x W
    uint32_t strips = 1;
    uint64_t stripColumns = 0;   // columns a strip covers (W x C), the whole row when strips == 1
    uint32_t columnsPerThread() const { return vecWidth * vecs * chunks; }
};

// The largest group (and block) of a configuration: its kernel's launch bound, set by the registers a thread needs.
// One pass: 512 threads (up to 128 registers). Chunked: the dGamma / dBeta partials take two registers a column, so 16
// columns a thread fit 64 registers (1024 threads), 32 columns need 128 (512).
#if defined(__CUDACC__)
#define THOR_PLNB_HOST_DEVICE __host__ __device__
#else
#define THOR_PLNB_HOST_DEVICE
#endif
// Host and device: the plan's layout and the kernels' launch bounds and shared arrays use it.
THOR_PLNB_HOST_DEVICE constexpr uint32_t maxThreadsFor(uint32_t vecWidth, uint32_t vecs, uint32_t chunks) {
    return chunks > 1 && vecWidth * vecs * chunks <= 16 ? 1024u : 512u;
}

// The main kernel's launch bound, which is also its register cap (64K registers an SM / the bound). Chunked rows:
// their largest block. One pass: 512, except that the 16-bit one-vector kernel also exists with 768 (at most 85
// registers: three 256-thread blocks an SM). Measured on a 5090: 768 is the one for rows of several groups a block
// (1648 against 1647: bf16 512-1024 at 8192 rows +6-10%); 512 for rows of one group (hidden 2048 / 4096 at 2048
// rows: 1.49 / 1.66 TB/s against 1.41 / 1.59, the same grid).
THOR_PLNB_HOST_DEVICE constexpr uint32_t defaultBoundFor(uint32_t vecWidth, uint32_t vecs, uint32_t chunks) {
    return chunks > 1 ? maxThreadsFor(vecWidth, vecs, chunks) : 512u;
}

inline uint32_t pow2Ceil(uint32_t v) {
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

// Layout for a configuration (vecWidth, vecs, chunks) at hidden H. strips > 1 when one row does not fit the
// configuration's largest group; the caller decides whether that configuration may strip.
inline Layout layoutFor(uint64_t hidden, uint32_t vecWidth, uint32_t vecs, uint32_t chunks) {
    Layout l;
    l.vecWidth = vecWidth;
    l.vecs = vecs;
    l.chunks = chunks;
    const uint64_t vectorsPerRow = hidden / vecWidth;
    const uint64_t perThread = static_cast<uint64_t>(vecs) * chunks;
    const uint64_t need = (vectorsPerRow + perThread - 1) / perThread;
    const uint32_t limit = maxThreadsFor(vecWidth, vecs, chunks);
    if (need <= limit) {
        l.threadsPerRow = need <= 32 ? pow2Ceil(static_cast<uint32_t>(need)) : static_cast<uint32_t>((need + 31) / 32 * 32);
        l.groups = kGroupBlockThreads / l.threadsPerRow > 0 ? kGroupBlockThreads / l.threadsPerRow : 1;
        l.blockThreads = l.groups * l.threadsPerRow;
        l.stripColumns = hidden;
    } else {
        l.threadsPerRow = limit;
        l.groups = 1;
        l.blockThreads = limit;
        l.stripColumns = static_cast<uint64_t>(limit) * l.columnsPerThread();
        l.strips = static_cast<uint32_t>((hidden + l.stripColumns - 1) / l.stripColumns);
    }
    return l;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device code.

template <typename T>
__device__ __forceinline__ float toF(T v) {
    return static_cast<float>(v);
}
template <typename T>
__device__ __forceinline__ T fromF(float v) {
    return static_cast<T>(v);
}
#if defined(__CUDACC__)
template <>
__device__ __forceinline__ float toF<__half>(__half v) {
    return __half2float(v);
}
template <>
__device__ __forceinline__ __half fromF<__half>(float v) {
    return __float2half_rn(v);
}
template <>
__device__ __forceinline__ float toF<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 fromF<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}
#endif

template <typename T, uint32_t VW>
struct Pack {
    T e[VW];
};

template <typename T, uint32_t VW>
__device__ __forceinline__ Pack<T, VW> loadPack(const T* p) {
    Pack<T, VW> r;
    if constexpr (VW * sizeof(T) == 16) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        r = *reinterpret_cast<const Pack<T, VW>*>(&u);
    } else {
#pragma unroll
        for (uint32_t i = 0; i < VW; ++i) r.e[i] = p[i];
    }
    return r;
}

template <typename T, uint32_t VW>
__device__ __forceinline__ void storePack(T* p, const Pack<T, VW>& v) {
    if constexpr (VW * sizeof(T) == 16) {
        *reinterpret_cast<uint4*>(p) = *reinterpret_cast<const uint4*>(&v);
    } else {
#pragma unroll
        for (uint32_t i = 0; i < VW; ++i) p[i] = v.e[i];
    }
}

template <uint32_t VW>
__device__ __forceinline__ void loadFloats(const float* p, float (&out)[VW]) {
    if constexpr (VW % 4 == 0) {
#pragma unroll
        for (uint32_t i = 0; i < VW; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(p + i);
            out[i] = v.x;
            out[i + 1] = v.y;
            out[i + 2] = v.z;
            out[i + 3] = v.w;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0; i < VW; ++i) out[i] = p[i];
    }
}

template <uint32_t VW>
__device__ __forceinline__ void storeFloats(float* p, const float* in) {
    if constexpr (VW % 4 == 0) {
#pragma unroll
        for (uint32_t i = 0; i < VW; i += 4) *reinterpret_cast<float4*>(p + i) = make_float4(in[i], in[i + 1], in[i + 2], in[i + 3]);
    } else {
#pragma unroll
        for (uint32_t i = 0; i < VW; ++i) p[i] = in[i];
    }
}

// Sum of (a, b) over the width lanes of a power-of-two lane group (width <= 32), by xor butterfly: every lane of the
// group ends with the same bits (each step adds the same two values in either order).
__device__ __forceinline__ void groupButterfly(float& a, float& b, uint32_t width) {
    for (uint32_t offset = width >> 1; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, offset);
        b += __shfl_xor_sync(0xffffffffu, b, offset);
    }
}

struct MainParams {
    const void* x;
    const void* dy;
    const float* gamma;
    const float* mean;
    const float* invStd;
    void* dx;
    float* partialGamma;  // [gridDim.x][hidden]
    float* partialBeta;   // [gridDim.x][hidden]
    float2* rowSums;         // [rows] (sum q, sum q z): written by the row-sums kernel, read with kSumsGiven
    uint64_t rows;           // active rows
    uint64_t hidden;
    uint64_t stripColumns;
    uint32_t* sliceCounter;  // the claim state; null: a block's slices are fixed (b, b + grid, ...)
    uint32_t slices;         // ceil(rounds / sliceRounds), a round being one row a group of the block
    uint32_t sliceRounds;
    uint32_t threadsPerRow;
    uint32_t groups;
};

// Keeps the compiler from carrying values derived from v (float conversions, products) across this point: after it, v
// is opaque, so anything computed from it is recomputed from v's registers. Used after the row reduction so a row is
// held as its packed elements (half the registers for 16-bit types) rather than as the floats of the first pass.
template <typename T, uint32_t VW>
__device__ __forceinline__ void makeOpaque(Pack<T, VW>& v) {
#if defined(__CUDA_ARCH__)
    if constexpr (sizeof(Pack<T, VW>) % 4 == 0) {
        uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (uint32_t i = 0; i < sizeof(Pack<T, VW>) / 4; ++i) asm volatile("" : "+r"(w[i]));
    } else {
        uint16_t* w = reinterpret_cast<uint16_t*>(&v);
        asm volatile("" : "+h"(w[0]));
    }
#else
    (void)v;
#endif
}

// The same for one float (through its bits: only integer register operands are used).
__device__ __forceinline__ void makeOpaqueFloat(float& v) {
#if defined(__CUDA_ARCH__)
    uint32_t bits = __float_as_uint(v);
    asm volatile("" : "+r"(bits));
    v = __uint_as_float(bits);
#else
    (void)v;
#endif
}

template <typename P>
__device__ __forceinline__ P opaquePointer(P p) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+l"(p));
#endif
    return p;
}

// kBound: the launch bound (see defaultBoundFor). kClaim: the kernel can claim slices (p.sliceCounter is the claim
// state); without it the slices are fixed at compile time, so the loops carry no claim branches or hand-over barrier
// (1650 / 1651 decided it per launch from memory, and every fixed schedule ran 0.5-2 us slower at 4-9 rounds a block).
template <typename T, uint32_t VW, uint32_t kVecs, uint32_t kChunks, bool kSumsGiven, uint32_t kBound, bool kClaim>
__global__ void __launch_bounds__(kBound) packedLayerNormBackwardMain(const MainParams p) {
    static_assert(!(kClaim && kSumsGiven), "strips do not claim");
    constexpr uint32_t C = VW * kVecs * kChunks;
    constexpr uint32_t kMaxThreads = maxThreadsFor(VW, kVecs, kChunks);
    static_assert(kMaxThreads <= kBound, "a block must fit the launch bound");
    // Claimed slices handed from thread 0 to the block, by the parity of the block's slice count (a warp may still
    // read one slot while thread 0 writes the other).
    __shared__ uint32_t claimedSlice[2];
    // Row-sum slots for groups wider than a warp: [parity][warp of the block] (sum q, sum q z).
    __shared__ float2 crossWarp[2][32];
    // One column a thread at a time, for combining the groups' partials at the end (groups > 1).
    __shared__ float combineGamma[kMaxThreads];
    __shared__ float combineBeta[kMaxThreads];

    const T* __restrict__ x = static_cast<const T*>(p.x);
    const T* __restrict__ dy = static_cast<const T*>(p.dy);
    T* __restrict__ dx = static_cast<T*>(p.dx);
    const uint32_t W = p.threadsPerRow;
    const uint32_t tid = threadIdx.x;
    const uint32_t group = tid / W;
    const uint32_t t = tid - group * W;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t groupWarps = W >> 5;            // warps of a group wider than a warp
    const uint32_t firstWarp = group * groupWarps;  // the group's first warp in the block (W > 32)
    const uint64_t H = p.hidden;
    const uint64_t stripStart = static_cast<uint64_t>(blockIdx.y) * p.stripColumns;
    const uint64_t stripEnd64 = stripStart + p.stripColumns < H ? stripStart + p.stripColumns : H;
    // Columns fit 32 bits (hidden < 2^31 is checked at plan time). A thread's column of (chunk c, vector k) is
    // columnBase + (c kVecs + k) W VW; computed where used rather than held in registers.
    const uint32_t stripEnd = static_cast<uint32_t>(stripEnd64);
    const uint32_t columnBase = static_cast<uint32_t>(stripStart) + t * VW;
    const uint32_t columnStep = W * VW;
    auto columnOf = [&](uint32_t c, uint32_t k) { return columnBase + (c * kVecs + k) * columnStep; };
    auto liveAt = [&](uint32_t c, uint32_t k) { return columnOf(c, k) < stripEnd; };
    const float invH = 1.0f / static_cast<float>(H);

    float accGamma[C];
    float accBeta[C];
#pragma unroll
    for (uint32_t i = 0; i < C; ++i) {
        accGamma[i] = 0.0f;
        accBeta[i] = 0.0f;
    }

    // Rows go in rounds (round g: rows g groups .. + groups, one a group of the block) and rounds in slices of
    // p.sliceRounds. Block b takes slice b, then slice b + grid. After that either slice + grid again (no counter:
    // the same rows a block every run) or the next slice nobody has claimed (counter): thread 0 claims at the first
    // round of each slice, and the claim is handed to the block at the slice's last round, with the reduction's
    // barrier (one of its own for groups within a warp), for the slice after the next one. So the next slice is
    // always known when its first row's loads are issued, and the claim's round trip overlaps a round. Which block
    // gets which slice then depends on timing: dX is the same bits every run, the order of the dScale / dBias
    // additions is not. Every value here is the same in every thread of the block.
    // Nothing writes the tag while a main kernel runs, so every thread reads the same.
    const bool claim = kClaim ? (p.sliceCounter[1] == kClaimTagA && p.sliceCounter[2] == kClaimTagB) : false;
    const uint32_t R = p.sliceRounds;
    uint32_t slice = blockIdx.x;
    uint32_t inSlice = 0;
    uint32_t queued = blockIdx.x + gridDim.x < p.slices ? blockIdx.x + gridDim.x : p.slices;  // the slice after this one
    uint32_t sliceParity = 0;
    uint32_t roundParity = 0;
    uint32_t pendingSlice = 0;  // thread 0's claim
    auto rowOf = [&](uint32_t s, uint32_t i) { return (static_cast<uint64_t>(s) * R + i) * p.groups + group; };
    // At the top of every round.
    auto roundBegins = [&]() {
        if (claim && inSlice == 0 && tid == 0) pendingSlice = 2 * gridDim.x + atomicAdd(p.sliceCounter, 1u);
    };
    // The round after this one (before the hand-over below changes queued).
    auto roundAfter = [&](uint32_t& nextSlice, uint32_t& nextIn) {
        if (inSlice + 1 < R) {
            nextSlice = slice;
            nextIn = inSlice + 1;
            return;
        }
        nextIn = 0;
        if (claim) {
            nextSlice = queued;
        } else {
            nextSlice = slice + gridDim.x < p.slices ? slice + gridDim.x : p.slices;
        }
    };
    // Around the round's reduction: at a slice's last round, the claim made at its first becomes the queued slice.
    auto handOverBefore = [&]() {
        if (claim && inSlice + 1 == R) {
            if (tid == 0) claimedSlice[sliceParity] = pendingSlice < p.slices ? pendingSlice : p.slices;
            if (W <= 32) __syncthreads();  // wider groups: the reduction's barrier
        }
    };
    auto handOverAfter = [&]() {
        if (claim && inSlice + 1 == R) {
            queued = claimedSlice[sliceParity];
            sliceParity ^= 1u;
        }
    };

    auto chunkGamma = [&](const float* gamma, uint32_t c, float (&g)[kVecs][VW]) {
#pragma unroll
        for (uint32_t k = 0; k < kVecs; ++k) {
            if (liveAt(c, k)) {
                loadFloats<VW>(gamma + columnOf(c, k), g[k]);
            } else {
#pragma unroll
                for (uint32_t e = 0; e < VW; ++e) g[k][e] = 0.0f;
            }
        }
    };

    // dX, and the partials, for one chunk held in (xs, dys); gamma is loaded here (L1).
    auto finishChunk = [&](uint32_t c, const Pack<T, VW> (&xs)[kVecs], const Pack<T, VW> (&dys)[kVecs],
                           const float* gamma, uint64_t rowStart, float mu, float inv, float meanQ, float meanQZ,
                           bool valid) {
        float g[kVecs][VW];
        chunkGamma(gamma, c, g);
#pragma unroll
        for (uint32_t k = 0; k < kVecs; ++k) {
            if (!(valid && liveAt(c, k))) continue;
            Pack<T, VW> out;
#pragma unroll
            for (uint32_t e = 0; e < VW; ++e) {
                const float d = toF(dys[k].e[e]);
                const float z = (toF(xs[k].e[e]) - mu) * inv;
                const float q = d * g[k][e];
                out.e[e] = fromF<T>(inv * (q - meanQ - z * meanQZ));
                accGamma[(c * kVecs + k) * VW + e] += d * z;
                accBeta[(c * kVecs + k) * VW + e] += d;
            }
            storePack<T, VW>(dx + rowStart + columnOf(c, k), out);
        }
    };

    auto loadChunk = [&](uint32_t c, const T* xFrom, const T* dyFrom, uint64_t rowStart, bool valid, Pack<T, VW> (&xs)[kVecs],
                         Pack<T, VW> (&dys)[kVecs]) {
#pragma unroll
        for (uint32_t k = 0; k < kVecs; ++k) {
            if (valid && liveAt(c, k)) {
                xs[k] = loadPack<T, VW>(xFrom + rowStart + columnOf(c, k));
                dys[k] = loadPack<T, VW>(dyFrom + rowStart + columnOf(c, k));
            } else {
#pragma unroll
                for (uint32_t e = 0; e < VW; ++e) {
                    xs[k].e[e] = fromF<T>(0.0f);
                    dys[k].e[e] = fromF<T>(0.0f);
                }
            }
        }
    };

    auto addSums = [&](uint32_t c, const Pack<T, VW> (&xs)[kVecs], const Pack<T, VW> (&dys)[kVecs], float mu, float inv,
                       float& sumQ, float& sumQZ) {
        float g[kVecs][VW];
        chunkGamma(p.gamma, c, g);
#pragma unroll
        for (uint32_t k = 0; k < kVecs; ++k) {
#pragma unroll
            for (uint32_t e = 0; e < VW; ++e) {
                const float q = toF(dys[k].e[e]) * g[k][e];
                const float z = (toF(xs[k].e[e]) - mu) * inv;
                sumQ += q;
                sumQZ += q * z;
            }
        }
    };

    // After chunk c of a pass: the next chunk's loads wait for a value this chunk computed (the pointers they go
    // through are produced after it), so the compiler cannot issue every chunk's loads together and hold them all in
    // registers.
    auto chunkDone = [&](uint32_t c, float& computed, const T*& xFrom, const T*& dyFrom) {
        if (c + 1 < kChunks) {
            makeOpaqueFloat(computed);
            xFrom = opaquePointer(xFrom);
            dyFrom = opaquePointer(dyFrom);
        }
    };

    // Sum over the row's group: butterfly within the warp, then across the group's warps (W > 32).
    auto rowReduce = [&](float& sumQ, float& sumQZ, uint32_t parity) {
        groupButterfly(sumQ, sumQZ, W < 32 ? W : 32);
        if (W > 32) {
            if (lane == 0) crossWarp[parity][warp] = make_float2(sumQ, sumQZ);
            __syncthreads();
            const float2 v = lane < groupWarps ? crossWarp[parity][firstWarp + lane] : make_float2(0.0f, 0.0f);
            sumQ = v.x;
            sumQZ = v.y;
            groupButterfly(sumQ, sumQZ, 32);
        }
    };

    if constexpr (kSumsGiven) {
        // Strip of a wide row: sums from the row-sums kernel, one pass.
        while (slice < p.slices) {  // never claimed (claim is false here)
            const uint64_t r = rowOf(slice, inSlice);
            const bool valid = r < p.rows;
            const float mu = valid ? p.mean[r] : 0.0f;
            const float inv = valid ? p.invStd[r] : 0.0f;
            const float2 s = valid ? p.rowSums[r] : make_float2(0.0f, 0.0f);
            const uint64_t rowStart = valid ? r * H : 0;
            const T* xFrom = x;
            const T* dyFrom = dy;
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c) {
                Pack<T, VW> xs[kVecs], dys[kVecs];
                loadChunk(c, xFrom, dyFrom, rowStart, valid, xs, dys);
                finishChunk(c, xs, dys, p.gamma, rowStart, mu, inv, s.x * invH, s.y * invH, valid);
                chunkDone(c, accGamma[c * kVecs * VW], xFrom, dyFrom);
            }
            uint32_t nextSlice, nextIn;
            roundAfter(nextSlice, nextIn);
            slice = nextSlice;
            inSlice = nextIn;
        }
    } else if constexpr (kChunks == 1) {
        // The row stays in registers (as its packed elements); the next row's loads are issued before this row's
        // reduction.
        Pack<T, VW> xs[kVecs], dys[kVecs];
        {
            const uint64_t r = rowOf(slice, 0);
            const bool valid = slice < p.slices && r < p.rows;
            loadChunk(0, x, dy, valid ? r * H : 0, valid, xs, dys);
        }
        while (slice < p.slices) {
            roundBegins();
            const uint64_t r = rowOf(slice, inSlice);
            const bool valid = r < p.rows;
            const float mu = valid ? p.mean[r] : 0.0f;
            const float inv = valid ? p.invStd[r] : 0.0f;
            float sumQ = 0.0f, sumQZ = 0.0f;
            addSums(0, xs, dys, mu, inv, sumQ, sumQZ);
            Pack<T, VW> nextXs[kVecs], nextDys[kVecs];
            uint32_t nextSlice, nextIn;
            roundAfter(nextSlice, nextIn);
            {
                const uint64_t rn = rowOf(nextSlice, nextIn);
                const bool validNext = nextSlice < p.slices && rn < p.rows;
                loadChunk(0, x, dy, validNext ? rn * H : 0, validNext, nextXs, nextDys);
            }
            handOverBefore();
            rowReduce(sumQ, sumQZ, roundParity);
            handOverAfter();
            roundParity ^= 1u;
            slice = nextSlice;
            inSlice = nextIn;
#pragma unroll
            for (uint32_t k = 0; k < kVecs; ++k) {
                makeOpaque(xs[k]);
                makeOpaque(dys[k]);
            }
            finishChunk(0, xs, dys, opaquePointer(p.gamma), valid ? r * H : 0, mu, inv, sumQ * invH, sumQZ * invH, valid);
#pragma unroll
            for (uint32_t k = 0; k < kVecs; ++k) {
                xs[k] = nextXs[k];
                dys[k] = nextDys[k];
            }
        }
    } else {
        // Wide row: the sums pass, then the row again for dX. One chunk at a time in both (chunkDone), so a thread
        // holds one chunk's elements beside its partials.
        while (slice < p.slices) {
            roundBegins();
            uint32_t nextSlice, nextIn;
            roundAfter(nextSlice, nextIn);
            const uint64_t r = rowOf(slice, inSlice);
            const bool valid = r < p.rows;
            const float mu = valid ? p.mean[r] : 0.0f;
            const float inv = valid ? p.invStd[r] : 0.0f;
            const uint64_t rowStart = valid ? r * H : 0;
            float sumQ = 0.0f, sumQZ = 0.0f;
            const T* xFrom = x;
            const T* dyFrom = dy;
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c) {
                Pack<T, VW> xs[kVecs], dys[kVecs];
                loadChunk(c, xFrom, dyFrom, rowStart, valid, xs, dys);
                addSums(c, xs, dys, mu, inv, sumQ, sumQZ);
                chunkDone(c, sumQZ, xFrom, dyFrom);
            }
            handOverBefore();
            rowReduce(sumQ, sumQZ, roundParity);
            handOverAfter();
            roundParity ^= 1u;
            const float* gamma = opaquePointer(p.gamma);
            xFrom = opaquePointer(xFrom);
            dyFrom = opaquePointer(dyFrom);
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c) {
                Pack<T, VW> xs[kVecs], dys[kVecs];
                loadChunk(c, xFrom, dyFrom, rowStart, valid, xs, dys);
                finishChunk(c, xs, dys, gamma, rowStart, mu, inv, sumQ * invH, sumQZ * invH, valid);
                chunkDone(c, accGamma[c * kVecs * VW], xFrom, dyFrom);
            }
            slice = nextSlice;
            inSlice = nextIn;
        }
    }

    // The block's partial row. Groups are combined in group order through shared memory first, one of the thread's
    // columns a round (once a block).
    float* __restrict__ outGamma = p.partialGamma + static_cast<uint64_t>(blockIdx.x) * H;
    float* __restrict__ outBeta = p.partialBeta + static_cast<uint64_t>(blockIdx.x) * H;
    if (p.groups > 1) {
#pragma unroll
        for (uint32_t i = 0; i < C; ++i) {
            combineGamma[tid] = accGamma[i];
            combineBeta[tid] = accBeta[i];
            __syncthreads();
            if (group == 0) {
                float a = combineGamma[t];
                float b = combineBeta[t];
                for (uint32_t g = 1; g < p.groups; ++g) {
                    a += combineGamma[g * W + t];
                    b += combineBeta[g * W + t];
                }
                accGamma[i] = a;
                accBeta[i] = b;
            }
            __syncthreads();
        }
    }
    if (group == 0) {
#pragma unroll
        for (uint32_t c = 0; c < kChunks; ++c) {
#pragma unroll
            for (uint32_t k = 0; k < kVecs; ++k) {
                if (!liveAt(c, k)) continue;
                storeFloats<VW>(outGamma + columnOf(c, k), accGamma + (c * kVecs + k) * VW);
                storeFloats<VW>(outBeta + columnOf(c, k), accBeta + (c * kVecs + k) * VW);
            }
        }
    }
}

// Row sums (sum q, sum q z) for wide rows (strips > 1). A block of 256 threads a row, rows grid-strided.
template <typename T, uint32_t VW>
__global__ void __launch_bounds__(kRowSumsThreads)
    packedLayerNormBackwardRowSums(const MainParams p) {
    __shared__ float2 crossWarp[2][kRowSumsThreads / 32];
    const T* __restrict__ x = static_cast<const T*>(p.x);
    const T* __restrict__ dy = static_cast<const T*>(p.dy);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint64_t H = p.hidden;
    const uint64_t vectors = H / VW;
    uint32_t parity = 0;
    for (uint64_t r = blockIdx.x; r < p.rows; r += gridDim.x, parity ^= 1u) {
        const float mu = p.mean[r];
        const float inv = p.invStd[r];
        float sumQ = 0.0f, sumQZ = 0.0f;
        for (uint64_t v = tid; v < vectors; v += kRowSumsThreads) {
            const Pack<T, VW> xs = loadPack<T, VW>(x + r * H + v * VW);
            const Pack<T, VW> dys = loadPack<T, VW>(dy + r * H + v * VW);
            float g[VW];
            loadFloats<VW>(p.gamma + v * VW, g);
#pragma unroll
            for (uint32_t e = 0; e < VW; ++e) {
                const float q = toF(dys.e[e]) * g[e];
                const float z = (toF(xs.e[e]) - mu) * inv;
                sumQ += q;
                sumQZ += q * z;
            }
        }
        groupButterfly(sumQ, sumQZ, 32);
        if (lane == 0) crossWarp[parity][warp] = make_float2(sumQ, sumQZ);
        __syncthreads();
        if (warp == 0) {
            const float2 v = lane < kRowSumsThreads / 32 ? crossWarp[parity][lane] : make_float2(0.0f, 0.0f);
            float a = v.x, b = v.y;
            groupButterfly(a, b, 32);
            if (lane == 0) p.rowSums[r] = make_float2(a, b);
        }
    }
}

// dGamma / dBeta: per column the sum of the partial rows, in a fixed order. A warp covers kCols columns for 32 / kCols
// row classes (lane = class in the warp x kCols + column), so a block of 16 warps has 16 x 32 / kCols classes and
// partial row r is in class r mod classes. A lane adds its class's rows in row order, with the loads of 16 rows issued
// together (one round of latency up to 16 x classes partial rows); then one lane a column adds the class sums in class
// order. kCols 8: 64 classes and hidden / 8 blocks (narrow rows: more SMs, a quarter of the bytes each); 16: 32
// classes; 32: 16 classes and hidden / 32 blocks. The launcher takes the fewest columns whose blocks are at most one
// an SM (1646: 8 columns 0.4-0.6 us faster than 32 up to hidden 1024, 1.8 us slower at 256 blocks on 170 SMs).
// kRows rows of one column of both partial arrays, a stride apart, added in row order; the addresses move on past them.
// Every row is there (no liveness test a load) and an address is the one before plus the stride, kept that way by
// making each opaque. 1651's loop tested each of a step's 16 rows and the compiler put a load's whole address under
// its test: the thread id read again, the constants loaded again and a 64-bit multiply, 14 instructions a load -- 530
// a step, most of them for rows that were not there (4 to 11 of the 16 at 256 to 680 partial rows, 8 columns a block).
// Here a row is 6 (two loads, two adds, two address adds).
template <uint32_t kRows>
__device__ __forceinline__ void addPartialRows(uintptr_t& g, uintptr_t& e, uint64_t strideBytes, float& a, float& b) {
    float ga[kRows], be[kRows];
#pragma unroll
    for (uint32_t i = 0; i < kRows; ++i) {
        ga[i] = *reinterpret_cast<const float*>(g);
        be[i] = *reinterpret_cast<const float*>(e);
        g = opaquePointer(g + strideBytes);
        e = opaquePointer(e + strideBytes);
    }
#pragma unroll
    for (uint32_t i = 0; i < kRows; ++i) {
        a += ga[i];
        b += be[i];
    }
}

template <uint32_t kCols>
__global__ void __launch_bounds__(kFinalizeThreads)
    packedLayerNormBackwardFinalize(const float* partialGamma, const float* partialBeta, float* dGamma, float* dBeta,
                                    uint32_t partials, uint64_t hidden, uint32_t* claimState) {
    constexpr uint32_t kPerWarp = 32 / kCols;
    constexpr uint32_t kClasses = (kFinalizeThreads / 32) * kPerWarp;
    __shared__ float sumsGamma[kClasses][kCols];
    __shared__ float sumsBeta[kClasses][kCols];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = lane % kCols;
    const uint32_t cls = (threadIdx.x >> 5) * kPerWarp + lane / kCols;
    const uint64_t column = static_cast<uint64_t>(blockIdx.x) * kCols + col;
    float a = 0.0f, b = 0.0f;
    if (column < hidden && cls < partials) {
        // This lane's rows: cls, cls + kClasses, ... in that order, the most at once first.
        uint32_t rows = (partials - cls + kClasses - 1) / kClasses;
        const uint64_t strideBytes = static_cast<uint64_t>(kClasses) * hidden * sizeof(float);
        uintptr_t g = reinterpret_cast<uintptr_t>(partialGamma + static_cast<uint64_t>(cls) * hidden + column);
        uintptr_t e = reinterpret_cast<uintptr_t>(partialBeta + static_cast<uint64_t>(cls) * hidden + column);
        for (; rows >= kFinalizeRowsAtOnce; rows -= kFinalizeRowsAtOnce) addPartialRows<kFinalizeRowsAtOnce>(g, e, strideBytes, a, b);
        if (rows >= 8) {
            addPartialRows<8>(g, e, strideBytes, a, b);
            rows -= 8;
        }
        switch (rows) {  // one piece: its loads are in flight together
            case 1: addPartialRows<1>(g, e, strideBytes, a, b); break;
            case 2: addPartialRows<2>(g, e, strideBytes, a, b); break;
            case 3: addPartialRows<3>(g, e, strideBytes, a, b); break;
            case 4: addPartialRows<4>(g, e, strideBytes, a, b); break;
            case 5: addPartialRows<5>(g, e, strideBytes, a, b); break;
            case 6: addPartialRows<6>(g, e, strideBytes, a, b); break;
            case 7: addPartialRows<7>(g, e, strideBytes, a, b); break;
            default: break;
        }
    }
    sumsGamma[cls][col] = a;
    sumsBeta[cls][col] = b;
    __syncthreads();
    if (cls == 0 && column < hidden) {
        float sa = sumsGamma[0][col], sb = sumsBeta[0][col];
#pragma unroll
        for (uint32_t c = 1; c < kClasses; ++c) {
            sa += sumsGamma[c][col];
            sb += sumsBeta[c][col];
        }
        dGamma[column] = sa;
        dBeta[column] = sb;
    }
    // The main kernel is done with the counter (stream order): ready for the next launch. Last, so the stores do not sit
    // in front of the partial rows' loads (1650 stored first and the kernel dropped from 104 registers to 40).
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        claimState[0] = 0;
        claimState[1] = kClaimTagA;
        claimState[2] = kClaimTagB;
    }
}

}  // namespace PackedLayerNormBackwardDetail
}  // namespace ThorImplementation

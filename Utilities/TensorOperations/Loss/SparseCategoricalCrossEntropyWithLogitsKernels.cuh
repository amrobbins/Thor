#pragma once

// Device code and layout arithmetic of the sparse categorical cross-entropy with logits
// (SparseCategoricalCrossEntropyWithLogitsLoss.cu includes this; nothing else in the library does). Kept apart so the
// kernel can also be compiled for a host emulation.
//
// Per row r of logits [rows, C] with label y:
//   M = max_c z_c, S = sum_c exp(z_c - M)
//   loss_r = (log S + M - z_y) lossScale
//   gradient_c = (exp(z_c - M) / S - [c == y]) gradientScale
// A row whose label is the ignore index, is masked off or is not a class gets loss 0 and a gradient row of zeros,
// without its logits being read. Rows from the active count on are neither read nor written.
//
// A group of W threads processes one row at a time; a block holds `groups` rows at a time and takes the rounds
// b, b + grid, b + 2 grid, ... (round q: rows q groups .. + groups), so which block computes a row never changes and
// every reduction has a fixed order: the same bits run to run for one launch shape.
//
// A row is its whole 16-byte vectors (wherever the row starts and ends in memory) plus fewer than one vector of
// elements before and after them, which thread 0 of the group handles one element at a time. Thread t owns the vectors
// t, t + W, t + 2 W, ..., so a warp's loads are contiguous.
//   kSingle (rows of at most W kVecs vectors): the row is loaded once and stays in registers: max over the group, then
//     exp(z - M) and its sum over the group, then the gradient from the same registers. One exp an element.
//   otherwise (any row): pass 1 keeps a running (m, s) a thread (s = sum of exp(z - m) over what it has seen: when a
//     step raises m, s is rescaled by exp(m_old - m_new)), kVecs vectors a step; the group's (M, S) is combined from the
//     threads' pairs; pass 2 reads the row again (from L1 / L2 when the rows in flight fit there) for the gradient. Two
//     exps an element.
//   Without a gradient both stop after the row's sum (the logits read once).
// Reductions over a group: within the warp by xor butterfly (every lane ends with the same bits); for W > 32 the warps'
// results go through shared memory (slots alternate by round) and are combined by butterfly again in every warp.
//
// The label's logit is read again after the reductions: by the thread that stored the label's gradient vector (which
// then stores that element once more with the -1), and by thread 0 for the loss. Keeping it in the registers of the
// thread that first read it, with the -1 folded into the stored vector, measured no faster in training (within 0.5%)
// and 3-7% slower for the loss alone at 256 classes. Requesting a row's logits before its label is known
// measured no faster either and read every skipped row for nothing.
//
// kProbabilities (a kernel of its own for each form, chosen when the launch is given a probabilities tensor): the
// row's softmax, exp(z - M) / S, is stored as well, for every row before the active count whatever its label: a row
// whose label skips it is then read like any other (its loss and gradient stay 0). The single-pass kernel stores it
// from the registers the gradient is stored from; the two-pass kernel in its second pass, which then also runs without
// a gradient. Without kProbabilities none of that code exists: those kernels are the ones measured without it.
// Every element's probability is exp(z - M) x (1 / S), the edges' too, as in the dense-label kernel: launches of the
// two kernels with the same layout store the same bits. softmaxOfLogitsRows (launchSoftmaxOfLogits) is the
// kProbabilities body without labels (kLabeled false): no label read, no loss, no gradient, the same probabilities.
//
// Non-finite logits take no path of their own. -inf adds exp(-inf) = 0. A NaN logit makes the row's sum NaN, a +inf
// logit does too (inf - inf at that element), and a row with no finite logit has sum 0: in each case the row's loss
// and its whole gradient row come out NaN by the same arithmetic as any other row.

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "Utilities/Common/LowPrecisionFloat.h"
#include <math_constants.h>
#define THOR_SCE_INF CUDART_INF_F
#else
#define THOR_SCE_INF INFINITY
#endif

namespace ThorImplementation {
namespace SparseCrossEntropyDetail {

inline constexpr uint32_t kSingleBound = 512;  // a single-pass block's most threads (up to 128 registers a thread)
inline constexpr uint32_t kMultiBound = 1024;  // a two-pass block's most threads
inline constexpr uint32_t kBlockThreadTarget = 256;
inline constexpr uint32_t kCappedMinBlocks = 3;  // sparseCrossEntropyRowsCapped's minimum of 512-thread blocks an SM

enum MaskKind : uint8_t { kMaskNone = 0, kMaskByte = 1, kMaskHalf = 2, kMaskFloat = 3 };

// ---------------------------------------------------------------------------------------------------------------------
// Host-side layout (pure arithmetic, shared with the emulation).

struct Layout {
    bool single = false;         // the row stays in registers
    uint32_t vecs = 1;           // kVecs
    uint32_t threadsPerRow = 0;  // W
    uint32_t groups = 1;         // rows a block holds at a time
    uint32_t blockThreads = 0;   // groups x W
    uint32_t bound = 0;          // the kernel's launch bound
};

inline uint32_t pow2Ceil(uint32_t v) {
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

// Threads for `need` vectors a kVecs-vector thread: a power of two up to a warp, whole warps beyond.
inline uint32_t groupWidthFor(uint64_t need) {
    return need <= 32 ? pow2Ceil(static_cast<uint32_t>(need)) : static_cast<uint32_t>((need + 31) / 32 * 32);
}

// The layout for rows of `classes` elements of elementBytes. Tuning overrides: vecs (0: chosen here; single pass 1, 2, 4;
// FP8 1, 2),
// maxThreadsPerRow (0: the kernels' own limits; a power of two up to 32 or a multiple of 32), blockThreadTarget (0: 256;
// a multiple of 32), twoPass (the two-pass kernel where the single-pass one would run). A single-pass row takes up to
// 512 threads.
inline Layout layoutFor(uint32_t elementBytes,
                        uint64_t classes,
                        uint32_t vecs,  // a two-pass row always reads two a step (FP8 one): the caller refuses any other request
                        uint32_t maxThreadsPerRow,
                        uint32_t blockThreadTarget,
                        bool twoPass) {
    const uint32_t vecWidth = 16 / elementBytes;
    const uint64_t vectors = (classes + vecWidth - 1) / vecWidth;
    const uint32_t target = blockThreadTarget != 0 ? blockThreadTarget : kBlockThreadTarget;
    // FP8 (16 elements a vector): single pass 1 or 2 vectors a thread, two-pass 1 a step: the elements a thread holds
    // are the 16-bit kernels' (1, 2, 4 vectors; 2 a step), and so are the rows each form takes.
    const uint32_t mostVecs = elementBytes == 1 ? 2u : 4u;
    Layout l;
    if (!twoPass) {
        auto needOf = [&](uint32_t v) { return (vectors + v - 1) / v; };
        const uint32_t limit = maxThreadsPerRow != 0 && maxThreadsPerRow < kSingleBound ? maxThreadsPerRow : kSingleBound;
        uint32_t chosen = 0;
        if (vecs != 0) {
            if (vecs <= mostVecs && needOf(vecs) <= limit) chosen = vecs;
        } else {
            // A row within a warp if four vectors a thread reach (no barrier); else up to 256 threads with one or two
            // vectors a thread; else four vectors a thread.
            for (const uint32_t v : {1u, 2u, 4u}) {
                if (chosen == 0 && v <= mostVecs && needOf(v) <= 32 && needOf(v) <= limit) chosen = v;
            }
            for (const uint32_t v : {1u, 2u}) {
                if (chosen == 0 && needOf(v) <= kBlockThreadTarget && needOf(v) <= limit) chosen = v;
            }
            if (chosen == 0 && needOf(mostVecs) <= limit) chosen = mostVecs;
        }
        if (chosen != 0) {
            l.single = true;
            l.vecs = chosen;
            l.threadsPerRow = groupWidthFor(needOf(chosen));
            l.bound = kSingleBound;
        }
    }
    if (!l.single) {
        l.vecs = elementBytes == 1 ? 1u : 2u;
        const uint32_t cap = maxThreadsPerRow != 0 && maxThreadsPerRow < kMultiBound ? maxThreadsPerRow : kMultiBound;
        const uint64_t need = (vectors + l.vecs - 1) / l.vecs;
        l.threadsPerRow = need <= cap ? groupWidthFor(need) : cap;
        l.bound = kMultiBound;
    }
    const uint32_t blockTarget = target < l.bound ? target : l.bound;
    l.groups = blockTarget / l.threadsPerRow > 0 ? blockTarget / l.threadsPerRow : 1;
    l.blockThreads = l.groups * l.threadsPerRow;
    return l;
}

// The launch's own most threads a row (0: layoutFor's choice) for rows that are not a whole number of vectors, from a lane
// sweep (RTX 5090; 2048, 16384 and 65536 rows; FP16 and FP32). layoutFor gives such a row a lane a vector;
// fewer lanes holding more of it measured faster:
//   where the launch stores (a gradient or the probabilities), rows of up to 40 vectors: two vectors a lane (single
//     pass). Sparse FP16 65536 rows of 20 / 50 / 100 / 255 classes training 6.43 / 14.57 / 16.98 / 43.44 us against 7.48
//     / 16.25 / 21.70 / 50.10, softmax 5.16 / 12.68 / 16.69 / 43.13 against 5.74 / 13.21 / 17.03 / 42.08; FP32 x 10
//     training 4.79 against 6.17. Dense labels the same (FP16 65536 x 20 training 6.42 against 7.28, FP32 x 10 5.83
//     against 6.59). The worst case 2.5% slower (that softmax at 255 classes), the median the same.
//   the loss alone, sparse labels only, rows of 5 to 40 vectors: a lane every 8 vectors (the two-pass kernel, which then
//     reads once, two vectors a step): FP16 65536 x 50 / 100 / 255 6.3 / 10.2 / 23.3 against 9.6 / 13.7 / 29.5. With
//     dense labels it was slower (FP16 65536 x 100 21.5 against 17.6).
// Except 16-bit two-vector rows a multiple of 8 bytes (FP16 / BF16 x 12), which keep a lane a vector: one lane slowed
// FP16 65536 x 12 (1716 against 1720: sparse softmax 4.30 us against 4.14, dense with the probabilities 5.24 against
// 4.87, dense training 5.07 against 4.87); other two-vector rows gained from it (dense FP16 x 10 training 7.97 against
// 8.35), FP32 x 6 too (sparse training 3.98 against 4.20 with two lanes, the rest level).
// The launches that store the probabilities (sparse, dense, softmax alone) take the same lanes, so they keep storing the
// same bits. Only where the rows leave the GPU at least kNarrowRowFillThreads threads (16384 rows of 20 FP16 classes
// with one lane a row: training 3.7 us against 3.1).
inline constexpr uint64_t kNarrowRowFillThreads = 32768;
inline constexpr uint64_t kNarrowRowMostVectors = 40;

inline uint32_t narrowRowWidthFor(uint32_t elementBytes, uint64_t classes, uint64_t rows, bool stores, bool streamTheLossAlone) {
    if ((classes * elementBytes) % 16 == 0) return 0;
    const uint32_t vecWidth = 16 / elementBytes;
    const uint64_t vectors = (classes + vecWidth - 1) / vecWidth;
    if (vectors > kNarrowRowMostVectors) return 0;
    uint32_t width = 0;
    if (stores) {
        if (elementBytes == 2 && vectors == 2 && (classes * elementBytes) % 8 == 0) return 0;
        width = pow2Ceil(static_cast<uint32_t>((vectors + 1) / 2));
    } else if (streamTheLossAlone && vectors >= 5) {
        width = pow2Ceil(static_cast<uint32_t>((vectors + 7) / 8));
    }
    if (width == 0 || rows * width < kNarrowRowFillThreads) return 0;
    return width;
}

#if defined(__CUDACC__)
#define THOR_SCE_HOST_DEVICE __host__ __device__
#else
#define THOR_SCE_HOST_DEVICE
#endif

// A row's elements before its first whole 16-byte vector, its whole vectors, and its elements after them.
struct RowShape {
    uint32_t head;
    uint32_t bodyVectors;
    uint32_t tail;
};

// baseElement: the logits pointer's offset from a 16-byte boundary in elements; first: the row's first element.
THOR_SCE_HOST_DEVICE inline RowShape rowShapeFor(uint32_t baseElement, uint64_t first, uint32_t classes, uint32_t vecWidth) {
    const uint32_t misaligned = static_cast<uint32_t>((first + baseElement) & (vecWidth - 1));
    RowShape s;
    s.head = (vecWidth - misaligned) & (vecWidth - 1);
    if (s.head > classes) s.head = classes;
    s.bodyVectors = (classes - s.head) / vecWidth;
    s.tail = classes - s.head - s.bodyVectors * vecWidth;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device code.

struct RowsParams {
    const void* logits;
    void* gradient;          // null: the loss alone
    const void* labels;
    const void* mask;        // null with kMaskNone
    float* loss;
    const void* activeRows;  // device scalar; null: every row
    uint64_t rows;
    uint32_t classes;
    uint32_t ignoreIndex;
    float gradientScale;
    float lossScale;
    uint32_t threadsPerRow;
    uint32_t groups;
    uint8_t labelBytes;  // 1, 2, 4
    uint8_t maskKind;
    uint8_t hasIgnoreIndex;
    uint8_t activeRowsIs64;
    void* probabilities;  // kProbabilities kernels: [rows, classes] of ProbabilityOf (the logits' type; FP16 for FP8)
    // Label smoothing epsilon (0: none) and the targets it gives: labelOn at the label, (1 - epsilon) + epsilon / C;
    // labelOff elsewhere, epsilon / C. Read by the kSmooth kernels only.
    float labelSmoothing;
    float labelOn;
    float labelOff;
};

template <typename T>
__device__ __forceinline__ float toF(T v) {
    return static_cast<float>(v);
}
#if defined(__CUDACC__)
template <>
__device__ __forceinline__ float toF<__half>(__half v) {
    return __half2float(v);
}
template <>
__device__ __forceinline__ float toF<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
#endif

// The elements of a 16-byte vector (the same reinterpretation as the packed LayerNorm backward kernel's loadPack / storePack).
template <typename T>
struct Pack {
    T e[16 / sizeof(T)];
};
template <typename T>
__device__ __forceinline__ Pack<T> unpack(const uint4& u) {
    return *reinterpret_cast<const Pack<T>*>(&u);
}
template <typename T>
__device__ __forceinline__ uint4 packed(const Pack<T>& v) {
    return *reinterpret_cast<const uint4*>(&v);
}

// FP8 logits (E4M3, E5M2): 16 elements a 16-byte vector, read as floats by floatsOf (eight paired conversions to FP16,
// exact), the gradient written in the logits' type (rounded once, satfinite, two elements a conversion) and the
// probabilities in FP16 (ProbabilityOf): a softmax in FP8 would keep 2 or 3 bits of a probability.
template <typename T>
inline constexpr bool kIsFp8 = std::is_same_v<T, __nv_fp8_e4m3> || std::is_same_v<T, __nv_fp8_e5m2>;

// The type the kernels store the probabilities in: the logits' type, FP16 for FP8 logits.
template <typename T>
struct ProbabilityType {
    using type = T;
};
template <>
struct ProbabilityType<__nv_fp8_e4m3> {
    using type = __half;
};
template <>
struct ProbabilityType<__nv_fp8_e5m2> {
    using type = __half;
};
template <typename T>
using ProbabilityOf = typename ProbabilityType<T>::type;

// A vector of -inf elements: what a thread holds for a vector past the row's end (FP8: any bits, floatsOf makes it
// -inf; E4M3 has no -inf).
template <typename T>
__device__ __forceinline__ uint4 negativeInfinityVector() {
    const uint32_t word = sizeof(T) == 4 ? 0xFF800000u : (std::is_same_v<T, __half> ? 0xFC00FC00u : (sizeof(T) == 1 ? 0u : 0xFF80FF80u));
    uint4 v;
    v.x = word;
    v.y = word;
    v.z = word;
    v.w = word;
    return v;
}

// Loads and stores of a 16-byte vector: `Cached` for a vector that is read again, `Last` for its last read.
__device__ __forceinline__ uint4 loadCached(const uint4* p) { return *p; }
__device__ __forceinline__ uint4 loadLast(const uint4* p) { return __ldcs(p); }
__device__ __forceinline__ void storeVector(uint4* p, const uint4& v) { __stcg(p, v); }

// An FP8 logit vector's 16 elements as floats. inRow false (a vector past the row's end): -inf at every element (the
// 16-bit and FP32 kernels hold negativeInfinityVector<T>() for such a vector; E4M3 has no -inf).
template <typename T>
__device__ __forceinline__ void floatsOf(const uint4& u, bool inRow, float* z) {
    static_assert(kIsFp8<T>, "FP8 logits");
    constexpr __nv_fp8_interpretation_t kind = std::is_same_v<T, __nv_fp8_e4m3> ? __NV_E4M3 : __NV_E5M2;
    const uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            // Bytes 2h, 2h + 1 of the word: elements 4i + 2h (the low byte, .x) and 4i + 2h + 1.
            const __half2 pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(words[i] >> (16 * h)), kind));
            const float2 f = __half22float2(pair);
            z[4 * i + 2 * h] = inRow ? f.x : -THOR_SCE_INF;
            z[4 * i + 2 * h + 1] = inRow ? f.y : -THOR_SCE_INF;
        }
    }
}

// A logit vector of the row (one past its end is never read through this), its elements read as floats by at(e): the
// 16-bit and FP32 kernels convert each element where it is used, as they did before FP8 had kernels; FP8 converts the
// vector at once (floatsOf).
template <typename T>
struct LogitVector {
    Pack<T> x;
    __device__ __forceinline__ explicit LogitVector(const uint4& u) : x(unpack<T>(u)) {}
    __device__ __forceinline__ float at(uint32_t e) const { return toF(x.e[e]); }
};
template <typename F>
struct Fp8LogitVector {
    float z[16];
    __device__ __forceinline__ explicit Fp8LogitVector(const uint4& u) { floatsOf<F>(u, true, z); }
    __device__ __forceinline__ float at(uint32_t e) const { return z[e]; }
};
template <>
struct LogitVector<__nv_fp8_e4m3> : Fp8LogitVector<__nv_fp8_e4m3> {
    using Fp8LogitVector::Fp8LogitVector;
};
template <>
struct LogitVector<__nv_fp8_e5m2> : Fp8LogitVector<__nv_fp8_e5m2> {
    using Fp8LogitVector::Fp8LogitVector;
};

// One logit vector's N elements of an output of type S (the gradient: the logits' type; the probabilities:
// ProbabilityOf), set as floats and rounded by castToStorage, stored as N x sizeof(S) / 16 whole vectors at vector j of
// the row's body (in vectors of the logits). FP8 rounds four at a time, to the same bits.
template <typename S, uint32_t N>
struct Out {
    S e[N];
    __device__ __forceinline__ void set(uint32_t i, float v) { e[i] = ThorLowPrecision::castToStorage<S>(v); }
    __device__ __forceinline__ void store(uint4* body, uint32_t j) const {
        constexpr uint32_t kQuads = N * sizeof(S) / 16;
        static_assert(kQuads * 16 == N * sizeof(S), "whole vectors");
        const uint4* const quads = reinterpret_cast<const uint4*>(e);
#pragma unroll
        for (uint32_t q = 0; q < kQuads; ++q) storeVector(body + j * kQuads + q, quads[q]);
    }
};

template <typename F, uint32_t N>
struct Fp8Out {
    float f[N];
    __device__ __forceinline__ void set(uint32_t i, float v) { f[i] = v; }
    __device__ __forceinline__ void store(uint4* body, uint32_t j) const {
        static_assert(N == 16, "one vector");
        uint32_t words[4];
#pragma unroll
        for (uint32_t w = 0; w < 4; ++w) {
            if constexpr (std::is_same_v<F, __nv_fp8_e4m3>) words[w] = thor::rounding::toE4m3x4(f[4 * w], f[4 * w + 1], f[4 * w + 2], f[4 * w + 3]).__x;
            else words[w] = thor::rounding::toE5m2x4(f[4 * w], f[4 * w + 1], f[4 * w + 2], f[4 * w + 3]).__x;
        }
        uint4 v;
        v.x = words[0];
        v.y = words[1];
        v.z = words[2];
        v.w = words[3];
        storeVector(body + j, v);
    }
};
template <uint32_t N>
struct Out<__nv_fp8_e4m3, N> : Fp8Out<__nv_fp8_e4m3, N> {};
template <uint32_t N>
struct Out<__nv_fp8_e5m2, N> : Fp8Out<__nv_fp8_e5m2, N> {};

__device__ __forceinline__ float butterflyMax(float v, uint32_t width) {
    for (uint32_t offset = width >> 1; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}
__device__ __forceinline__ float butterflySum(float v, uint32_t width) {
    for (uint32_t offset = width >> 1; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ uint32_t readLabel(const void* labels, uint64_t row, uint32_t bytes) {
    if (bytes == 4) return static_cast<const uint32_t*>(labels)[row];
    if (bytes == 2) return static_cast<const uint16_t*>(labels)[row];
    return static_cast<const uint8_t*>(labels)[row];
}

__device__ __forceinline__ bool maskKeeps(const void* mask, uint64_t row, uint32_t kind) {
    if (kind == kMaskNone) return true;
    if (kind == kMaskByte) return static_cast<const uint8_t*>(mask)[row] != 0;
    if (kind == kMaskHalf) return toF(static_cast<const __half*>(mask)[row]) > 0.5f;
    return static_cast<const float*>(mask)[row] > 0.5f;
}

__device__ __forceinline__ void storeLoss(float* loss, uint64_t row, float value) { loss[row] = value; }

// The kernels' body, forced inline into the __global__ functions below. kLabeled false: softmax alone (no labels read,
// no loss, no gradient; kProbabilities), the probabilities stored by the same statements as the loss kernels'.
// kSmooth: label smoothing (a launch with epsilon > 0). The kernels without it compile to the code they had before it
// existed: as a run-time switch its values took registers even at epsilon 0 (1698: the capped FP32 kernel's stack 8 ->
// 24 bytes, its loss-only launches 9-19% slower, 16-bit short rows 2-6%).
template <typename T, uint32_t kVecs, bool kSingle, uint32_t kBound, bool kProbabilities, bool kLabeled = true, bool kSmooth = false>
__device__ __forceinline__ void sparseCrossEntropyRowsBody(const RowsParams p) {
    constexpr uint32_t VW = 16 / sizeof(T);
    using P = ProbabilityOf<T>;
    static_assert(kBound <= 1024, "the exchange slots hold 32 warps");
    static_assert(kLabeled || kProbabilities, "the label-less kernel stores the probabilities");
    static_assert(kLabeled || !kSmooth, "label smoothing needs labels");
    // A group's warps' maxima and sums, [round parity][warp of the block]: a warp may still read one round's slots while
    // another writes the next round's.
    __shared__ float exchangeMax[2][32];
    __shared__ float exchangeSum[2][32];
    __shared__ float exchangeShifted[2][kSmooth ? 32 : 1];  // label smoothing: the warps' sums of z - shift
    __shared__ float exchangeCount[2][kSmooth ? 32 : 1];    // two-pass label smoothing: the warps' counts of elements

    const T* const logits = static_cast<const T*>(p.logits);
    T* const gradient = static_cast<T*>(p.gradient);
    const bool writeGradient = kLabeled && gradient != nullptr;
    // Label smoothing: the row's sum of z - shift is reduced beside its max and sum, and the gradient's target is
    // labelOn at the label and labelOff elsewhere (without it: 1 and 0, and the body stores exp x factor, as before).
    constexpr bool smooth = kLabeled && kSmooth;
    const float targetOn = smooth ? p.labelOn : 1.0f;
    const float targetOff = smooth ? p.labelOff : 0.0f;
    const float gradientOffset = smooth ? p.gradientScale * p.labelOff : 0.0f;
    auto bodyGradient = [&](float exponential, float factor) {
        if constexpr (smooth) return fmaf(exponential, factor, -gradientOffset);
        else return exponential * factor;
    };
    const uint32_t W = p.threadsPerRow;
    const uint32_t tid = threadIdx.x;
    const uint32_t group = tid / W;
    const uint32_t t = tid - group * W;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t width = W < 32u ? W : 32u;       // the group's lanes within a warp
    const uint32_t groupWarps = W >> 5;             // warps of a group wider than a warp
    const uint32_t firstWarp = group * groupWarps;  // the group's first warp in the block (W > 32)
    const uint32_t C = p.classes;
    const uint32_t baseElement = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(logits) / sizeof(T)) & (VW - 1));

    uint64_t rows = p.rows;
    if (p.activeRows != nullptr) {
        const uint64_t active = p.activeRowsIs64 != 0 ? *static_cast<const uint64_t*>(p.activeRows)
                                                      : static_cast<uint64_t>(*static_cast<const uint32_t*>(p.activeRows));
        if (active < rows) rows = active;
    }
    const uint64_t rounds = (rows + p.groups - 1) / p.groups;

    uint32_t parity = 0;
    for (uint64_t round = blockIdx.x; round < rounds; round += gridDim.x, parity ^= 1u) {
        const uint64_t row = round * p.groups + group;
        const bool live = row < rows;
        bool valid = false;
        uint32_t label = 0;
        uint64_t first = 0;
        RowShape shape;
        shape.head = 0;
        shape.bodyVectors = 0;
        shape.tail = 0;
        if (live) {
            if constexpr (kLabeled) {
                label = readLabel(p.labels, row, p.labelBytes);
                valid = label < C && !(p.hasIgnoreIndex != 0 && label == p.ignoreIndex) && maskKeeps(p.mask, row, p.maskKind);
            }
            first = row * C;
            shape = rowShapeFor(baseElement, first, C, VW);
        }
        // The rows the reductions run over: with the probabilities, every row before the active count.
        const bool reduce = kProbabilities ? live : valid;
        // Whether the row is read a second time (pass 2).
        const bool reread = kProbabilities ? true : writeGradient;
        const T* const rowLogits = logits + first;
        const uint4* const body = reinterpret_cast<const uint4*>(rowLogits + shape.head);
        const uint32_t bodyVectors = shape.bodyVectors;
        // Thread 0's elements outside the whole vectors: edge q is element edgeAt(q) of the row.
        const uint32_t edges = shape.head + shape.tail;
        const uint32_t tailShift = bodyVectors * VW;
        auto edgeAt = [&](uint32_t q) { return q < shape.head ? q : q + tailShift; };

        float M;
        float S;
        float Z = 0.0f;  // label smoothing: sum of z - max(M, -FLT_MAX) over the row
        float held[kSingle ? kVecs * VW : 1];  // kSingle: the thread's logits, then their exp(z - M)
        (void)held;
        if constexpr (kSingle) {
            // The row into registers; its max over the group; exp(z - M) and its sum over the group.
            uint4 v[kVecs];
            float m = -THOR_SCE_INF;
            if (reduce) {
#pragma unroll
                for (uint32_t k = 0; k < kVecs; ++k) {
                    const uint32_t j = k * W + t;
                    v[k] = negativeInfinityVector<T>();
                    if (j < bodyVectors) v[k] = loadLast(body + j);
                }
#pragma unroll
                for (uint32_t k = 0; k < kVecs; ++k) {
                    if constexpr (kIsFp8<T>) {
                        floatsOf<T>(v[k], k * W + t < bodyVectors, held + k * VW);
#pragma unroll
                        for (uint32_t e = 0; e < VW; ++e) m = fmaxf(m, held[k * VW + e]);
                    } else {
                        const Pack<T> x = unpack<T>(v[k]);
#pragma unroll
                        for (uint32_t e = 0; e < VW; ++e) {
                            held[k * VW + e] = toF(x.e[e]);
                            m = fmaxf(m, held[k * VW + e]);
                        }
                    }
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) m = fmaxf(m, toF(rowLogits[edgeAt(q)]));
                }
            }
            m = butterflyMax(m, width);
            if (W > 32u) {
                if (lane == 0) exchangeMax[parity][warp] = m;
                __syncthreads();
                m = butterflyMax(lane < groupWarps ? exchangeMax[parity][firstWarp + lane] : -THOR_SCE_INF, 32u);
            }
            M = m;
            const float shift = fmaxf(M, -FLT_MAX);
            float s = 0.0f;
            float shifted = 0.0f;  // label smoothing: sum of z - shift over the thread's elements
            if (reduce) {
#pragma unroll
                for (uint32_t k = 0; k < kVecs; ++k) {
                    const bool inRow = k * W + t < bodyVectors;  // not a vector past the row's end (held as -inf)
#pragma unroll
                    for (uint32_t e = 0; e < VW; ++e) {
                        const float delta = held[k * VW + e] - shift;
                        const float x = expf(delta);
                        held[k * VW + e] = x;
                        s += x;
                        if (smooth && inRow) shifted += delta;
                    }
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const float delta = toF(rowLogits[edgeAt(q)]) - shift;
                        s += expf(delta);
                        if (smooth) shifted += delta;
                    }
                }
            }
            s = butterflySum(s, width);
            if (smooth) shifted = butterflySum(shifted, width);
            if (W > 32u) {
                if (lane == 0) {
                    exchangeSum[parity][warp] = s;
                    if (smooth) exchangeShifted[parity][warp] = shifted;
                }
                __syncthreads();
                s = butterflySum(lane < groupWarps ? exchangeSum[parity][firstWarp + lane] : 0.0f, 32u);
                if (smooth) shifted = butterflySum(lane < groupWarps ? exchangeShifted[parity][firstWarp + lane] : 0.0f, 32u);
            }
            S = s;
            Z = shifted;
        } else {
            // Pass 1: the thread's running (m, s) over its vectors, kVecs a step; then the group's (M, S). With label
            // smoothing also the sum of z - max(m, -FLT_MAX) and the count of elements it is over (moved with the max).
            float m = -THOR_SCE_INF;
            float s = 0.0f;
            float shifted = 0.0f;
            float count = 0.0f;
            if (reduce) {
                for (uint32_t j0 = t; j0 < bodyVectors; j0 += W * kVecs) {
                    uint4 v[kVecs];
#pragma unroll
                    for (uint32_t k = 0; k < kVecs; ++k) {
                        const uint32_t j = j0 + k * W;
                        v[k] = negativeInfinityVector<T>();
                        if (j < bodyVectors) v[k] = reread ? loadCached(body + j) : loadLast(body + j);
                    }
                    float z[kVecs * VW];
                    float stepMax = -THOR_SCE_INF;
#pragma unroll
                    for (uint32_t k = 0; k < kVecs; ++k) {
                        if constexpr (kIsFp8<T>) {
                            floatsOf<T>(v[k], j0 + k * W < bodyVectors, z + k * VW);
#pragma unroll
                            for (uint32_t e = 0; e < VW; ++e) stepMax = fmaxf(stepMax, z[k * VW + e]);
                        } else {
                            const Pack<T> x = unpack<T>(v[k]);
#pragma unroll
                            for (uint32_t e = 0; e < VW; ++e) {
                                z[k * VW + e] = toF(x.e[e]);
                                stepMax = fmaxf(stepMax, z[k * VW + e]);
                            }
                        }
                    }
                    const float raised = fmaxf(m, stepMax);
                    const float shift = fmaxf(raised, -FLT_MAX);
                    s *= expf(m - shift);
#pragma unroll
                    for (uint32_t i = 0; i < kVecs * VW; ++i) s += expf(z[i] - shift);
                    if (smooth) {
                        shifted -= (shift - fmaxf(m, -FLT_MAX)) * count;
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            if (j0 + k * W < bodyVectors) {
#pragma unroll
                                for (uint32_t e = 0; e < VW; ++e) shifted += z[k * VW + e] - shift;
                                count += static_cast<float>(VW);
                            }
                        }
                    }
                    m = raised;
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const float z = toF(rowLogits[edgeAt(q)]);
                        const float raised = fmaxf(m, z);
                        const float shift = fmaxf(raised, -FLT_MAX);
                        s = s * expf(m - shift) + expf(z - shift);
                        if (smooth) {
                            shifted += -(shift - fmaxf(m, -FLT_MAX)) * count + (z - shift);
                            count += 1.0f;
                        }
                        m = raised;
                    }
                }
            }
            M = butterflyMax(m, width);
            S = butterflySum(s * expf(m - fmaxf(M, -FLT_MAX)), width);
            if (smooth) {
                // Each thread's sum moved from its max to the group's.
                shifted = butterflySum(shifted - (fmaxf(M, -FLT_MAX) - fmaxf(m, -FLT_MAX)) * count, width);
                count = butterflySum(count, width);
            }
            if (W > 32u) {
                if (lane == 0) {
                    exchangeMax[parity][warp] = M;
                    exchangeSum[parity][warp] = S;
                    if (smooth) {
                        exchangeShifted[parity][warp] = shifted;
                        exchangeCount[parity][warp] = count;
                    }
                }
                __syncthreads();
                const float warpMax = lane < groupWarps ? exchangeMax[parity][firstWarp + lane] : -THOR_SCE_INF;
                const float warpSum = lane < groupWarps ? exchangeSum[parity][firstWarp + lane] : 0.0f;
                M = butterflyMax(warpMax, 32u);
                S = butterflySum(warpSum * expf(warpMax - fmaxf(M, -FLT_MAX)), 32u);
                if (smooth) {
                    const float warpShifted = lane < groupWarps ? exchangeShifted[parity][firstWarp + lane] : 0.0f;
                    const float warpCount = lane < groupWarps ? exchangeCount[parity][firstWarp + lane] : 0.0f;
                    shifted = butterflySum(warpShifted - (fmaxf(M, -FLT_MAX) - fmaxf(warpMax, -FLT_MAX)) * warpCount, 32u);
                }
            }
            Z = shifted;
        }

        // The row's loss at its label: log S + M - z_label; with label smoothing
        // (1 - epsilon)(log S + M - z_label) + epsilon mean_c (log S + M - z_c) = log S + (1 - epsilon)(G - z_label) - epsilon Z / C,
        // G = max(M, -FLT_MAX) (Z is relative to it; M itself for a row with a finite logit).
        auto labelLoss = [&](T labelLogit) {
            if constexpr (!smooth) return logf(S) + M - toF(labelLogit);
            const float G = fmaxf(M, -FLT_MAX);
            return logf(S) + (1.0f - p.labelSmoothing) * (G - toF(labelLogit)) - p.labelSmoothing * Z / static_cast<float>(C);
        };
        // Every thread of the group holds the same bits of M and S. S is NaN for a row with a NaN or +inf logit and 0
        // for a row with no finite logit: what follows then writes NaN (0 x inf, -inf - -inf) with no test for it.
        if constexpr (kProbabilities) {
            // One walk of the row stores its probabilities and, with a gradient, its gradient (zeros for a skipped row)
            // from the same exp(z - M).
            if (live) {
                P* const rowProbabilities = static_cast<P*>(p.probabilities) + first;
                uint4* const probabilityBody = reinterpret_cast<uint4*>(rowProbabilities + shape.head);
                T* const rowGradient = gradient + first;
                uint4* const gradientBody = reinterpret_cast<uint4*>(rowGradient + shape.head);
                const float inverse = 1.0f / S;
                const float factor = p.gradientScale / S;
                uint4 zero;
                zero.x = 0;
                zero.y = 0;
                zero.z = 0;
                zero.w = 0;
                // The label's element, by the thread that just stored its vector.
                auto fixLabel = [&](uint32_t j) {
                    const uint32_t inVector = label - shape.head - j * VW;
                    if (inVector < VW) {
                        rowGradient[label] = ThorLowPrecision::castToStorage<T>((expf(toF(rowLogits[label]) - M) / S - targetOn) * p.gradientScale);
                    }
                };
                if constexpr (kSingle) {
#pragma unroll
                    for (uint32_t k = 0; k < kVecs; ++k) {
                        const uint32_t j = k * W + t;
                        if (j < bodyVectors) {
                            Out<P, VW> probability;
#pragma unroll
                            for (uint32_t e = 0; e < VW; ++e) probability.set(e, held[k * VW + e] * inverse);
                            probability.store(probabilityBody, j);
                            if (writeGradient) {
                                if (valid) {
                                    Out<T, VW> out;
#pragma unroll
                                    for (uint32_t e = 0; e < VW; ++e) out.set(e, bodyGradient(held[k * VW + e], factor));
                                    out.store(gradientBody, j);
                                    fixLabel(j);
                                } else {
                                    storeVector(gradientBody + j, zero);
                                }
                            }
                        }
                    }
                } else {
                    // Pass 2: the row again.
                    for (uint32_t j0 = t; j0 < bodyVectors; j0 += W * kVecs) {
                        uint4 v[kVecs];
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            const uint32_t j = j0 + k * W;
                            v[k] = negativeInfinityVector<T>();
                            if (j < bodyVectors) v[k] = loadLast(body + j);
                        }
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            const uint32_t j = j0 + k * W;
                            if (j < bodyVectors) {
                                const LogitVector<T> x(v[k]);
                                Out<P, VW> probability;
                                Out<T, VW> out;
#pragma unroll
                                for (uint32_t e = 0; e < VW; ++e) {
                                    const float exponential = expf(x.at(e) - M);
                                    probability.set(e, exponential * inverse);
                                    out.set(e, bodyGradient(exponential, factor));
                                }
                                probability.store(probabilityBody, j);
                                if (writeGradient) {
                                    if (valid) {
                                        out.store(gradientBody, j);
                                        fixLabel(j);
                                    } else {
                                        storeVector(gradientBody + j, zero);
                                    }
                                }
                            }
                        }
                    }
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const uint32_t c = edgeAt(q);
                        const float exponential = expf(toF(rowLogits[c]) - M);
                        // exp x 1 / S as at every other element (and in the dense-label kernel), so every launch that
                        // stores the probabilities stores the same bits.
                        rowProbabilities[c] = ThorLowPrecision::castToStorage<P>(exponential * inverse);
                        if (writeGradient) {
                            rowGradient[c] = ThorLowPrecision::castToStorage<T>(valid ? (exponential / S - (c == label ? targetOn : targetOff)) * p.gradientScale : 0.0f);
                        }
                    }
                    if constexpr (kLabeled) {
                        storeLoss(p.loss, row, valid ? labelLoss(rowLogits[label]) * p.lossScale : 0.0f);
                    }
                }
            }
        } else if (valid) {
            if (writeGradient) {
                T* const rowGradient = gradient + first;
                uint4* const gradientBody = reinterpret_cast<uint4*>(rowGradient + shape.head);
                const float factor = p.gradientScale / S;
                // The label's element, by the thread that just stored its vector.
                auto fixLabel = [&](uint32_t j) {
                    const uint32_t inVector = label - shape.head - j * VW;
                    if (inVector < VW) {
                        rowGradient[label] = ThorLowPrecision::castToStorage<T>((expf(toF(rowLogits[label]) - M) / S - targetOn) * p.gradientScale);
                    }
                };
                if constexpr (kSingle) {
#pragma unroll
                    for (uint32_t k = 0; k < kVecs; ++k) {
                        const uint32_t j = k * W + t;
                        if (j < bodyVectors) {
                            Out<T, VW> out;
#pragma unroll
                            for (uint32_t e = 0; e < VW; ++e) out.set(e, bodyGradient(held[k * VW + e], factor));
                            out.store(gradientBody, j);
                            fixLabel(j);
                        }
                    }
                } else {
                    // Pass 2: the row again.
                    for (uint32_t j0 = t; j0 < bodyVectors; j0 += W * kVecs) {
                        uint4 v[kVecs];
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            const uint32_t j = j0 + k * W;
                            v[k] = negativeInfinityVector<T>();
                            if (j < bodyVectors) v[k] = loadLast(body + j);
                        }
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            const uint32_t j = j0 + k * W;
                            if (j < bodyVectors) {
                                const LogitVector<T> x(v[k]);
                                Out<T, VW> out;
#pragma unroll
                                for (uint32_t e = 0; e < VW; ++e) out.set(e, bodyGradient(expf(x.at(e) - M), factor));
                                out.store(gradientBody, j);
                                fixLabel(j);
                            }
                        }
                    }
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const uint32_t c = edgeAt(q);
                        const float softmax = expf(toF(rowLogits[c]) - M) / S;
                        rowGradient[c] = ThorLowPrecision::castToStorage<T>((softmax - (c == label ? targetOn : targetOff)) * p.gradientScale);
                    }
                }
            }
            if (t == 0) storeLoss(p.loss, row, labelLoss(rowLogits[label]) * p.lossScale);
        } else if (live) {
            if (writeGradient) {
                T* const rowGradient = gradient + first;
                uint4* const gradientBody = reinterpret_cast<uint4*>(rowGradient + shape.head);
                uint4 zero;
                zero.x = 0;
                zero.y = 0;
                zero.z = 0;
                zero.w = 0;
                for (uint32_t j = t; j < bodyVectors; j += W) storeVector(gradientBody + j, zero);
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) rowGradient[edgeAt(q)] = ThorLowPrecision::castToStorage<T>(0.0f);
                }
            }
            if (t == 0) storeLoss(p.loss, row, 0.0f);
        }
    }
}

// The kernels: launch bounds with no minimum of blocks an SM. (Naming a minimum of 1 is not the same: ptxas then took
// 75-79 registers where it takes 54-64 without one, 1689.)
template <typename T, uint32_t kVecs, bool kSingle, uint32_t kBound, bool kProbabilities, bool kSmooth = false>
__global__ void __launch_bounds__(kBound) sparseCrossEntropyRows(const RowsParams p) {
    sparseCrossEntropyRowsBody<T, kVecs, kSingle, kBound, kProbabilities, true, kSmooth>(p);
}

// The one-vector single-pass kernel for FP32 logits without the probabilities, register-capped: three 512-thread
// blocks an SM, so at most 40 registers and six of the launch's 256-thread blocks an SM (1020 resident, against 680 at
// the 56 registers it takes uncapped). It replaces the uncapped one there (RTX 5090, against the uncapped
// kernel: 40 registers and 8 bytes of stack; 32768 x 100 train 16.7 against 18.3 us, eval 9.8 against 11.1; 32768 x
// 1000 eval 78.6 against 84.0, train 170.0 against 169.4; 2048 x 100 train 2.73 against 2.65). For 16-bit logits it
// spilled 32 bytes and lost, so they keep the uncapped kernel. Not smoothed: with label smoothing the FP32
// one-vector launch runs the uncapped kernel.
template <typename T>
__global__ void __launch_bounds__(kSingleBound, kCappedMinBlocks) sparseCrossEntropyRowsCapped(const RowsParams p) {
    sparseCrossEntropyRowsBody<T, 1, true, kSingleBound, false>(p);
}

// softmax(logits) alone (launchSoftmaxOfLogits): the probabilities kernels without labels, loss or gradient.
template <typename T, uint32_t kVecs, bool kSingle, uint32_t kBound>
__global__ void __launch_bounds__(kBound) softmaxOfLogitsRows(const RowsParams p) {
    sparseCrossEntropyRowsBody<T, kVecs, kSingle, kBound, true, false>(p);
}

}  // namespace SparseCrossEntropyDetail
}  // namespace ThorImplementation

#pragma once

// The short-row form of the cross-entropy kernels (sparse labels, softmax alone, dense labels with the probabilities):
// 16-bit rows of a few to a few dozen classes that do not start on an 8-byte boundary.
//
// The row kernels (SparseCategoricalCrossEntropyWithLogitsKernels.cuh, CategoricalCrossEntropyWithLogitsKernels.cuh)
// read a row's whole vectors in parallel and the elements before and after them on thread 0 of the row's group, one at
// a time and twice (for the max, then the sum), with scalar stores there too. Where a row is only 4- or 2-byte aligned
// (10 or 50 16-bit classes: 20 or 100 bytes) those edges are much of the row; at the best lanes a row, FP16 65536 x 10
// softmax took 6.9 us against cuDNN's 3.4, x 50 12.7 against 8.2, where rows on an 8-byte boundary were level (1710).
//
// Here a group of G lanes takes a row (G a power of two up to 32, 256 / G rows a block, a block a round of rows; lane g
// holds the row's elements c = g, g + G, ..., at most kShortRowsPerLane, in registers). A warp's 32 / G rows are one
// contiguous span of each [rows, classes] tensor, so the warp copies the span between memory and a slice of shared
// memory of its own in whole 16-byte vectors (element by element only in the at most two vectors at the span's ends that
// it shares with the next warps), and the lanes read and write their elements there. Warp barriers only. 1715, FP16
// 65536 rows of 6 / 10 / 14 / 30 / 50 classes: softmax 2.7 / 3.4 / 3.7 / 5.8 / 9.1 us against the row kernel's 3.4 / 7.1
// / 6.5 / 8.3 / 13.2 (cuDNN 2.0 / 3.4 / 3.6 / 6.3 / 8.2), training 3.2 / 4.4 / 4.8 / 8.1 / 12.8 against 4.2 / 8.1 / 7.7 /
// 10.0 / 16.2. On 8-byte-aligned rows (12, 20, 100 classes) the row kernel was level or ahead.
//
// Earlier forms, measured and removed: 1708's block-wide tiles with block barriers (too few blocks, nothing to overlap:
// 2048 x 10 FP16 softmax 3.4 us against the row kernel's 2.5), 1709's element-wise loads and stores without the slice (a
// warp's element store reaches several 32-byte sectors for a few bytes of each: 65536 x 50 softmax 15.7 us against
// 9.1), and FP32 and dense-label training kernels (behind the row kernel everywhere measured, 1714).
//
// The arithmetic is the row kernels', element for element: shift = max(M, -FLT_MAX), probabilities exp(z - shift) x
// (1 / S), sparse gradient exp(z - shift) x (gradientScale / S) (with label smoothing fma(exp, factor, -gradientScale x
// labelOff)) and (exp / S - target) x gradientScale at the label, dense gradient exp x (gradientScale Y / S) - y x
// gradientScale, losses log S + M - z_label (smoothed: log S + (1 - epsilon)(G - z_label) - epsilon Z / C) and
// (Y log S - D) x lossScale. Every launch of this kernel reduces a row in the same order (G lanes, each its elements in
// order, then the butterfly), so the dense-label launch, the sparse-label one and softmax alone store the same
// probability bits for the same rows and G. Against the row kernels the bits of a sum can differ (another order), so
// the three take this form for the same rows (shortRowsByDefault, all three storing).
//
// A skipped row (ignore index, mask, a label that is not a class): loss 0 and a gradient row of zeros, as in the row
// kernels; it is copied in with its warp's span and not used. Rows from the active count on are neither read nor
// written. Non-finite logits take no path of their own.

#include "Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsKernels.cuh"

namespace ThorImplementation {
namespace ShortRowsCrossEntropyDetail {

using namespace SparseCrossEntropyDetail;

inline constexpr uint32_t kShortRowsThreads = 256;
inline constexpr uint32_t kShortRowsWarps = kShortRowsThreads / 32;
inline constexpr uint32_t kShortRowsPerLane = 16;   // elements a lane holds at most (registers)
inline constexpr uint32_t kShortRowsSpan = 32 * kShortRowsPerLane;  // elements of a warp's rows at most (32 / G rows of at most 16 G)
// The launch's choice of G: the fewest lanes holding at most this many elements each. With stores (a gradient or the
// probabilities) 8; the loss alone 16 where that leaves at least kShortRowsFillThreads threads, else 8 (1709, FP16 x 10:
// the loss alone at 65536 rows 3.1 us with one lane a row against 4.0 with two; training and softmax faster with two).
inline constexpr uint32_t kShortRowsTargetPerLane = 8;
inline constexpr uint32_t kShortRowsLossTargetPerLane = 16;
inline constexpr uint64_t kShortRowsFillThreads = 32768;
// The launch's own choice of the form: 16-bit rows of at most this many bytes that do not start on an 8-byte boundary,
// where the launch stores (a gradient or the probabilities; the loss alone kept the row kernel, 1714-1715).
inline constexpr uint32_t kShortRowsMostRowBytes = 128;

// Tuning::shortRows values.
enum ShortRowsMode : uint32_t { kShortRowsAuto = 0, kShortRowsForced = 1, kShortRowsNever = 2 };

// ---------------------------------------------------------------------------------------------------------------------
// Host-side layout (pure arithmetic, shared with the emulation).

struct ShortRowsLayout {
    bool fits = false;        // the form holds the row (with this G)
    uint32_t rowThreads = 0;  // G
    uint32_t rowsPerBlock = 0;
};

// G given (a tuning's threads a row) or 0 (the launch's choice, above; stores: a gradient or the probabilities).
inline ShortRowsLayout shortRowsLayoutFor(uint64_t classes, uint32_t rowThreads = 0, uint64_t rows = 0, bool stores = true) {
    ShortRowsLayout l;
    if (classes < 2 || classes > 32ull * kShortRowsPerLane) return l;
    uint32_t g = rowThreads;
    if (g == 0) {
        auto fewest = [&](uint32_t target) {
            uint32_t lanes = 1;
            while (lanes < 32 && (classes + lanes - 1) / lanes > target) lanes *= 2;
            return lanes;
        };
        g = fewest(kShortRowsTargetPerLane);
        if (!stores) {
            const uint32_t fewer = fewest(kShortRowsLossTargetPerLane);
            if (rows * fewer >= kShortRowsFillThreads) g = fewer;
        }
    }
    if (g > 32 || (g & (g - 1)) != 0) return l;
    if ((classes + g - 1) / g > kShortRowsPerLane) return l;
    l.fits = true;
    l.rowThreads = g;
    l.rowsPerBlock = kShortRowsThreads / g;
    return l;
}

// The element types the form is built for.
inline bool shortRowsHoldsType(uint32_t elementBytes) { return elementBytes == 2; }

// Whether a launch that stores takes the short-row form by its own choice: a 16-bit row that is not on an 8-byte
// boundary, short.
inline bool shortRowsByDefault(uint32_t elementBytes, uint64_t classes) {
    const uint64_t rowBytes = classes * elementBytes;
    return shortRowsHoldsType(elementBytes) && rowBytes % 8 != 0 && rowBytes <= kShortRowsMostRowBytes;
}

// ---------------------------------------------------------------------------------------------------------------------
// Device code.

struct ShortRowsParams {
    const void* logits;
    const void* labels;  // sparse: one class index a row (labelBytes); dense: [rows, classes] of L
    const void* mask;    // sparse; null with kMaskNone
    void* gradient;      // null: no gradient
    void* probabilities; // kProbabilities kernels
    void* loss;          // labeled kernels
    const void* activeRows;  // device scalar; null: every row
    uint64_t rows;
    uint32_t classes;
    uint32_t rowsPerBlock;
    uint32_t rowThreads;
    uint32_t ignoreIndex;
    float gradientScale;
    float lossScale;
    float labelSmoothing;
    float labelOn;
    float labelOff;
    uint8_t labelBytes;
    uint8_t maskKind;
    uint8_t lossIsHalf;
    uint8_t hasIgnoreIndex;
    uint8_t activeRowsIs64;
};

// The copies between a warp's span of a [rows, classes] tensor of E (elements [first, first + count) from
// base, any element alignment) and its shared-memory slice, which holds the span from the 16-byte boundary at or before
// its start (stageOffset: the span's first element there). A vector wholly inside the span moves whole; one the span
// only partly covers moves element by element, those of the span only (the rest belongs to the next warps' rows or lies
// outside the tensor). Called by every lane of the warp; no barrier inside.
template <typename E>
__device__ __forceinline__ uint32_t stageOffset(const E* base, uint64_t first) {
    return static_cast<uint32_t>((reinterpret_cast<uintptr_t>(base + first) & 15u) / sizeof(E));
}

template <typename E>
__device__ __forceinline__ void stageIn(const E* base, uint64_t first, uint32_t count, unsigned char* slice, uint32_t lane) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(base + first);
    const uintptr_t end = begin + static_cast<uintptr_t>(count) * sizeof(E);
    const uintptr_t aligned = begin & ~static_cast<uintptr_t>(15);
    const uint32_t vectors = static_cast<uint32_t>((end - aligned + 15) / 16);
    for (uint32_t j = lane; j < vectors; j += 32) {
        const uintptr_t at = aligned + static_cast<uintptr_t>(j) * 16;
        if (at >= begin && at + 16 <= end) {
            *reinterpret_cast<uint4*>(slice + j * 16) = loadLast(reinterpret_cast<const uint4*>(at));
        } else {
            for (uint32_t b = 0; b < 16; b += sizeof(E)) {
                if (at + b >= begin && at + b < end) *reinterpret_cast<E*>(slice + j * 16 + b) = *reinterpret_cast<const E*>(at + b);
            }
        }
    }
}

template <typename E>
__device__ __forceinline__ void stageOut(E* base, uint64_t first, uint32_t count, const unsigned char* slice, uint32_t lane) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(base + first);
    const uintptr_t end = begin + static_cast<uintptr_t>(count) * sizeof(E);
    const uintptr_t aligned = begin & ~static_cast<uintptr_t>(15);
    const uint32_t vectors = static_cast<uint32_t>((end - aligned + 15) / 16);
    for (uint32_t j = lane; j < vectors; j += 32) {
        const uintptr_t at = aligned + static_cast<uintptr_t>(j) * 16;
        if (at >= begin && at + 16 <= end) {
            storeVector(reinterpret_cast<uint4*>(at), *reinterpret_cast<const uint4*>(slice + j * 16));
        } else {
            for (uint32_t b = 0; b < 16; b += sizeof(E)) {
                if (at + b >= begin && at + b < end) *reinterpret_cast<E*>(at + b) = *reinterpret_cast<const E*>(slice + j * 16 + b);
            }
        }
    }
}

// A warp's slice: its span at most, from the 16-byte boundary before it (under 16 bytes more), and the vector the span's
// end only partly covers (under 16 more).
template <typename E>
inline constexpr uint32_t kStageVectors = (kShortRowsSpan * sizeof(E) + 32) / 16;

// An element's gradient as the row kernels make it: e = exp(z - shift), dense y its label; sparse: zero in a skipped
// row, and at the label the row's one label value (labelGradient: (e / S - target) x scale, worked out once a row by
// the lane that holds the label, as the row kernels patch the label's element once a row; a division an element here
// made the labeled launches about 1.45 times the softmax alone, 1714).
template <bool kDense, bool kSmooth>
__device__ __forceinline__ float gradientValue(float e, float y, uint32_t c, uint32_t label, bool valid, float labelGradient, float factor,
                                               float gradientOffset, float gradientScale) {
    if constexpr (kDense) {
        return e * factor - y * gradientScale;
    } else {
        float body;
        if constexpr (kSmooth) {
            body = fmaf(e, factor, -gradientOffset);
        } else {
            body = e * factor;
        }
        return valid ? (c == label ? labelGradient : body) : 0.0f;
    }
}

// The kernel. kDense: labels [rows, classes] of L (else one class index a row, or none with kLabeled false).
// kProbabilities: the probabilities stored too (softmax alone: kLabeled false). kSmooth: sparse label smoothing.
template <typename T, typename L, bool kDense, bool kLabeled, bool kProbabilities, bool kSmooth>
__global__ void __launch_bounds__(kShortRowsThreads) shortRowsCrossEntropy(const ShortRowsParams p) {
    constexpr uint32_t K = kShortRowsPerLane;
    static_assert(kLabeled || (kProbabilities && !kDense), "softmax alone: no labels, the probabilities");
    static_assert(!(kDense && kSmooth), "label smoothing is a sparse-label option");
    // The warps' slices: the logits (then each tensor stored, in turn), and the dense labels.
    __shared__ uint4 stageValues[kShortRowsWarps][kStageVectors<T>];
    __shared__ uint4 stageLabels[kDense ? kShortRowsWarps : 1][kDense ? kStageVectors<L> : 1];

    const T* const logits = static_cast<const T*>(p.logits);
    T* const gradient = static_cast<T*>(p.gradient);
    T* const probabilities = static_cast<T*>(p.probabilities);
    const bool writeGradient = kLabeled && gradient != nullptr;
    constexpr bool smooth = kLabeled && !kDense && kSmooth;
    const float targetOn = smooth ? p.labelOn : 1.0f;
    const float gradientOffset = smooth ? p.gradientScale * p.labelOff : 0.0f;

    uint64_t rows = p.rows;
    if (p.activeRows != nullptr) {
        const uint64_t active = p.activeRowsIs64 != 0 ? *static_cast<const uint64_t*>(p.activeRows)
                                                      : static_cast<uint64_t>(*static_cast<const uint32_t*>(p.activeRows));
        if (active < rows) rows = active;
    }
    const uint32_t C = p.classes;
    const uint32_t G = p.rowThreads;
    const uint32_t g = threadIdx.x & (G - 1);
    const uint32_t groupOfBlock = threadIdx.x / G;
    const uint64_t rowsPerBlock = p.rowsPerBlock;
    const uint64_t rounds = (rows + rowsPerBlock - 1) / rowsPerBlock;
    // Warp w of the block holds the round's rows w (32 / G) .. + 32 / G, its lanes' groups in order.
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rowsPerWarp = 32 / G;
    const uint32_t groupOfWarp = lane / G;
    unsigned char* const valueSlice = reinterpret_cast<unsigned char*>(stageValues[warp]);
    unsigned char* const labelSlice = reinterpret_cast<unsigned char*>(stageLabels[kDense ? warp : 0]);
    (void)labelSlice;

    // Every lane of a warp takes the same rounds (a group past the rows takes part with no row), so the butterflies and
    // the warp barriers see every lane.
    for (uint64_t round = blockIdx.x; round < rounds; round += gridDim.x) {
        const uint64_t row = round * rowsPerBlock + groupOfBlock;
        const bool live = row < rows;
        uint32_t label = 0;
        bool valid = live;
        if constexpr (kLabeled && !kDense) {
            if (live) {
                label = readLabel(p.labels, row, p.labelBytes);
                valid = label < C && !(p.hasIgnoreIndex != 0 && label == p.ignoreIndex) && maskKeeps(p.mask, row, p.maskKind);
            } else {
                valid = false;
            }
        }
        // The rows read: every live row with the probabilities or dense labels, else the valid rows.
        const bool reduce = (kProbabilities || kDense) ? live : valid;

        // The warp's span (its live rows, the same count for every lane of the warp) and the lane's row in it.
        const uint64_t warpRow = round * rowsPerBlock + static_cast<uint64_t>(warp) * rowsPerWarp;
        const uint64_t warpRows = warpRow < rows ? (rows - warpRow < rowsPerWarp ? rows - warpRow : rowsPerWarp) : 0;
        const uint64_t spanFirst = warpRow * C;
        const uint32_t spanCount = static_cast<uint32_t>(warpRows) * C;
        const uint32_t inSpan = groupOfWarp * C;
        if (spanCount != 0) {
            stageIn(logits, spanFirst, spanCount, valueSlice, lane);
            if constexpr (kDense) stageIn(static_cast<const L*>(p.labels), spanFirst, spanCount, labelSlice, lane);
        }
        __syncwarp();

        // The lane's elements.
        float z[K];
        float y[K];  // dense labels (unused otherwise)
        {
            const T* const values = reinterpret_cast<const T*>(valueSlice) + stageOffset(logits, spanFirst) + inSpan;
            const L* const labelValues = reinterpret_cast<const L*>(labelSlice) + (kDense ? stageOffset(static_cast<const L*>(p.labels), spanFirst) : 0) + inSpan;
            (void)labelValues;
#pragma unroll
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t c = g + k * G;
                z[k] = (reduce && c < C) ? toF(values[c]) : -THOR_SCE_INF;
                if constexpr (kDense) y[k] = (reduce && c < C) ? toF(labelValues[c]) : 0.0f;
            }
        }
        __syncwarp();  // the slice is free: for the stores, or the next round's copy in

        float m = -THOR_SCE_INF;
#pragma unroll
        for (uint32_t k = 0; k < K; ++k) m = fmaxf(m, z[k]);
        const float M = butterflyMax(m, G);
        const float shift = fmaxf(M, -FLT_MAX);
        float s = 0.0f;
        float shifted = 0.0f;     // label smoothing: sum of z - shift
        float d = 0.0f;           // dense: sum y (z - shift)
        float mass = 0.0f;        // dense: sum y
        float labelLogit = 0.0f;  // sparse: z at the label, on the lane that holds it
        float labelExp = 0.0f;    // sparse: exp(z - shift) at the label, on that lane
#pragma unroll
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t c = g + k * G;
            if (reduce && c < C) {
                const float logit = z[k];
                const float delta = logit - shift;
                const float e = expf(delta);
                z[k] = e;
                s += e;
                if constexpr (smooth) shifted += delta;
                if constexpr (kDense) {
                    d += y[k] != 0.0f ? y[k] * delta : 0.0f;  // no label mass: nothing (the logit may be -inf)
                    mass += y[k];
                }
                if constexpr (kLabeled && !kDense) {
                    if (c == label) {
                        labelLogit = logit;
                        labelExp = e;
                    }
                }
            }
        }
        const float S = butterflySum(s, G);
        const float Z = smooth ? butterflySum(shifted, G) : 0.0f;
        const float D = kDense ? butterflySum(d, G) : 0.0f;
        const float Y = kDense ? butterflySum(mass, G) : 0.0f;
        (void)Z;
        (void)D;
        (void)Y;

        const float inverse = 1.0f / S;
        const float factor = kDense ? p.gradientScale * Y / S : p.gradientScale / S;
        const float labelGradient = (labelExp / S - targetOn) * p.gradientScale;  // the label's lane's; one division a row
        (void)labelGradient;

        {
            // Each tensor stored in turn through the slice (the stores' offset from a 16-byte boundary is their own). The
            // copies in and out give each lane the same vectors of the slice (j = lane, lane + 32, ...), so the copy out
            // needs no barrier before the next round's copy in; the lanes' own elements are not those vectors, so every
            // change between the two takes one.
            if constexpr (kProbabilities) {
                T* const out = reinterpret_cast<T*>(valueSlice) + stageOffset(probabilities, spanFirst) + inSpan;
                if (live) {
#pragma unroll
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t c = g + k * G;
                        if (c < C) out[c] = ThorLowPrecision::castToStorage<T>(z[k] * inverse);
                    }
                }
                __syncwarp();
                if (spanCount != 0) stageOut(probabilities, spanFirst, spanCount, valueSlice, lane);
                if (writeGradient) __syncwarp();
            }
            if (writeGradient) {  // the same for every lane
                T* const out = reinterpret_cast<T*>(valueSlice) + stageOffset(gradient, spanFirst) + inSpan;
                if (live) {
#pragma unroll
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t c = g + k * G;
                        if (c < C) {
                            out[c] = ThorLowPrecision::castToStorage<T>(gradientValue<kDense, smooth>(z[k], kDense ? y[k] : 0.0f, c, label, valid, labelGradient, factor,
                                                                            gradientOffset, p.gradientScale));
                        }
                    }
                }
                __syncwarp();
                if (spanCount != 0) stageOut(gradient, spanFirst, spanCount, valueSlice, lane);
            }
        }
        if (!live) continue;

        if constexpr (kDense) {
            if (g == 0) storeLoss(p.loss, row, (Y * logf(S) - D) * p.lossScale, p.lossIsHalf);
        } else if constexpr (kLabeled) {
            if (valid) {
                if (label % G == g) {
                    float value;
                    if constexpr (smooth) {
                        value = logf(S) + (1.0f - p.labelSmoothing) * (shift - labelLogit) - p.labelSmoothing * Z / static_cast<float>(C);
                    } else {
                        value = logf(S) + M - labelLogit;
                    }
                    storeLoss(p.loss, row, value * p.lossScale, p.lossIsHalf);
                }
            } else if (g == 0) {
                storeLoss(p.loss, row, 0.0f, p.lossIsHalf);
            }
        }
    }
}

}  // namespace ShortRowsCrossEntropyDetail
}  // namespace ThorImplementation

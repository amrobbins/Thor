#pragma once

// Categorical cross-entropy on logits with one label a class (one-hot rows or any distribution), and its gradient, in
// one launch: the device kernel and the host-side layout it shares with the launcher and the emulation.
//
// Row r of [rows, classes], labels y, logits z:
//   M = max z,  S = sum exp(z - M),  Y = sum y,  D = sum y (z - M)
//   loss[r]       = (Y log S - D) x lossScale                       = -sum y log softmax(z)
//   gradient[r,c] = (exp(z_c - M) x Y / S - y_c) x gradientScale    its derivative by z_c
// For labels that sum to 1 the gradient is softmax(z) - y. The probabilities exist only in registers: nothing but the
// gradient row and one loss a row is written, unless the launch is given a probabilities tensor. Then a kernel of its
// own for each form (kProbabilities) also stores exp(z - M) / S: the single-pass kernel from the registers the gradient
// is stored from, the two-pass kernel in its second pass, which then also runs without a gradient. Without
// kProbabilities none of that code exists.
//
// The launch is the sparse-label kernel's (SparseCategoricalCrossEntropyWithLogitsKernels.cuh: its layout, loads,
// stores and reductions are used from there) with a 16-byte label vector read beside every logit vector:
//   - a group of W threads a row, groups = blockThreads / W rows a block at a time, blocks taking rounds of rows;
//   - single pass (rows up to 512 threads x 4 vectors): the thread's logits and labels stay in registers across the
//     reductions, one exp an element;
//   - two passes (wider rows): pass 1 keeps a running max, sum of exps, label mass and label-weighted logit sum per
//     thread; pass 2 reads the row and its labels again and stores the gradient;
//   - without a gradient both stop after the sums.
// D is kept relative to the max as it is found (never as sum y z minus M sum y), so a row of large logits loses no
// digits of a small loss.
//
// A class with no label mass (y = 0) adds nothing to the loss whatever its logit, -inf included (probability 0). A -inf
// logit under a label gives loss +inf. A NaN or +inf logit, or a row with no finite logit, gives a NaN loss and a NaN
// gradient row, by the same arithmetic as any other row (no test for them, no path of their own).
//
// Labels L: the logits' type T, or FP32 (the only kinds instantiated, for the code size: 1695). A logit vector's
// VW = 16 / sizeof(T) labels are read beside it as one chunk of VW x sizeof(L) bytes (16, or 32 for FP32 labels with
// 16-bit logits, 64 with FP8 logits), so the labels must start at the logits' offset in elements from a vector boundary (both at 0 for Thor
// tensors). L = T reads the same 16-byte vectors as before label types existed.

#include "Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsKernels.cuh"

namespace ThorImplementation {
namespace DenseCrossEntropyDetail {

using namespace SparseCrossEntropyDetail;

struct DenseRowsParams {
    const void* logits;
    const void* labels;  // [rows, classes] of the kernel's L
    void* gradient;      // null: the loss alone
    float* loss;          // one value a row
    uint64_t rows;
    uint32_t classes;
    float gradientScale;
    float lossScale;
    uint32_t threadsPerRow;
    uint32_t groups;
    void* probabilities;  // kProbabilities kernels: [rows, classes] of ProbabilityOf (the logits' type; FP16 for FP8)
    const void* activeRows;  // device scalar capping rows (ragged values with no host count); null: every row
    uint8_t activeRowsIs64;
};

// y x (z - shift) for the row's D; a class without label mass adds nothing (its logit may be -inf).
__device__ __forceinline__ float labelTerm(float label, float delta) { return label != 0.0f ? label * delta : 0.0f; }

// D, held relative to oldShift, relative to newShift instead: sum y (z - new) = sum y (z - old) - (new - old) sum y.
// Both shifts are a max raised to -FLT_MAX at least, so the difference is infinite only for a +inf logit (a NaN row).
__device__ __forceinline__ float rebased(float dot, float mass, float oldShift, float newShift) {
    return dot - (newShift - oldShift) * mass;
}

__device__ __forceinline__ uint4 zeroVector() {
    uint4 v;
    v.x = 0;
    v.y = 0;
    v.z = 0;
    v.w = 0;
    return v;
}

// The labels of one logit vector: VW labels of L, kBytes of them (16 or 32), in whole uint4s.
template <typename T, typename L>
struct LabelChunk {
    static constexpr uint32_t kCount = 16 / sizeof(T);
    static constexpr uint32_t kBytes = kCount * sizeof(L);
    static constexpr uint32_t kQuads = kBytes / 16;
    static_assert(kBytes == 16 || kBytes == 32 || kBytes == 64, "labels are in the logits' type or FP32");
    uint4 q[kQuads];
};

template <typename T, typename L>
__device__ __forceinline__ LabelChunk<T, L> zeroLabels() {
    LabelChunk<T, L> c;
#pragma unroll
    for (uint32_t i = 0; i < LabelChunk<T, L>::kQuads; ++i) c.q[i] = zeroVector();
    return c;
}

// The chunk at p (aligned to its size). kLast: its last read (as loadLast), else one that is read again (loadCached).
template <typename T, typename L, bool kLast>
__device__ __forceinline__ LabelChunk<T, L> loadLabels(const L* p) {
    LabelChunk<T, L> c;
    const uint4* w = reinterpret_cast<const uint4*>(p);
#pragma unroll
    for (uint32_t i = 0; i < LabelChunk<T, L>::kQuads; ++i) c.q[i] = kLast ? loadLast(w + i) : loadCached(w + i);
    return c;
}

template <typename T, typename L>
__device__ __forceinline__ float labelAt(const LabelChunk<T, L>& c, uint32_t e) {
    if constexpr (kIsFp8<L>) {
        // FP8 labels: the byte from its word (e is a constant once unrolled; read through a pointer the chunk went to
        // local memory).
        constexpr __nv_fp8_interpretation_t kind = std::is_same_v<L, __nv_fp8_e4m3> ? __NV_E4M3 : __NV_E5M2;
        const uint4& q = c.q[e / 16];
        const uint32_t i = (e / 4) % 4;
        const uint32_t word = i == 0 ? q.x : (i == 1 ? q.y : (i == 2 ? q.z : q.w));
        const __nv_fp8_storage_t byte = static_cast<__nv_fp8_storage_t>(word >> (8 * (e % 4)));
        return __half2float(__half(__nv_cvt_fp8_to_halfraw(byte, kind)));
    } else {
        return toF(reinterpret_cast<const L*>(&c.q[0])[e]);
    }
}

template <typename T, typename L, uint32_t kVecs, bool kSingle, uint32_t kBound, bool kProbabilities>
__global__ void __launch_bounds__(kBound) denseCrossEntropyRows(const DenseRowsParams p) {
    constexpr uint32_t VW = 16 / sizeof(T);
    using P = ProbabilityOf<T>;
    static_assert(kBound <= 1024, "the exchange slots hold 32 warps");
    // A group's warps' values, [round parity][warp of the block]: a warp may still read one round's slots while another
    // writes the next round's.
    __shared__ float exchangeMax[2][32];
    __shared__ float exchangeSum[2][32];
    __shared__ float exchangeDot[2][32];
    __shared__ float exchangeMass[2][32];

    const T* const logits = static_cast<const T*>(p.logits);
    const L* const labels = static_cast<const L*>(p.labels);
    T* const gradient = static_cast<T*>(p.gradient);
    const bool writeGradient = gradient != nullptr;
    const bool rereadLogits = kProbabilities ? true : writeGradient;  // whether pass 2 runs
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
        uint64_t first = 0;
        RowShape shape;
        shape.head = 0;
        shape.bodyVectors = 0;
        shape.tail = 0;
        if (live) {
            first = row * C;
            shape = rowShapeFor(baseElement, first, C, VW);
        }
        const T* const rowLogits = logits + first;
        const L* const rowLabels = labels + first;
        const uint4* const body = reinterpret_cast<const uint4*>(rowLogits + shape.head);
        const L* const labelBody = rowLabels + shape.head;  // vector j's labels: labelBody + j x VW
        const uint32_t bodyVectors = shape.bodyVectors;
        // Thread 0's elements outside the whole vectors: edge q is element edgeAt(q) of the row.
        const uint32_t edges = shape.head + shape.tail;
        const uint32_t tailShift = bodyVectors * VW;
        auto edgeAt = [&](uint32_t q) { return q < shape.head ? q : q + tailShift; };

        float M;  // max z
        float S;  // sum exp(z - M)
        float D;  // sum y (z - M)
        float Y;  // sum y
        float held[kSingle ? kVecs * VW : 1];  // kSingle: the thread's logits, then their exp(z - M)
        LabelChunk<T, L> heldLabels[kSingle ? kVecs : 1];  // kSingle: the thread's label chunks
        (void)held;
        (void)heldLabels;
        if constexpr (kSingle) {
            // The row and its labels into registers; the max over the group; then exp(z - M), its sum, and the label sums.
            float m = -THOR_SCE_INF;
#pragma unroll
            for (uint32_t k = 0; k < kVecs; ++k) heldLabels[k] = zeroLabels<T, L>();
            if (live) {
                uint4 v[kVecs];
#pragma unroll
                for (uint32_t k = 0; k < kVecs; ++k) {
                    const uint32_t j = k * W + t;
                    v[k] = negativeInfinityVector<T>();
                    if (j < bodyVectors) {
                        v[k] = loadLast(body + j);
                        heldLabels[k] = loadLabels<T, L, true>(labelBody + j * VW);
                    }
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
            // (No raising of M to -FLT_MAX here as pass 1 below needs: a row with no finite logit has z - M = NaN at
            // every element, which is the NaN row it must be.)
            float s = 0.0f;
            float d = 0.0f;
            float y = 0.0f;
            if (live) {
#pragma unroll
                for (uint32_t k = 0; k < kVecs; ++k) {
#pragma unroll
                    for (uint32_t e = 0; e < VW; ++e) {
                        const float delta = held[k * VW + e] - M;
                        const float x = expf(delta);
                        held[k * VW + e] = x;
                        s += x;
                        const float label = labelAt(heldLabels[k], e);
                        d += labelTerm(label, delta);
                        y += label;
                    }
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const uint32_t c = edgeAt(q);
                        const float delta = toF(rowLogits[c]) - M;
                        s += expf(delta);
                        const float label = toF(rowLabels[c]);
                        d += labelTerm(label, delta);
                        y += label;
                    }
                }
            }
            s = butterflySum(s, width);
            d = butterflySum(d, width);
            y = butterflySum(y, width);
            if (W > 32u) {
                if (lane == 0) {
                    exchangeSum[parity][warp] = s;
                    exchangeDot[parity][warp] = d;
                    exchangeMass[parity][warp] = y;
                }
                __syncthreads();
                const bool mine = lane < groupWarps;
                s = butterflySum(mine ? exchangeSum[parity][firstWarp + lane] : 0.0f, 32u);
                d = butterflySum(mine ? exchangeDot[parity][firstWarp + lane] : 0.0f, 32u);
                y = butterflySum(mine ? exchangeMass[parity][firstWarp + lane] : 0.0f, 32u);
            }
            S = s;
            D = d;
            Y = y;
        } else {
            // Pass 1: the thread's running max m, and s, d relative to max(m, -FLT_MAX), over its vectors, kVecs a step;
            // then the group's.
            float m = -THOR_SCE_INF;
            float s = 0.0f;
            float d = 0.0f;
            float y = 0.0f;
            if (live) {
                for (uint32_t j0 = t; j0 < bodyVectors; j0 += W * kVecs) {
                    uint4 v[kVecs];
                    LabelChunk<T, L> labelVectors[kVecs];
#pragma unroll
                    for (uint32_t k = 0; k < kVecs; ++k) {
                        const uint32_t j = j0 + k * W;
                        v[k] = negativeInfinityVector<T>();
                        labelVectors[k] = zeroLabels<T, L>();
                        if (j < bodyVectors) {
                            v[k] = rereadLogits ? loadCached(body + j) : loadLast(body + j);
                            labelVectors[k] = writeGradient ? loadLabels<T, L, false>(labelBody + j * VW) : loadLabels<T, L, true>(labelBody + j * VW);
                        }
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
                    d = rebased(d, y, fmaxf(m, -FLT_MAX), shift);
#pragma unroll
                    for (uint32_t k = 0; k < kVecs; ++k) {
#pragma unroll
                        for (uint32_t e = 0; e < VW; ++e) {
                            const float delta = z[k * VW + e] - shift;
                            s += expf(delta);
                            const float label = labelAt(labelVectors[k], e);
                            d += labelTerm(label, delta);
                            y += label;
                        }
                    }
                    m = raised;
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const uint32_t c = edgeAt(q);
                        const float z = toF(rowLogits[c]);
                        const float label = toF(rowLabels[c]);
                        const float raised = fmaxf(m, z);
                        const float shift = fmaxf(raised, -FLT_MAX);
                        s = s * expf(m - shift) + expf(z - shift);
                        d = rebased(d, y, fmaxf(m, -FLT_MAX), shift) + labelTerm(label, z - shift);
                        y += label;
                        m = raised;
                    }
                }
            }
            M = butterflyMax(m, width);
            {
                const float groupShift = fmaxf(M, -FLT_MAX);
                S = butterflySum(s * expf(m - groupShift), width);
                D = butterflySum(rebased(d, y, fmaxf(m, -FLT_MAX), groupShift), width);
                Y = butterflySum(y, width);
            }
            if (W > 32u) {
                if (lane == 0) {
                    exchangeMax[parity][warp] = M;
                    exchangeSum[parity][warp] = S;
                    exchangeDot[parity][warp] = D;
                    exchangeMass[parity][warp] = Y;
                }
                __syncthreads();
                const bool mine = lane < groupWarps;
                const float warpMax = mine ? exchangeMax[parity][firstWarp + lane] : -THOR_SCE_INF;
                const float warpSum = mine ? exchangeSum[parity][firstWarp + lane] : 0.0f;
                const float warpDot = mine ? exchangeDot[parity][firstWarp + lane] : 0.0f;
                const float warpMass = mine ? exchangeMass[parity][firstWarp + lane] : 0.0f;
                M = butterflyMax(warpMax, 32u);
                const float groupShift = fmaxf(M, -FLT_MAX);
                S = butterflySum(warpSum * expf(warpMax - groupShift), 32u);
                D = butterflySum(rebased(warpDot, warpMass, fmaxf(warpMax, -FLT_MAX), groupShift), 32u);
                Y = butterflySum(warpMass, 32u);
            }
        }

        // Every thread of the group holds the same bits of M, S, D and Y. S is NaN for a row with a NaN logit and 0 for
        // a row with no finite logit: what follows then writes NaN with no test for it.
        if (live) {
            if constexpr (kProbabilities) {
                // One walk of the row stores its probabilities and, with a gradient, its gradient from the same
                // exp(z - M).
                P* const rowProbabilities = static_cast<P*>(p.probabilities) + first;
                uint4* const probabilityBody = reinterpret_cast<uint4*>(rowProbabilities + shape.head);
                T* const rowGradient = gradient + first;
                uint4* const gradientBody = reinterpret_cast<uint4*>(rowGradient + shape.head);
                const float inverse = 1.0f / S;
                const float factor = p.gradientScale * Y / S;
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
                                Out<T, VW> out;
#pragma unroll
                                for (uint32_t e = 0; e < VW; ++e) {
                                    out.set(e, held[k * VW + e] * factor - labelAt(heldLabels[k], e) * p.gradientScale);
                                }
                                out.store(gradientBody, j);
                            }
                        }
                    }
                } else {
                    // Pass 2: the row again, and with a gradient its labels.
                    for (uint32_t j0 = t; j0 < bodyVectors; j0 += W * kVecs) {
                        uint4 v[kVecs];
                        LabelChunk<T, L> labelVectors[kVecs];
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            const uint32_t j = j0 + k * W;
                            v[k] = negativeInfinityVector<T>();
                            labelVectors[k] = zeroLabels<T, L>();
                            if (j < bodyVectors) {
                                v[k] = loadLast(body + j);
                                if (writeGradient) labelVectors[k] = loadLabels<T, L, true>(labelBody + j * VW);
                            }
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
                                    out.set(e, exponential * factor - labelAt(labelVectors[k], e) * p.gradientScale);
                                }
                                probability.store(probabilityBody, j);
                                if (writeGradient) out.store(gradientBody, j);
                            }
                        }
                    }
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const uint32_t c = edgeAt(q);
                        const float exponential = expf(toF(rowLogits[c]) - M);
                        rowProbabilities[c] = ThorLowPrecision::castToStorage<P>(exponential * inverse);
                        if (writeGradient) rowGradient[c] = ThorLowPrecision::castToStorage<T>(exponential * factor - toF(rowLabels[c]) * p.gradientScale);
                    }
                }
            } else if (writeGradient) {
                T* const rowGradient = gradient + first;
                uint4* const gradientBody = reinterpret_cast<uint4*>(rowGradient + shape.head);
                const float factor = p.gradientScale * Y / S;
                if constexpr (kSingle) {
#pragma unroll
                    for (uint32_t k = 0; k < kVecs; ++k) {
                        const uint32_t j = k * W + t;
                        if (j < bodyVectors) {
                            Out<T, VW> out;
#pragma unroll
                            for (uint32_t e = 0; e < VW; ++e) {
                                out.set(e, held[k * VW + e] * factor - labelAt(heldLabels[k], e) * p.gradientScale);
                            }
                            out.store(gradientBody, j);
                        }
                    }
                } else {
                    // Pass 2: the row and its labels again.
                    for (uint32_t j0 = t; j0 < bodyVectors; j0 += W * kVecs) {
                        uint4 v[kVecs];
                        LabelChunk<T, L> labelVectors[kVecs];
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            const uint32_t j = j0 + k * W;
                            v[k] = negativeInfinityVector<T>();
                            labelVectors[k] = zeroLabels<T, L>();
                            if (j < bodyVectors) {
                                v[k] = loadLast(body + j);
                                labelVectors[k] = loadLabels<T, L, true>(labelBody + j * VW);
                            }
                        }
#pragma unroll
                        for (uint32_t k = 0; k < kVecs; ++k) {
                            const uint32_t j = j0 + k * W;
                            if (j < bodyVectors) {
                                const LogitVector<T> x(v[k]);
                                Out<T, VW> out;
#pragma unroll
                                for (uint32_t e = 0; e < VW; ++e) {
                                    out.set(e, expf(x.at(e) - M) * factor - labelAt(labelVectors[k], e) * p.gradientScale);
                                }
                                out.store(gradientBody, j);
                            }
                        }
                    }
                }
                if (t == 0) {
                    for (uint32_t q = 0; q < edges; ++q) {
                        const uint32_t c = edgeAt(q);
                        rowGradient[c] = ThorLowPrecision::castToStorage<T>(expf(toF(rowLogits[c]) - M) * factor - toF(rowLabels[c]) * p.gradientScale);
                    }
                }
            }
            if (t == 0) storeLoss(p.loss, row, (Y * logf(S) - D) * p.lossScale);
        }
    }
}

}  // namespace DenseCrossEntropyDetail
}  // namespace ThorImplementation

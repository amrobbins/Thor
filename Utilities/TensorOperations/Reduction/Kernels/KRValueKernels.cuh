// The R / KR VALUE kernels with their loop (KR/KRSegments.h): Group, Split, its Finish, and Block. One text, compiled two ways:
//   with the library   KR.cu includes this file in its namespace: every reduction Thor runs by itself, and every contest
//   by NVRTC           CMake embeds it (KRValueText.h) and FusableKRSum.cpp takes a kernel of it by its name
//                      (Utilities/Expression/AnnotatedKernels.h), where what makes the reducer's input is fused into it, and
//                      what reads its output. The reduction's own contest has chosen the kernel and its shape before.
// The lines that start with //@stitch say where a kernel fetches its input, where it uses it and where it stores
// (KernelStitcher.h, "Annotations"). They are comments, so nvcc compiles the text without them.
//
// The FP32 loop is in each kernel's body, not in fp8KRAccumulateWords, because the stitcher reads annotations there only.
// It is that function's FP32 loop: with KR_SLOT 1 nvcc makes the same machine code of both (sm_89 and sm_120, patch 2482).
//
// Fused, a kernel is an FP32 sum: the values come from the kernels before it, in FP32 whatever dtype the tensor between
// them would have had. Rows and chunks are given as those of that FP32 tensor (4 bytes an element).

#ifdef __CUDACC_RTC__
// NVRTC has neither the standard library nor Thor's headers. What the kernels take of them, for the one form that is fused.
// The parameters the form does not use keep their places.
using uint32_t = unsigned int;
using uint64_t = unsigned long;
namespace std {
template <typename A, typename B> inline constexpr bool is_same_v = false;
template <typename A> inline constexpr bool is_same_v<A, A> = true;
}  // namespace std
namespace KR {
constexpr uint32_t KR_THREADS = 256;
}
using Fp8ExtremumFold = uint32_t;
using DataType = uint32_t;
using AdditiveFinalizeFp32 = uint32_t;
template <int FixedOp>
struct Fp8TypedReductionOp {
    static_assert(FixedOp == 0);
    __device__ __forceinline__ float identity() const { return 0.0f; }
    __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};
#endif

// Elements of a slot: what a thread takes at once, next to each other. The stitcher says how many where it fuses.
#ifndef THOR_STITCH_SLOT
#define THOR_STITCH_SLOT 1
#endif
constexpr uint32_t KR_SLOT = THOR_STITCH_SLOT;

// A slot's values: of one element a plain float (with an array of one, sm_89's Split and Block grew by 150 instructions).
template <uint32_t Slot>
struct KRSlotOf {
    float values[Slot];
};
template <uint32_t Slot>
struct KRSlotTypes {
    using type = KRSlotOf<Slot>;
};
template <>
struct KRSlotTypes<1> {
    using type = float;
};
template <uint32_t Slot>
using KRSlotValues = typename KRSlotTypes<Slot>::type;

__device__ __forceinline__ float& krSlotValue(float& values, uint32_t) { return values; }
template <uint32_t Slot>
__device__ __forceinline__ float& krSlotValue(KRSlotOf<Slot>& values, uint32_t element) {
    return values.values[element];
}

// Slot u of a step into the two accumulators: one element slots take turns, the elements of a wider one do.
template <typename Combine>
__device__ __forceinline__ void krCombineSlot(const Combine& combine, float value, uint32_t u, float& even, float& odd) {
    if ((u & 1U) == 0) {
        even = combine(even, value);
    } else {
        odd = combine(odd, value);
    }
}
template <typename Combine, uint32_t Slot>
__device__ __forceinline__ void krCombineSlot(const Combine& combine, const KRSlotOf<Slot>& slot, uint32_t, float& even, float& odd) {
#pragma unroll
    for (uint32_t e = 0; e < Slot; e += 2) {
        even = combine(even, slot.values[e]);
        odd = combine(odd, slot.values[e + 1]);
    }
}

constexpr uint32_t FP8_KR_UNROLL = 4;
constexpr uint32_t FP8_KR_WARP_LANES = 32;
constexpr uint32_t FP8_KR_WARPS = KR::KR_THREADS / FP8_KR_WARP_LANES;
static_assert(KR::KR_THREADS == 256 && FP8_KR_WARPS == 8);

// Byte offsets on the word grid (the input's misalignment `head` included).
struct Fp8KRSegmentBounds {
    uint64_t begin;
    uint64_t end;
    uint64_t row_begin;
};

__device__ __forceinline__ Fp8KRSegmentBounds fp8KRSegmentBounds(uint64_t segment,
                                                                 uint64_t chunks,
                                                                 uint64_t row_bytes,
                                                                 uint64_t chunk_bytes,
                                                                 uint32_t head) {
    const uint64_t row = chunks == 1 ? segment : segment / chunks;
    const uint64_t offset = (segment - row * chunks) * chunk_bytes;
    const uint64_t remaining = row_bytes - offset;
    const uint64_t length = remaining < chunk_bytes ? remaining : chunk_bytes;
    const uint64_t row_begin = static_cast<uint64_t>(head) + row * row_bytes;
    return {row_begin + offset, row_begin + offset + length, row_begin};
}

#ifndef __CUDACC_RTC__
template <typename InputT>
inline constexpr bool IS_F16_KR_INPUT = std::is_same_v<InputT, __half> || std::is_same_v<InputT, __nv_bfloat16>;

// The KR input element types: FP8 (four per word), FP32 (one per word) and FP16 / BF16 (two per word).
template <typename InputT>
inline constexpr bool IS_KR_INPUT =
    sizeof(InputT) == 1 || std::is_same_v<InputT, float> || IS_F16_KR_INPUT<InputT>;

// KR.cu defines these after it.
template <typename InputT, int FixedOp, int FixedInputTransform>
__device__ __forceinline__ void fp8KRAccumulateWords(const uint32_t* __restrict__ words, uint64_t first_word,
                                                     uint64_t word_end, uint64_t step, const Fp8KRSegmentBounds& bounds,
                                                     const Fp8ExtremumFold& fold, float& even, float& odd);
template <int FixedOp, int FixedInputTransform>
__device__ __forceinline__ float fp32KRDecodeWord(uint32_t word, const Fp8ExtremumFold& fold);
template <int FixedOp>
__device__ __forceinline__ void fp8KRStoreValue(void* output, DataType output_dtype, uint64_t index, float value,
                                                const Fp8ExtremumFold& fold, AdditiveFinalizeFp32 output_finalize,
                                                float output_scale);
#else
template <typename InputT>
inline constexpr bool IS_KR_INPUT = std::is_same_v<InputT, float>;

template <typename InputT, int FixedOp, int FixedInputTransform>
__device__ __forceinline__ void fp8KRAccumulateWords(const uint32_t*, uint64_t, uint64_t, uint64_t, const Fp8KRSegmentBounds&,
                                                     const Fp8ExtremumFold&, float&, float&) {}
template <int FixedOp, int FixedInputTransform>
__device__ __forceinline__ float fp32KRDecodeWord(uint32_t word, const Fp8ExtremumFold&) {
    return __uint_as_float(word);
}
template <int FixedOp>
__device__ __forceinline__ void fp8KRStoreValue(void* output, DataType, uint64_t index, float value, const Fp8ExtremumFold&,
                                                AdditiveFinalizeFp32, float output_scale) {
    static_cast<float*>(output)[index] = value * output_scale;
}
#endif

// Block-wide combine of one value per thread (warp shuffles, then warp 0 over the warp totals). Thread 0 gets the
// total. Every thread of the block must call it; `scratch` is reused only after a __syncthreads.
template <int FixedOp>
__device__ __forceinline__ float fp8KRBlockCombine(float value, float (&scratch)[FP8_KR_WARPS]) {
    const Fp8TypedReductionOp<FixedOp> combine{};
    for (uint32_t offset = FP8_KR_WARP_LANES / 2; offset != 0; offset >>= 1) {
        value = combine(value, __shfl_xor_sync(0xffffffffU, value, static_cast<int>(offset)));
    }
    const uint32_t warp = threadIdx.x / FP8_KR_WARP_LANES;
    if ((threadIdx.x % FP8_KR_WARP_LANES) == 0) scratch[warp] = value;
    __syncthreads();
    float total = combine.identity();
    if (threadIdx.x == 0) {
#pragma unroll
        for (uint32_t w = 0; w < FP8_KR_WARPS; ++w) total = combine(total, scratch[w]);
    }
    return total;
}

// ---- Group: G lanes per row. The loop bound is block-uniform, so every lane reaches the group shuffles.
template <typename InputT, int FixedOp, int FixedInputTransform>
__global__ void __launch_bounds__(KR::KR_THREADS) krValueGroupKernel(const uint32_t* __restrict__ words,
                                                                     uint32_t head,
                                                                     uint64_t rows,
                                                                     uint64_t row_bytes,
                                                                     uint32_t group_shift,
                                                                     Fp8ExtremumFold fold,
                                                                     void* output,
                                                                     DataType output_dtype,
                                                                     AdditiveFinalizeFp32 output_finalize,
                                                                     float output_scale) {
    static_assert(IS_KR_INPUT<InputT>);
    const Fp8TypedReductionOp<FixedOp> combine{};
    const uint32_t group_lanes = 1U << group_shift;
    const uint32_t lane = threadIdx.x & (group_lanes - 1U);
    const uint64_t group = threadIdx.x >> group_shift;
    const uint64_t groups_per_block = KR::KR_THREADS >> group_shift;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * groups_per_block;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * groups_per_block; base < rows; base += block_stride) {
        const uint64_t row = base + group;
        //@stitch early ;; row ;; * ;; lane == 0 && row < rows
        float even = combine.identity();
        float odd = combine.identity();
        if (row < rows) {
            const Fp8KRSegmentBounds bounds = fp8KRSegmentBounds(row, 1, row_bytes, row_bytes, head);
            if constexpr (std::is_same_v<InputT, float>) {
                const uint64_t first_word = (bounds.begin >> 2) + lane * KR_SLOT;
                const uint64_t word_end = (bounds.end + 3) >> 2;
                const uint64_t step = static_cast<uint64_t>(group_lanes) * KR_SLOT;
                for (uint64_t word = first_word; word < word_end; word += static_cast<uint64_t>(FP8_KR_UNROLL) * step) {
                    //@stitch hold ;; words ;; FP8_KR_UNROLL
                    uint32_t packed[FP8_KR_UNROLL];
                    //@stitch end
#pragma unroll
                    for (uint32_t u = 0; u < FP8_KR_UNROLL; ++u) {
                        const uint64_t w = word + static_cast<uint64_t>(u) * step;
                        //@stitch fetch ;; words ;; u ;; w < word_end ;; w
                        packed[u] = w < word_end ? __ldg(words + w) : 0U;
                        //@stitch end
                    }
#pragma unroll
                    for (uint32_t u = 0; u < FP8_KR_UNROLL; ++u) {
                        const uint64_t w = word + static_cast<uint64_t>(u) * step;
                        if (w < word_end) {
                            KRSlotValues<KR_SLOT> values;
                            //@stitch use ;; words ;; u ;; w ;; krSlotValue(values, *)
                            values = fp32KRDecodeWord<FixedOp, FixedInputTransform>(packed[u], fold);
                            //@stitch end
                            krCombineSlot(combine, values, u, even, odd);
                        }
                    }
                }
            } else {
                fp8KRAccumulateWords<InputT, FixedOp, FixedInputTransform>(words, (bounds.begin >> 2) + lane, (bounds.end + 3) >> 2,
                                                                           group_lanes, bounds, fold, even, odd);
            }
        }
        float total = combine(even, odd);
        for (uint32_t offset = group_lanes >> 1; offset != 0; offset >>= 1) {
            total = combine(total, __shfl_xor_sync(0xffffffffU, total, static_cast<int>(offset)));
        }
        if (lane == 0 && row < rows) {
            //@stitch store ;; output ;; row ;; (total * output_scale)
            fp8KRStoreValue<FixedOp>(output, output_dtype, row, total, fold, output_finalize, output_scale);
            //@stitch end
        }
    }
}

// ---- Split: one CTA per (row, chunk) writes the chunk's partial (MIN / MAX in the folded MIN domain); the finishing
// kernel gives each row one CTA, which combines the row's partials in chunk order (thread t takes chunks t, t + 256, ...,
// then the fixed block combine), unfolds, finalizes and stores once. No atomics; the result is deterministic.
template <typename InputT, int FixedOp, int FixedInputTransform>
__global__ void __launch_bounds__(KR::KR_THREADS) krValueSplitKernel(const uint32_t* __restrict__ words,
                                                                     uint32_t head,
                                                                     uint64_t rows,
                                                                     uint64_t row_bytes,
                                                                     uint64_t chunk_bytes,
                                                                     uint64_t chunks,
                                                                     Fp8ExtremumFold fold,
                                                                     float* __restrict__ partials) {
    static_assert(IS_KR_INPUT<InputT>);
    __shared__ float warp_totals[FP8_KR_WARPS];
    const Fp8TypedReductionOp<FixedOp> combine{};
    const uint64_t segments = rows * chunks;
    for (uint64_t segment = blockIdx.x; segment < segments; segment += gridDim.x) {
        const Fp8KRSegmentBounds bounds = fp8KRSegmentBounds(segment, chunks, row_bytes, chunk_bytes, head);
        float even = combine.identity();
        float odd = combine.identity();
        if constexpr (std::is_same_v<InputT, float>) {
            const uint64_t first_word = (bounds.begin >> 2) + threadIdx.x * KR_SLOT;
            const uint64_t word_end = (bounds.end + 3) >> 2;
            const uint64_t step = static_cast<uint64_t>(KR::KR_THREADS) * KR_SLOT;
            for (uint64_t word = first_word; word < word_end; word += static_cast<uint64_t>(FP8_KR_UNROLL) * step) {
                //@stitch hold ;; words ;; FP8_KR_UNROLL
                uint32_t packed[FP8_KR_UNROLL];
                //@stitch end
#pragma unroll
                for (uint32_t u = 0; u < FP8_KR_UNROLL; ++u) {
                    const uint64_t w = word + static_cast<uint64_t>(u) * step;
                    //@stitch fetch ;; words ;; u ;; w < word_end ;; w
                    packed[u] = w < word_end ? __ldg(words + w) : 0U;
                    //@stitch end
                }
#pragma unroll
                for (uint32_t u = 0; u < FP8_KR_UNROLL; ++u) {
                    const uint64_t w = word + static_cast<uint64_t>(u) * step;
                    if (w < word_end) {
                        KRSlotValues<KR_SLOT> values;
                        //@stitch use ;; words ;; u ;; w ;; krSlotValue(values, *)
                        values = fp32KRDecodeWord<FixedOp, FixedInputTransform>(packed[u], fold);
                        //@stitch end
                        krCombineSlot(combine, values, u, even, odd);
                    }
                }
            }
        } else {
            fp8KRAccumulateWords<InputT, FixedOp, FixedInputTransform>(words, (bounds.begin >> 2) + threadIdx.x, (bounds.end + 3) >> 2,
                                                                       KR::KR_THREADS, bounds, fold, even, odd);
        }
        const float chunk_total = fp8KRBlockCombine<FixedOp>(combine(even, odd), warp_totals);
        if (threadIdx.x == 0) partials[segment] = chunk_total;
        __syncthreads();  // warp_totals is rewritten by the next segment
    }
}

// ---- Finish: the Split kernel's, one CTA per row over its partials.
template <int FixedOp>
__global__ void __launch_bounds__(KR::KR_THREADS) krValueFinishKernel(const float* __restrict__ partials,
                                                                     uint64_t rows,
                                                                     uint64_t chunks,
                                                                     Fp8ExtremumFold fold,
                                                                     void* output,
                                                                     DataType output_dtype,
                                                                     AdditiveFinalizeFp32 output_finalize,
                                                                     float output_scale) {
    __shared__ float warp_totals[FP8_KR_WARPS];
    const Fp8TypedReductionOp<FixedOp> combine{};
    constexpr uint64_t Threads = KR::KR_THREADS;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        //@stitch early ;; row ;; * ;; threadIdx.x == 0
        const float* row_partials = partials + row * chunks;
        float a = combine.identity();
        float b = combine.identity();
        uint64_t chunk = threadIdx.x;
        for (; chunk + 3 * Threads < chunks; chunk += 4 * Threads) {
            const float x0 = row_partials[chunk];
            const float x1 = row_partials[chunk + Threads];
            const float x2 = row_partials[chunk + 2 * Threads];
            const float x3 = row_partials[chunk + 3 * Threads];
            a = combine(combine(a, x0), x2);
            b = combine(combine(b, x1), x3);
        }
        for (; chunk < chunks; chunk += Threads) a = combine(a, row_partials[chunk]);
        const float row_total = fp8KRBlockCombine<FixedOp>(combine(a, b), warp_totals);
        if (threadIdx.x == 0) {
            //@stitch store ;; output ;; row ;; (row_total * output_scale)
            fp8KRStoreValue<FixedOp>(output, output_dtype, row, row_total, fold, output_finalize, output_scale);
            //@stitch end
        }
        __syncthreads();
    }
}

// ---- Block: one CTA per whole row, stored directly (the Split partial kernel's mapping with one chunk, no
// scratch, no finishing launch).
template <typename InputT, int FixedOp, int FixedInputTransform>
__global__ void __launch_bounds__(KR::KR_THREADS) krValueBlockKernel(const uint32_t* __restrict__ words,
                                                                     uint32_t head,
                                                                     uint64_t rows,
                                                                     uint64_t row_bytes,
                                                                     Fp8ExtremumFold fold,
                                                                     void* output,
                                                                     DataType output_dtype,
                                                                     AdditiveFinalizeFp32 output_finalize,
                                                                     float output_scale) {
    static_assert(IS_KR_INPUT<InputT>);
    __shared__ float warp_totals[FP8_KR_WARPS];
    const Fp8TypedReductionOp<FixedOp> combine{};
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        //@stitch early ;; row ;; * ;; threadIdx.x == 0
        const Fp8KRSegmentBounds bounds = fp8KRSegmentBounds(row, 1, row_bytes, row_bytes, head);
        float even = combine.identity();
        float odd = combine.identity();
        if constexpr (std::is_same_v<InputT, float>) {
            const uint64_t first_word = (bounds.begin >> 2) + threadIdx.x * KR_SLOT;
            const uint64_t word_end = (bounds.end + 3) >> 2;
            const uint64_t step = static_cast<uint64_t>(KR::KR_THREADS) * KR_SLOT;
            for (uint64_t word = first_word; word < word_end; word += static_cast<uint64_t>(FP8_KR_UNROLL) * step) {
                //@stitch hold ;; words ;; FP8_KR_UNROLL
                uint32_t packed[FP8_KR_UNROLL];
                //@stitch end
#pragma unroll
                for (uint32_t u = 0; u < FP8_KR_UNROLL; ++u) {
                    const uint64_t w = word + static_cast<uint64_t>(u) * step;
                    //@stitch fetch ;; words ;; u ;; w < word_end ;; w
                    packed[u] = w < word_end ? __ldg(words + w) : 0U;
                    //@stitch end
                }
#pragma unroll
                for (uint32_t u = 0; u < FP8_KR_UNROLL; ++u) {
                    const uint64_t w = word + static_cast<uint64_t>(u) * step;
                    if (w < word_end) {
                        KRSlotValues<KR_SLOT> values;
                        //@stitch use ;; words ;; u ;; w ;; krSlotValue(values, *)
                        values = fp32KRDecodeWord<FixedOp, FixedInputTransform>(packed[u], fold);
                        //@stitch end
                        krCombineSlot(combine, values, u, even, odd);
                    }
                }
            }
        } else {
            fp8KRAccumulateWords<InputT, FixedOp, FixedInputTransform>(words, (bounds.begin >> 2) + threadIdx.x, (bounds.end + 3) >> 2,
                                                                       KR::KR_THREADS, bounds, fold, even, odd);
        }
        const float row_total = fp8KRBlockCombine<FixedOp>(combine(even, odd), warp_totals);
        if (threadIdx.x == 0) {
            //@stitch store ;; output ;; row ;; (row_total * output_scale)
            fp8KRStoreValue<FixedOp>(output, output_dtype, row, row_total, fold, output_finalize, output_scale);
            //@stitch end
        }
        __syncthreads();  // warp_totals is rewritten by the next row
    }
}

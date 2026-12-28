// Thor's joined reduction kernel: up to three separate runs of reduced axes of a dense tensor in one pass
// (Joined/JoinedReduction.h says which reductions it covers, and launches it). A sum over the 2s of [N, H, 2, W, 2, C] is
// one launch that reads its input once and writes its output once, where a pass a run writes and reads a tensor between.
//
// CUDA text for NVRTC, not compiled with the library: CMake embeds this file (JoinedReductionText.h), and the kernel is
// taken by its name and template arguments (Utilities/Expression/AnnotatedKernels.h). The lines that start with //@stitch
// say where it loads and stores (KernelStitcher.h, "Annotations"): comments, where it runs alone.
//
// It follows ChannelSlots.cuh in the text (ChannelSlotKernels.h), whose toFloat and fromFloat convert one value. NVRTC has
// no standard library.
//
// The input is [k0, R0, k1, R1, k2, R2, inner], the output [k0, k1, k2, inner]; a run that a reduction does not have is 1
// long. A thread has one slot of the output: E elements next to each other along `inner`, at most 16 bytes of either tensor.
// It loads the R0 * R1 * R2 slots of the input that reduce into it, Ahead of them in flight, reduces them in FP32 and stores
// once. The factors are template arguments, so where a slot's inputs are is arithmetic the compiler folds.

struct JoinedGeometry {
    unsigned long long outputs;  // slots of the output, less than 2^32
    uint32_t kept1;
    uint32_t kept2;
    uint32_t slots;  // of `inner`
    float divisor;   // the finalizer's, where it divides
    float output_scale;
};

// One value and two of a type, from and to floats.
#if defined(THOR_ROUNDING_WITH_FP8)
__device__ __forceinline__ float toFloat(__nv_fp8_e4m3 value) { return static_cast<float>(value); }
__device__ __forceinline__ float toFloat(__nv_fp8_e5m2 value) { return static_cast<float>(value); }
template <>
__device__ __forceinline__ __nv_fp8_e4m3 fromFloat<__nv_fp8_e4m3>(float value) {
    return thor::rounding::toE4m3(value);
}
template <>
__device__ __forceinline__ __nv_fp8_e5m2 fromFloat<__nv_fp8_e5m2>(float value) {
    return thor::rounding::toE5m2(value);
}
#endif

template <typename T>
struct PairOf;
template <>
struct PairOf<float> {
    using type = float2;
    static __device__ __forceinline__ float2 toFloats(float2 pair) { return pair; }
    static __device__ __forceinline__ float2 fromFloats(float x, float y) {
        float2 pair;
        pair.x = x;
        pair.y = y;
        return pair;
    }
};
#if defined(THOR_ROUNDING_WITH_FP16)
template <>
struct PairOf<__half> {
    using type = __half2;
    static __device__ __forceinline__ float2 toFloats(__half2 pair) { return __half22float2(pair); }
    static __device__ __forceinline__ __half2 fromFloats(float x, float y) { return thor::rounding::toFp16x2(x, y); }
};
#endif
#if defined(THOR_ROUNDING_WITH_BF16)
template <>
struct PairOf<__nv_bfloat16> {
    using type = __nv_bfloat162;
    static __device__ __forceinline__ float2 toFloats(__nv_bfloat162 pair) { return __bfloat1622float2(pair); }
    static __device__ __forceinline__ __nv_bfloat162 fromFloats(float x, float y) { return thor::rounding::toBf16x2(x, y); }
};
#endif
#if defined(THOR_ROUNDING_WITH_FP8)
template <>
struct PairOf<__nv_fp8_e4m3> {
    using type = __nv_fp8x2_e4m3;
    static __device__ __forceinline__ float2 toFloats(__nv_fp8x2_e4m3 pair) { return static_cast<float2>(pair); }
    static __device__ __forceinline__ __nv_fp8x2_e4m3 fromFloats(float x, float y) { return thor::rounding::toE4m3x2(x, y); }
};
template <>
struct PairOf<__nv_fp8_e5m2> {
    using type = __nv_fp8x2_e5m2;
    static __device__ __forceinline__ float2 toFloats(__nv_fp8x2_e5m2 pair) { return static_cast<float2>(pair); }
    static __device__ __forceinline__ __nv_fp8x2_e5m2 fromFloats(float x, float y) { return thor::rounding::toE5m2x2(x, y); }
};
#endif

// What a slot is loaded and stored as: one access of its bytes.
template <int Bytes>
struct WordOf;
template <>
struct WordOf<1> {
    using type = unsigned char;
};
template <>
struct WordOf<2> {
    using type = unsigned short;
};
template <>
struct WordOf<4> {
    using type = uint32_t;
};
template <>
struct WordOf<8> {
    using type = uint2;
};
template <>
struct WordOf<16> {
    using type = uint4;
};
template <typename T, int E>
using SlotWord = typename WordOf<E * static_cast<int>(sizeof(T))>::type;

template <typename T, int E>
__device__ __forceinline__ void wordToFloats(const SlotWord<T, E>& word, float* values) {
    if constexpr (E == 1) {
        values[0] = toFloat(*reinterpret_cast<const T*>(&word));
    } else {
        const typename PairOf<T>::type* const pairs = reinterpret_cast<const typename PairOf<T>::type*>(&word);
#pragma unroll
        for (int k = 0; k < E / 2; ++k) {
            const float2 pair = PairOf<T>::toFloats(pairs[k]);
            values[2 * k] = pair.x;
            values[2 * k + 1] = pair.y;
        }
    }
}
template <typename T, int E>
__device__ __forceinline__ SlotWord<T, E> floatsToWord(const float* values) {
    SlotWord<T, E> word;
    if constexpr (E == 1) {
        *reinterpret_cast<T*>(&word) = fromFloat<T>(values[0]);
    } else {
        typename PairOf<T>::type* const pairs = reinterpret_cast<typename PairOf<T>::type*>(&word);
#pragma unroll
        for (int k = 0; k < E / 2; ++k)
            pairs[k] = PairOf<T>::fromFloats(values[2 * k], values[2 * k + 1]);
    }
    return word;
}

// The operation, by the numbers of ReductionStageInputTransform, ReductionStageCombine and ReductionStageFinalize
// (StageSemantics.h), as the reducer's other kernels compute it (ScalarOps.cuh, ReductionOperation.cuh).
template <int Transform>
__device__ __forceinline__ float transformed(float value) {
    if constexpr (Transform == 1) return fabsf(value);
    if constexpr (Transform == 2) return value * value;
    return value;
}
template <int Combine>
__device__ __forceinline__ float identityOf() {
    if constexpr (Combine == 0) return 0.0f;
    if constexpr (Combine == 1) return 1.0f;
    const unsigned int bits = Combine == 2 ? 0x7F800000U : 0xFF800000U;  // infinity, and minus infinity
    return *reinterpret_cast<const float*>(&bits);
}
// A NaN on either side is the result.
template <int Combine>
__device__ __forceinline__ float combined(float a, float b) {
    if constexpr (Combine == 0) return a + b;
    if constexpr (Combine == 1) return a * b;
#ifdef __CUDA_ARCH__
    float result;
    if constexpr (Combine == 2) asm("min.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    if constexpr (Combine == 3) asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
#else
    if (a != a) return a;
    if (b != b) return b;
    return Combine == 2 ? (a < b ? a : b) : (a > b ? a : b);
#endif
}
template <int Finalize>
__device__ __forceinline__ float finalized(float value, float divisor) {
    if constexpr (Finalize == 1) return value / divisor;
    if constexpr (Finalize == 2) return sqrtf(value);
    return value;
}

template <typename TIn, typename TOut, int E, int R0, int R1, int R2, int Transform, int Combine, int Finalize, int Ahead>
__global__ void __launch_bounds__(256) joinedReduction(const void* __restrict__ input, void* __restrict__ output, JoinedGeometry g) {
    const unsigned long long id = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= g.outputs) return;
    uint32_t rest = static_cast<uint32_t>(id);
    const uint32_t v = rest % g.slots;
    rest /= g.slots;
    const uint32_t a2 = rest % g.kept2;
    rest /= g.kept2;
    const uint32_t a1 = rest % g.kept1, a0 = rest / g.kept1;
    // The input's slots from one position of a reduced run to the next.
    const unsigned long long step2 = g.slots;
    const unsigned long long step1 = step2 * R2 * g.kept2;
    const unsigned long long step0 = step1 * R1 * g.kept1;
    const unsigned long long first = a0 * (step0 * R0) + a1 * (step1 * R1) + a2 * (step2 * R2) + v;
    //@stitch early ;; id * E ;; *

    float reduced[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        reduced[e] = identityOf<Combine>();
    constexpr int Factor = R0 * R1 * R2;
    constexpr bool Whole = Factor % Ahead == 0;  // else the last step has fewer slots
#pragma unroll 1
    for (int done = 0; done < Factor; done += Ahead) {
        //@stitch hold ;; input ;; Ahead
        SlotWord<TIn, E> held[Ahead];
        //@stitch end
#pragma unroll
        for (int u = 0; u < Ahead; ++u) {
            const int r = done + u;
            const unsigned long long slot = first + static_cast<uint32_t>(r / (R1 * R2)) * step0 + static_cast<uint32_t>(r / R2 % R1) * step1 + static_cast<uint32_t>(r % R2) * step2;
            //@stitch fetch ;; input ;; u ;; Whole || r < Factor ;; slot * E
            if (Whole || r < Factor) held[u] = static_cast<const SlotWord<TIn, E>*>(input)[slot];
            //@stitch end
        }
#pragma unroll
        for (int u = 0; u < Ahead; ++u) {
            const int r = done + u;
            const unsigned long long slot = first + static_cast<uint32_t>(r / (R1 * R2)) * step0 + static_cast<uint32_t>(r / R2 % R1) * step1 + static_cast<uint32_t>(r % R2) * step2;
            if (Whole || r < Factor) {
                float values[E];
                //@stitch use ;; input ;; u ;; slot * E ;; values[*]
                wordToFloats<TIn, E>(held[u], values);
                //@stitch end
#pragma unroll
                for (int e = 0; e < E; ++e)
                    reduced[e] = combined<Combine>(reduced[e], transformed<Transform>(values[e]));
            }
        }
    }
#pragma unroll
    for (int e = 0; e < E; ++e)
        reduced[e] = finalized<Finalize>(reduced[e], g.divisor) * g.output_scale;
    //@stitch store ;; output ;; id * E ;; reduced[*]
    static_cast<SlotWord<TOut, E>*>(output)[id] = floatsToWord<TOut, E>(reduced);
    //@stitch end
}

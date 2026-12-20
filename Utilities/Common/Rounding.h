
// Thor's rounding rules: every narrowing of a float value into FP16, BF16, FP8 E4M3 or FP8 E5M2 storage, round to
// nearest or stochastically, one value at a time or in the pairs and quads the GPU converts in one instruction.
//
// One definition for all of Thor. The same text is compiled by nvcc (compiled kernels), by the host compiler (CPU code)
// and by NVRTC (every JIT kernel: compileToLtoIr hands it to NVRTC as "thor/Rounding.h", embedded in the library at
// build time). So it includes only what NVRTC has, CUDA's fp16 / bf16 / fp8 headers, and uses no standard library.
//
// The rules are the GPU's: each is defined by the hardware conversion, and the host path gives the same bits (pinned by
// benchmarks/RoundingExhaustiveTest.cu over all 2^32 FP32 inputs).
// - FP32 -> FP16 / BF16: round to nearest even, overflow to +/-inf, subnormals kept, NaN to the canonical NaN.
// - FP32 -> E4M3 / E5M2: round to nearest even, satfinite (overflow and +/-inf to +/-max finite), NaN to NaN.
// - FP16 -> E4M3 / E5M2: one rounding from FP16 (the hardware converts FP16 directly; through FP32 is the same bits).
// - FP64 -> any of them: FP64 -> FP32 rounded to nearest, then the FP32 rule. That rounds twice: a double just off a
//   value that FP32 rounds onto a tie can land one step from the nearest target value. Accepted: every conversion then
//   starts from the hardware's FP32 one, and narrowing FP64 straight to 16 bits or fewer is a strange thing to do.
// - Stochastic rounding (below): from FP32 only. A double rounds to FP32 first, which moves it by at most half an FP32
//   step, a 1/131072 part of a BF16 step: below the 1/65536 resolution of the rounding's own random bits.
// Every device conversion is a cvt in inline PTX (CUDA's intrinsics are, and toFp32 below), so compiler flags such as
// -ftz=true / --use_fast_math cannot flush its subnormals. Integers are not here: Thor's float -> integer rule is
// ThorLowPrecision::toIntegerSaturating (LowPrecisionFloat.h).
//
// Stochastic rounding. The PTX definition (.rs, cvt.rs.*): random bits are added to the mantissa bits being discarded,
// and the carry out decides whether the result rounds away from zero or toward it. The software path here is exactly
// that, so on the architectures with the instruction (THOR_HAS_CVT_RS: B200 / B300, the sm_100a / sm_103a targets) the
// instruction replaces it with the same bits. A value's random bits are a hash of its own bits and the update's 32-bit
// seed (stochasticRandomWord); a target taking R random bits takes the hash's top R. Per target:
// - BF16: 16 random bits, the 16 discarded bits of the FP32 encoding (BF16 is its upper half), normal or subnormal.
//   Overflow carries into the exponent: +/-inf, as rounding to nearest gives. Fully stated by the PTX ISA.
// - FP16: 13 random bits (cvt.rs.f16x2: the 13 low bits of each half), the 13 discarded bits of a normal result.
//   Overflow gives +/-inf.
// - E4M3 / E5M2: kFp8StochasticBits (16) random bits, satfinite. The PTX ISA's text gives the x4 form's upper 16 rbits
//   to its operands a and b and the lower 16 to e and f; the per-operand detail is in a figure. Read literally, each
//   pair of operands shares its 16 bits, so Thor puts one value in a and one in e and leaves b and f zero: each value
//   then has 16 bits of its own. If the hardware instead gives each operand 8 bits (a the top 8), that is 8 bits of
//   each value's own word: kFp8StochasticBits becomes 8 and nothing else changes.
// - A result past the normal range (FP16 / FP8 subnormals) discards more bits than there are random bits: the random
//   bits are taken to line up under the most significant discarded bits, the rest truncated. The PTX text doesn't say.
// FP16 and FP8 are not yet checked against the instruction (no B200 / B300 has run the exhaustive test). If one
// disagrees, the fix is here: the software rule is changed to the instruction's.
// Infinities and NaNs round as they do to nearest.
//
// Stochastic stores call to*Stochastic, which rounds stochastically or to nearest as Thor's setting says for that target
// (RoundingSetting.h); see "Stochastic rounding, as Thor's setting says" below.//
// Sections. The file is a common part and one section per format (FP16, BF16, FP8), each with its own include guard and
// each including only its own CUDA header, so a JIT kernel parses only the formats it uses (cuda_bf16.h and cuda_fp8.h
// roughly double an FP16 kernel's NVRTC time). Host and nvcc code get every section. A JIT source selects formats by
// defining THOR_ROUNDING_SELECTED and THOR_ROUNDING_WITH_FP16 / _BF16 / _FP8 before an #include "thor/Rounding.h"
// (thor::rounding::jitInclude in RoundingSource.h writes these lines); FP8 brings FP16 (FP8 converts from __half).
// Including the file again with another format adds that section, so each emitter can include what it needs.


#ifndef THOR_UTILITIES_COMMON_ROUNDING_COMMON_H
#define THOR_UTILITIES_COMMON_ROUNDING_COMMON_H

#if !defined(__CUDACC_RTC__)
#include <cuda_runtime_api.h>  // __host__ / __device__ for host compilers (NVRTC and nvcc define them themselves)
#endif

// The architectures whose PTX has cvt.rs (PTX ISA 8.7): the arch-specific sm_100a, sm_103a and sm_107a targets.
// architectureHasStochasticRounding below is the same list, for choosing the JIT's target; keep the two together.
#if defined(__CUDA_ARCH__) && \
    (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM107_ALL))
#define THOR_HAS_CVT_RS 1
#else
#define THOR_HAS_CVT_RS 0
#endif

namespace thor::rounding {

// Compute capabilities whose arch-specific target ("a") has cvt.rs: the JIT compiles for compute_<major><minor>a there.
__host__ __device__ constexpr bool architectureHasStochasticRounding(int major, int minor) {
    return major == 10 && (minor == 0 || minor == 3 || minor == 7);
}

// Random bits a target takes per value. FP8's is this file's one unconfirmed constant (see above).
inline constexpr int kBf16StochasticBits = 16;
inline constexpr int kFp16StochasticBits = 13;
inline constexpr int kFp8StochasticBits = 16;

inline __host__ __device__ unsigned int floatBits(float x) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    unsigned int bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    return bits;
#endif
}

inline __host__ __device__ float floatOfBits(unsigned int bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float x;
    __builtin_memcpy(&x, &bits, sizeof(x));
    return x;
#endif
}

// FP64 -> FP32, rounded to nearest, subnormals kept whatever the compiler's flush-to-zero setting.
inline __host__ __device__ float toFp32(double x) {
#ifdef __CUDA_ARCH__
    float result;
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(result) : "d"(x));
    return result;
#else
    return static_cast<float>(x);
#endif
}

// A value's 32 random bits for stochastic rounding: a hash of its bits and the seed. The same value and seed give the
// same bits in every kernel, the host, and every run; the seed changes every update.
inline __host__ __device__ unsigned int stochasticRandomWord(float x, unsigned int seed) {
    unsigned int h = (floatBits(x) ^ seed) * 0x9E3779B1U;
    h = (h ^ (h >> 15)) * 0x85EBCA77U;
    return h;
}

namespace detail {

// A finite FP32 value's bits, stochastically rounded to a narrow format of M mantissa bits, exponent bias Bias, largest
// normal exponent field MaxField, largest finite magnitude MaxFinite and overflow result Overflow (inf, or MaxFinite
// when satfinite), Width bits wide; random holds R random bits. Returns the format's bits.
template <int M, int Bias, int MaxField, unsigned int MaxFinite, unsigned int Overflow, int Width, int R>
inline __host__ __device__ unsigned int stochasticNarrowBits(unsigned int bits, unsigned int random) {
    static_assert(23 - M >= R, "a normal result discards at least R bits");
    const unsigned int sign = (bits >> 31) << (Width - 1);
    const unsigned int magnitude = bits & 0x7FFFFFFFU;
    const int field = static_cast<int>(magnitude >> 23);
    // An FP32 subnormal is below 2^-126, far under half the smallest subnormal of FP16 (2^-25) and of both FP8s: its
    // random window is all zeros, so it rounds to zero.
    if (field == 0)
        return sign;
    const int exponent = field - 127;
    if (exponent + Bias > MaxField)
        return sign | Overflow;  // at or past twice the largest normal binade: no finite value is reachable
    constexpr int kMinExponent = 1 - Bias;
    const unsigned int significand = (magnitude & 0x7FFFFFU) | 0x800000U;
    // The bits discarded below the result's last place: 23 - M for a normal result, more below the normal range.
    const int discarded = (exponent < kMinExponent ? kMinExponent - exponent : 0) + (23 - M);
    const unsigned int kept = discarded < 32 ? significand >> discarded : 0U;
    const int windowShift = discarded - R;
    const unsigned int window = windowShift < 32 ? (significand >> windowShift) & ((1U << R) - 1U) : 0U;
    const unsigned int count = kept + ((window + random) >> R);  // in units of the result's last place
    // Below the normal range the encoding is the count itself (1 << M is the smallest normal); within it the count
    // runs from 1 << M to 2 << M, and 2 << M carries into the next exponent.
    unsigned int result = exponent < kMinExponent ? count : (static_cast<unsigned int>(exponent + Bias) << M) + count - (1U << M);
    if (result > MaxFinite)
        result = Overflow;
    return sign | result;
}

inline __host__ __device__ bool isFinite(unsigned int bits) { return (bits & 0x7F800000U) != 0x7F800000U; }

// Each target's random bits from a value's random word.
inline __host__ __device__ unsigned int bf16RandomBits(unsigned int word) { return word >> (32 - kBf16StochasticBits); }
inline __host__ __device__ unsigned int fp16RandomBits(unsigned int word) { return word >> (32 - kFp16StochasticBits); }
inline __host__ __device__ unsigned int fp8RandomBits(unsigned int word) { return word >> (32 - kFp8StochasticBits); }

}  // namespace detail

// ---- Stochastic rounding, as Thor's setting says ----
// Thor's stochastic-rounding setting (RoundingSetting.h: setStochasticRounding, per dtype; BF16, E4M3 and E5M2 on by
// default, FP16 off) decides, per target, whether a store that accumulates rounds stochastically or to nearest. Such a
// store (optimizer weights, accumulating optimizer state: a value read back, updated and stored again, where updates
// under half a step would be lost rounded to nearest) calls to*Stochastic and nothing else; every other store rounds to
// nearest (toBf16 etc.) whatever the setting. seed: the update's 32-bit seed word. FP32 only: round a double with
// toFp32 first.
//
// Each to*Stochastic has three ways in, by where the code is compiled:
// - JIT kernels: to*Stochastic(x, seed), decided at the kernel's compile time. compileToLtoIr defines
//   THOR_STOCHASTIC_ROUNDING_SETTING and THOR_STOCHASTIC_ROUNDING_<TARGET> (0 or 1) from the signature's setting
//   (EquationSignature::stochastic_rounding, taken when the signature is built and part of every JIT cache key), so no
//   element pays for the decision, and a kernel keeps the rounding it was compiled with.
// - Host code: to*Stochastic(x, seed), which reads the setting when called.
// - Compiled (nvcc) kernels: to*Stochastic<S>(x, seed). They are built before the setting is known, so the launching
//   code instantiates both and chooses with usesStochasticRounding(dtype). The plain form is host-only there, so a
//   compiled kernel can't take it by mistake.
// The three give the same bits for the same setting.

// The setting's bits, as RoundingSetting.h and EquationSignature::stochastic_rounding hold it.
inline constexpr unsigned int kStochasticRoundingBf16 = 1U << 0;
inline constexpr unsigned int kStochasticRoundingFp16 = 1U << 1;
inline constexpr unsigned int kStochasticRoundingE4m3 = 1U << 2;
inline constexpr unsigned int kStochasticRoundingE5m2 = 1U << 3;
inline constexpr unsigned int kStochasticRoundingDefault = kStochasticRoundingBf16 | kStochasticRoundingE4m3 | kStochasticRoundingE5m2;

#if defined(THOR_STOCHASTIC_ROUNDING_SETTING)
#if !defined(THOR_STOCHASTIC_ROUNDING_BF16) || !defined(THOR_STOCHASTIC_ROUNDING_FP16) || \
    !defined(THOR_STOCHASTIC_ROUNDING_E4M3) || !defined(THOR_STOCHASTIC_ROUNDING_E5M2)
#error "THOR_STOCHASTIC_ROUNDING_SETTING needs THOR_STOCHASTIC_ROUNDING_BF16, _FP16, _E4M3 and _E5M2 (each 0 or 1)"
#endif
#elif !defined(__CUDACC_RTC__)
// Host code: the setting when called (RoundingSetting.cpp holds it).
unsigned int stochasticRoundingSetting();
#endif

}  // namespace thor::rounding

#endif  // THOR_UTILITIES_COMMON_ROUNDING_COMMON_H


// ==== FP16 ====
#if (!defined(THOR_ROUNDING_SELECTED) || defined(THOR_ROUNDING_WITH_FP16) || defined(THOR_ROUNDING_WITH_FP8)) && !defined(THOR_UTILITIES_COMMON_ROUNDING_FP16_H)
#define THOR_UTILITIES_COMMON_ROUNDING_FP16_H

#include <cuda_fp16.h>

namespace thor::rounding {

// ---- Round to nearest ----

inline __host__ __device__ __half toFp16(float x) { return __float2half_rn(x); }

inline __host__ __device__ __half toFp16(double x) { return toFp16(toFp32(x)); }

// Pairs in memory order: x0 is the element at the lower address (the low bits, .x of a pair).
inline __host__ __device__ __half2 toFp16x2(float x0, float x1) { return __floats2half2_rn(x0, x1); }

inline __host__ __device__ __half2 toFp16x2(float2 x) { return toFp16x2(x.x, x.y); }

namespace detail {

// ---- Stochastic rounding: the software rule ----

inline __host__ __device__ unsigned short fp16StochasticBits(float x, unsigned int random) {
    const unsigned int bits = floatBits(x);
    if (!isFinite(bits))
        return __half_as_ushort(toFp16(x));
    return static_cast<unsigned short>(stochasticNarrowBits<10, 15, 30, 0x7BFFU, 0x7C00U, 16, kFp16StochasticBits>(bits, random));
}

inline __host__ __device__ unsigned int fp16x2StochasticBits(float x0, float x1, unsigned int r0, unsigned int r1) {
#if THOR_HAS_CVT_RS
    unsigned int d;
    asm("cvt.rs.f16x2.f32 %0, %1, %2, %3;" : "=r"(d) : "f"(x1), "f"(x0), "r"((r1 << 16) | r0));
    return d;
#else
    return static_cast<unsigned int>(fp16StochasticBits(x0, r0)) | (static_cast<unsigned int>(fp16StochasticBits(x1, r1)) << 16);
#endif
}

// ---- Stochastic rounding: the rule, every time (code calls to*Stochastic below) ----

inline __host__ __device__ __half2 toFp16x2StochasticRule(float x0, float x1, unsigned int seed) {
    const unsigned int bits = detail::fp16x2StochasticBits(x0, x1, detail::fp16RandomBits(stochasticRandomWord(x0, seed)),
                                                          detail::fp16RandomBits(stochasticRandomWord(x1, seed)));
    return __half2(__ushort_as_half(static_cast<unsigned short>(bits)), __ushort_as_half(static_cast<unsigned short>(bits >> 16)));
}

inline __host__ __device__ __half toFp16StochasticRule(float x, unsigned int seed) {
    const unsigned int random = detail::fp16RandomBits(stochasticRandomWord(x, seed));
    return __ushort_as_half(static_cast<unsigned short>(detail::fp16x2StochasticBits(x, 0.0f, random, 0U)));
}

}  // namespace detail

// ---- Stochastic rounding, as Thor's setting says ----
// Compiled kernels (and anywhere the choice is already made): S true rounds stochastically, false to nearest.
template <bool S>
inline __host__ __device__ __half toFp16Stochastic(float x, unsigned int seed) {
    if constexpr (S)
        return detail::toFp16StochasticRule(x, seed);
    else
        return toFp16(x);
}

template <bool S>
inline __host__ __device__ __half2 toFp16x2Stochastic(float x0, float x1, unsigned int seed) {
    if constexpr (S)
        return detail::toFp16x2StochasticRule(x0, x1, seed);
    else
        return toFp16x2(x0, x1);
}

template <bool S>
__host__ __device__ __half toFp16Stochastic(double, unsigned int) = delete;

#if defined(THOR_STOCHASTIC_ROUNDING_SETTING)
// JIT kernels: the setting compiled in.
inline __device__ __half toFp16Stochastic(float x, unsigned int seed) {
    return toFp16Stochastic<(THOR_STOCHASTIC_ROUNDING_FP16 != 0)>(x, seed);
}

inline __device__ __half2 toFp16x2Stochastic(float x0, float x1, unsigned int seed) {
    return toFp16x2Stochastic<(THOR_STOCHASTIC_ROUNDING_FP16 != 0)>(x0, x1, seed);
}
#elif !defined(__CUDACC_RTC__)
// Host code: the setting when called.
inline __host__ __half toFp16Stochastic(float x, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingFp16) != 0 ? toFp16Stochastic<true>(x, seed) : toFp16Stochastic<false>(x, seed);
}

inline __host__ __half2 toFp16x2Stochastic(float x0, float x1, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingFp16) != 0 ? toFp16x2Stochastic<true>(x0, x1, seed) : toFp16x2Stochastic<false>(x0, x1, seed);
}
#endif

#if defined(THOR_STOCHASTIC_ROUNDING_SETTING) || !defined(__CUDACC_RTC__)
__host__ __device__ __half toFp16Stochastic(double, unsigned int) = delete;
#endif

}  // namespace thor::rounding

#endif  // THOR_UTILITIES_COMMON_ROUNDING_FP16_H


// ==== BF16 ====
#if (!defined(THOR_ROUNDING_SELECTED) || defined(THOR_ROUNDING_WITH_BF16)) && !defined(THOR_UTILITIES_COMMON_ROUNDING_BF16_H)
#define THOR_UTILITIES_COMMON_ROUNDING_BF16_H

#include <cuda_bf16.h>

namespace thor::rounding {

// ---- Round to nearest ----

inline __host__ __device__ __nv_bfloat16 toBf16(float x) { return __float2bfloat16_rn(x); }

inline __host__ __device__ __nv_bfloat16 toBf16(double x) { return toBf16(toFp32(x)); }

// Pairs in memory order: x0 is the element at the lower address (the low bits, .x of a pair).
inline __host__ __device__ __nv_bfloat162 toBf16x2(float x0, float x1) { return __floats2bfloat162_rn(x0, x1); }

inline __host__ __device__ __nv_bfloat162 toBf16x2(float2 x) { return toBf16x2(x.x, x.y); }

namespace detail {

// ---- Stochastic rounding: the software rule ----

inline __host__ __device__ unsigned short bf16StochasticBits(float x, unsigned int random) {
    const unsigned int bits = floatBits(x);
    if (!isFinite(bits))
        return __bfloat16_as_ushort(toBf16(x));
    return static_cast<unsigned short>((bits + random) >> 16);
}

inline __host__ __device__ unsigned int bf16x2StochasticBits(float x0, float x1, unsigned int r0, unsigned int r1) {
#if THOR_HAS_CVT_RS
    unsigned int d;
    asm("cvt.rs.bf16x2.f32 %0, %1, %2, %3;" : "=r"(d) : "f"(x1), "f"(x0), "r"((r1 << 16) | r0));
    return d;
#else
    return static_cast<unsigned int>(bf16StochasticBits(x0, r0)) | (static_cast<unsigned int>(bf16StochasticBits(x1, r1)) << 16);
#endif
}

// ---- Stochastic rounding: the rule, every time (code calls to*Stochastic below) ----

inline __host__ __device__ __nv_bfloat162 toBf16x2StochasticRule(float x0, float x1, unsigned int seed) {
    const unsigned int bits = detail::bf16x2StochasticBits(x0, x1, detail::bf16RandomBits(stochasticRandomWord(x0, seed)),
                                                          detail::bf16RandomBits(stochasticRandomWord(x1, seed)));
    return __nv_bfloat162(__ushort_as_bfloat16(static_cast<unsigned short>(bits)),
                          __ushort_as_bfloat16(static_cast<unsigned short>(bits >> 16)));
}

inline __host__ __device__ __nv_bfloat16 toBf16StochasticRule(float x, unsigned int seed) {
    const unsigned int random = detail::bf16RandomBits(stochasticRandomWord(x, seed));
    return __ushort_as_bfloat16(static_cast<unsigned short>(detail::bf16x2StochasticBits(x, 0.0f, random, 0U)));
}

}  // namespace detail

// ---- Stochastic rounding, as Thor's setting says ----
// Compiled kernels (and anywhere the choice is already made): S true rounds stochastically, false to nearest.
template <bool S>
inline __host__ __device__ __nv_bfloat16 toBf16Stochastic(float x, unsigned int seed) {
    if constexpr (S)
        return detail::toBf16StochasticRule(x, seed);
    else
        return toBf16(x);
}

template <bool S>
inline __host__ __device__ __nv_bfloat162 toBf16x2Stochastic(float x0, float x1, unsigned int seed) {
    if constexpr (S)
        return detail::toBf16x2StochasticRule(x0, x1, seed);
    else
        return toBf16x2(x0, x1);
}

template <bool S>
__host__ __device__ __nv_bfloat16 toBf16Stochastic(double, unsigned int) = delete;

#if defined(THOR_STOCHASTIC_ROUNDING_SETTING)
// JIT kernels: the setting compiled in.
inline __device__ __nv_bfloat16 toBf16Stochastic(float x, unsigned int seed) {
    return toBf16Stochastic<(THOR_STOCHASTIC_ROUNDING_BF16 != 0)>(x, seed);
}

inline __device__ __nv_bfloat162 toBf16x2Stochastic(float x0, float x1, unsigned int seed) {
    return toBf16x2Stochastic<(THOR_STOCHASTIC_ROUNDING_BF16 != 0)>(x0, x1, seed);
}
#elif !defined(__CUDACC_RTC__)
// Host code: the setting when called.
inline __host__ __nv_bfloat16 toBf16Stochastic(float x, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingBf16) != 0 ? toBf16Stochastic<true>(x, seed) : toBf16Stochastic<false>(x, seed);
}

inline __host__ __nv_bfloat162 toBf16x2Stochastic(float x0, float x1, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingBf16) != 0 ? toBf16x2Stochastic<true>(x0, x1, seed) : toBf16x2Stochastic<false>(x0, x1, seed);
}
#endif

#if defined(THOR_STOCHASTIC_ROUNDING_SETTING) || !defined(__CUDACC_RTC__)
__host__ __device__ __nv_bfloat16 toBf16Stochastic(double, unsigned int) = delete;
#endif

}  // namespace thor::rounding

#endif  // THOR_UTILITIES_COMMON_ROUNDING_BF16_H


// ==== FP8 (E4M3, E5M2) ====
#if (!defined(THOR_ROUNDING_SELECTED) || defined(THOR_ROUNDING_WITH_FP8)) && !defined(THOR_UTILITIES_COMMON_ROUNDING_FP8_H)
#define THOR_UTILITIES_COMMON_ROUNDING_FP8_H

#include <cuda_fp8.h>

namespace thor::rounding {

// ---- Round to nearest ----

inline __host__ __device__ __nv_fp8_e4m3 toE4m3(float x) {
    __nv_fp8_e4m3 result;
    result.__x = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return result;
}

inline __host__ __device__ __nv_fp8_e5m2 toE5m2(float x) {
    __nv_fp8_e5m2 result;
    result.__x = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
    return result;
}

inline __host__ __device__ __nv_fp8_e4m3 toE4m3(__half x) {
    __nv_fp8_e4m3 result;
    result.__x = __nv_cvt_halfraw_to_fp8(static_cast<__half_raw>(x), __NV_SATFINITE, __NV_E4M3);
    return result;
}

inline __host__ __device__ __nv_fp8_e5m2 toE5m2(__half x) {
    __nv_fp8_e5m2 result;
    result.__x = __nv_cvt_halfraw_to_fp8(static_cast<__half_raw>(x), __NV_SATFINITE, __NV_E5M2);
    return result;
}

inline __host__ __device__ __nv_fp8_e4m3 toE4m3(double x) { return toE4m3(toFp32(x)); }
inline __host__ __device__ __nv_fp8_e5m2 toE5m2(double x) { return toE5m2(toFp32(x)); }

// Pairs and quads in memory order: x0 is the element at the lower address (the low bits, .x of a pair), whatever
// order the instruction takes its operands in.
inline __host__ __device__ __nv_fp8x2_e4m3 toE4m3x2(float x0, float x1) {
    __nv_fp8x2_e4m3 result;
    float2 pair;
    pair.x = x0;
    pair.y = x1;
    result.__x = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
    return result;
}

inline __host__ __device__ __nv_fp8x2_e5m2 toE5m2x2(float x0, float x1) {
    __nv_fp8x2_e5m2 result;
    float2 pair;
    pair.x = x0;
    pair.y = x1;
    result.__x = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E5M2);
    return result;
}

// The same pairs from a float2 (x is element 0) and FP8 pairs straight from an FP16 pair (cvt.rn.satfinite.e4m3x2.f16x2
// on sm_89+; FP16 converts directly, as the scalar form does).
inline __host__ __device__ __nv_fp8x2_e4m3 toE4m3x2(float2 x) { return toE4m3x2(x.x, x.y); }
inline __host__ __device__ __nv_fp8x2_e5m2 toE5m2x2(float2 x) { return toE5m2x2(x.x, x.y); }

inline __host__ __device__ __nv_fp8x2_e4m3 toE4m3x2(__half2 x) {
    __nv_fp8x2_e4m3 result;
    result.__x = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(x), __NV_SATFINITE, __NV_E4M3);
    return result;
}

inline __host__ __device__ __nv_fp8x2_e5m2 toE5m2x2(__half2 x) {
    __nv_fp8x2_e5m2 result;
    result.__x = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(x), __NV_SATFINITE, __NV_E5M2);
    return result;
}

inline __host__ __device__ __nv_fp8x4_e4m3 toE4m3x4(float x0, float x1, float x2, float x3) {
    __nv_fp8x4_e4m3 result;
    result.__x = static_cast<unsigned int>(toE4m3x2(x0, x1).__x) | (static_cast<unsigned int>(toE4m3x2(x2, x3).__x) << 16);
    return result;
}

inline __host__ __device__ __nv_fp8x4_e5m2 toE5m2x4(float x0, float x1, float x2, float x3) {
    __nv_fp8x4_e5m2 result;
    result.__x = static_cast<unsigned int>(toE5m2x2(x0, x1).__x) | (static_cast<unsigned int>(toE5m2x2(x2, x3).__x) << 16);
    return result;
}

// ---- The scaled store and its amax ----
//
// A tensor stored in FP8 under a scale holds toE4m3(x * scale) (or toE5m2), satfinite, and whatever stores it leaves the
// amax of what it stored: the largest |x| of its elements, on the FP32 values before the scale and the rounding, in one
// FP32 element. That is the contract cuBLASLt's FP8 GEMM has for its output (D = scale_D * (...) with
// CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, and CUBLASLT_MATMUL_DESC_AMAX_D_POINTER), so a Thor kernel and a GEMM are
// interchangeable producers of an FP8 tensor and its next scale is (the format's largest value) / amax whichever
// stored it. A NaN is not counted.
// One piece for every kernel that stores FP8 (the owner's requirement of 19 Dec: the fused amax is reused in many
// places). A thread keeps a running amax in a register, amaxWith at each value it stores, and publishes it once, after
// its last store (publishAmax). The amax element is zero when the launch begins: its launcher writes that on the
// launch's stream. The kernel text that goes with these, for a JIT emitter: thor::rounding::Fp8StoreText
// (RoundingSource.h).

// The running amax with one more value.
inline __host__ __device__ float amaxWith(float running, float x) {
#ifdef __CUDA_ARCH__
    return fmaxf(running, fabsf(x));
#else
    const float magnitude = x < 0.0f ? -x : x;
    return magnitude > running ? magnitude : running;
#endif
}

// A thread's running amax into the launch's. Non-negative floats order as their bits do, so it is one atomic maximum
// of an unsigned integer; and only where the thread's is past what is there already (a plain read first: when the
// launch's amax has settled, a thread publishes nothing). A maximum does not depend on the order it is taken in: the
// same launch leaves the same bits.
inline __host__ __device__ void publishAmax(float* amax, float running) {
#ifdef __CUDA_ARCH__
    const unsigned int bits = floatBits(running);
    if (bits > *reinterpret_cast<const volatile unsigned int*>(amax)) atomicMax(reinterpret_cast<unsigned int*>(amax), bits);
#else
    if (running > *amax) *amax = running;
#endif
}

// ---- Block scales: a power of 2 a block, as a UE8M0 byte ----
//
// Under any scale shape but the tensorwide one an FP8 GEMM writes no FP8: its operands are written by the kernels before
// it, which quantize them. For each block of 32 elements along the GEMM's K (cuBLASLt's
// CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, MXFP8's shape, the one Blackwell runs; the RTX 5090 takes it and refuses
// the 128-element FP32 shapes, which are Hopper's): the block's amax on its FP32 values (amaxWith), the block's scale,
// and the block's elements stored as toE4m3(x * (1 / scale)) (or toE5m2). The scale is the smallest power of 2 under
// which the amax fits the format, which is cuBLAS's rule (the exponent of amax / largest, rounded up), held as a UE8M0
// byte: 2^(byte - 127). A power of 2 multiplies exactly, so a block's stored values are its values rounded once.
// A matrix's scales lie in cuBLAS's tiles (ue8m0ScaleOffset). Rule and layout are checked against cuBLASLt by
// thor_library_support_probe (--case=vec32_ue8m0; an RTX 5090, cuBLASLt 13.1.0).

inline constexpr float kE4m3Largest = 448.0f;
inline constexpr float kE5m2Largest = 57344.0f;
inline constexpr int kUe8m0BlockElements = 32;

// The scale of a block whose largest magnitude is amax, for a format whose largest finite value is `largest`: the
// least byte with amax <= largest * 2^(byte - 127), no division in it. 0 for a block of zeros (and for an amax under
// largest * 2^-127). An infinite amax takes the scale the largest finite FP32 value does, and under it the block's
// infinities saturate as toE4m3 has them.
inline __host__ __device__ unsigned char ue8m0ScaleOf(float amax, float largest) {
    const unsigned int a = floatBits(amax) & 0x7FFFFFFFU;
    const unsigned int l = floatBits(largest);
    const int byte = static_cast<int>(a >> 23) - static_cast<int>(l >> 23) + 127 + ((a & 0x007FFFFFU) > (l & 0x007FFFFFU) ? 1 : 0);
    return static_cast<unsigned char>(byte < 0 ? 0 : (byte > 254 ? 254 : byte));
}

namespace detail {
// 2^exponent, for an exponent of -127 to 127 (2^-127 is subnormal, and exact).
inline __host__ __device__ float powerOfTwo(int exponent) {
    return floatOfBits(exponent >= -126 ? static_cast<unsigned int>(exponent + 127) << 23 : 0x00400000U);
}
}  // namespace detail

// A scale's value, 2^(byte - 127): what a GEMM multiplies the block's stored values by.
inline __host__ __device__ float ue8m0Value(unsigned char scale) { return detail::powerOfTwo(static_cast<int>(scale) - 127); }

// 2^(127 - byte): what a block's values are multiplied by before they are stored.
inline __host__ __device__ float ue8m0Reciprocal(unsigned char scale) { return detail::powerOfTwo(127 - static_cast<int>(scale)); }

// The blocks of a K, padded to whole tiles (a tile holds 4 blocks of K).
inline __host__ __device__ unsigned long long ue8m0PaddedBlocks(unsigned long long k) {
    return ((k + kUe8m0BlockElements - 1) / kUe8m0BlockElements + 3) / 4 * 4;
}

// The bytes of the scales of a matrix of `outers` by k, K in blocks: whole tiles.
inline __host__ __device__ unsigned long long ue8m0ScaleBytes(unsigned long long outers, unsigned long long k) {
    return (outers + 127) / 128 * ue8m0PaddedBlocks(k) * 128;
}

// Where the scale of (outer index, block of K) lies among a matrix's scales: the outer index is the GEMM's M for its A
// and its N for its B, whichever way the matrix is stored. Tiles of 512 bytes, each the scales of 128 outer indices
// by 4 blocks; within a tile 16 bytes for the outer indices o, o + 32, o + 64 and o + 96, 4 blocks each; the tiles
// row-major, a row of them for 128 outer indices.
inline __host__ __device__ unsigned long long ue8m0ScaleOffset(unsigned long long outer,
                                                               unsigned long long block,
                                                               unsigned long long paddedBlocks) {
    const unsigned long long inTile = outer % 128;
    return (block / 4 * 4 + outer / 128 * paddedBlocks) * 128 + inTile % 32 * 16 + inTile / 32 * 4 + block % 4;
}

namespace detail {

// ---- Stochastic rounding: the software rule ----

inline __host__ __device__ unsigned char e4m3StochasticBits(float x, unsigned int random) {
    const unsigned int bits = floatBits(x);
    if (!isFinite(bits))
        return toE4m3(x).__x;
    return static_cast<unsigned char>(stochasticNarrowBits<3, 7, 15, 0x7EU, 0x7EU, 8, kFp8StochasticBits>(bits, random));
}

inline __host__ __device__ unsigned char e5m2StochasticBits(float x, unsigned int random) {
    const unsigned int bits = floatBits(x);
    if (!isFinite(bits))
        return toE5m2(x).__x;
    return static_cast<unsigned char>(stochasticNarrowBits<2, 15, 30, 0x7BU, 0x7BU, 8, kFp8StochasticBits>(bits, random));
}

// FP8: x1 in operand a (r1 in the upper 16 rbits), x0 in operand e (r0 in the lower 16), b and f zero; results in
// bytes 3 and 1 (a, b, e, f from the top byte down).
inline __host__ __device__ unsigned short e4m3x2StochasticBits(float x0, float x1, unsigned int r0, unsigned int r1) {
#if THOR_HAS_CVT_RS
    unsigned int d;
    asm("cvt.rs.satfinite.e4m3x4.f32 %0, {%1, %2, %3, %4}, %5;"
        : "=r"(d)
        : "f"(x1), "f"(0.0f), "f"(x0), "f"(0.0f), "r"((r1 << 16) | r0));
    return static_cast<unsigned short>(((d >> 8) & 0xFFU) | ((d >> 16) & 0xFF00U));
#else
    return static_cast<unsigned short>(e4m3StochasticBits(x0, r0) | (static_cast<unsigned int>(e4m3StochasticBits(x1, r1)) << 8));
#endif
}

inline __host__ __device__ unsigned short e5m2x2StochasticBits(float x0, float x1, unsigned int r0, unsigned int r1) {
#if THOR_HAS_CVT_RS
    unsigned int d;
    asm("cvt.rs.satfinite.e5m2x4.f32 %0, {%1, %2, %3, %4}, %5;"
        : "=r"(d)
        : "f"(x1), "f"(0.0f), "f"(x0), "f"(0.0f), "r"((r1 << 16) | r0));
    return static_cast<unsigned short>(((d >> 8) & 0xFFU) | ((d >> 16) & 0xFF00U));
#else
    return static_cast<unsigned short>(e5m2StochasticBits(x0, r0) | (static_cast<unsigned int>(e5m2StochasticBits(x1, r1)) << 8));
#endif
}

// ---- Stochastic rounding: the rule, every time (code calls to*Stochastic below) ----

inline __host__ __device__ __nv_fp8x2_e4m3 toE4m3x2StochasticRule(float x0, float x1, unsigned int seed) {
    __nv_fp8x2_e4m3 result;
    result.__x = detail::e4m3x2StochasticBits(x0, x1, detail::fp8RandomBits(stochasticRandomWord(x0, seed)),
                                              detail::fp8RandomBits(stochasticRandomWord(x1, seed)));
    return result;
}

inline __host__ __device__ __nv_fp8x2_e5m2 toE5m2x2StochasticRule(float x0, float x1, unsigned int seed) {
    __nv_fp8x2_e5m2 result;
    result.__x = detail::e5m2x2StochasticBits(x0, x1, detail::fp8RandomBits(stochasticRandomWord(x0, seed)),
                                              detail::fp8RandomBits(stochasticRandomWord(x1, seed)));
    return result;
}

inline __host__ __device__ __nv_fp8x4_e4m3 toE4m3x4StochasticRule(float x0, float x1, float x2, float x3, unsigned int seed) {
    __nv_fp8x4_e4m3 result;
    result.__x = static_cast<unsigned int>(toE4m3x2StochasticRule(x0, x1, seed).__x) |
                 (static_cast<unsigned int>(toE4m3x2StochasticRule(x2, x3, seed).__x) << 16);
    return result;
}

inline __host__ __device__ __nv_fp8x4_e5m2 toE5m2x4StochasticRule(float x0, float x1, float x2, float x3, unsigned int seed) {
    __nv_fp8x4_e5m2 result;
    result.__x = static_cast<unsigned int>(toE5m2x2StochasticRule(x0, x1, seed).__x) |
                 (static_cast<unsigned int>(toE5m2x2StochasticRule(x2, x3, seed).__x) << 16);
    return result;
}

inline __host__ __device__ __nv_fp8_e4m3 toE4m3StochasticRule(float x, unsigned int seed) {
    __nv_fp8_e4m3 result;
    result.__x = static_cast<unsigned char>(
        detail::e4m3x2StochasticBits(x, 0.0f, detail::fp8RandomBits(stochasticRandomWord(x, seed)), 0U));
    return result;
}

inline __host__ __device__ __nv_fp8_e5m2 toE5m2StochasticRule(float x, unsigned int seed) {
    __nv_fp8_e5m2 result;
    result.__x = static_cast<unsigned char>(
        detail::e5m2x2StochasticBits(x, 0.0f, detail::fp8RandomBits(stochasticRandomWord(x, seed)), 0U));
    return result;
}

}  // namespace detail

// ---- Stochastic rounding, as Thor's setting says ----
// Compiled kernels (and anywhere the choice is already made): S true rounds stochastically, false to nearest.
template <bool S>
inline __host__ __device__ __nv_fp8_e4m3 toE4m3Stochastic(float x, unsigned int seed) {
    if constexpr (S)
        return detail::toE4m3StochasticRule(x, seed);
    else
        return toE4m3(x);
}

template <bool S>
inline __host__ __device__ __nv_fp8_e5m2 toE5m2Stochastic(float x, unsigned int seed) {
    if constexpr (S)
        return detail::toE5m2StochasticRule(x, seed);
    else
        return toE5m2(x);
}

template <bool S>
inline __host__ __device__ __nv_fp8x2_e4m3 toE4m3x2Stochastic(float x0, float x1, unsigned int seed) {
    if constexpr (S)
        return detail::toE4m3x2StochasticRule(x0, x1, seed);
    else
        return toE4m3x2(x0, x1);
}

template <bool S>
inline __host__ __device__ __nv_fp8x2_e5m2 toE5m2x2Stochastic(float x0, float x1, unsigned int seed) {
    if constexpr (S)
        return detail::toE5m2x2StochasticRule(x0, x1, seed);
    else
        return toE5m2x2(x0, x1);
}

template <bool S>
inline __host__ __device__ __nv_fp8x4_e4m3 toE4m3x4Stochastic(float x0, float x1, float x2, float x3, unsigned int seed) {
    if constexpr (S)
        return detail::toE4m3x4StochasticRule(x0, x1, x2, x3, seed);
    else
        return toE4m3x4(x0, x1, x2, x3);
}

template <bool S>
inline __host__ __device__ __nv_fp8x4_e5m2 toE5m2x4Stochastic(float x0, float x1, float x2, float x3, unsigned int seed) {
    if constexpr (S)
        return detail::toE5m2x4StochasticRule(x0, x1, x2, x3, seed);
    else
        return toE5m2x4(x0, x1, x2, x3);
}

template <bool S>
__host__ __device__ __nv_fp8_e4m3 toE4m3Stochastic(double, unsigned int) = delete;
template <bool S>
__host__ __device__ __nv_fp8_e5m2 toE5m2Stochastic(double, unsigned int) = delete;

#if defined(THOR_STOCHASTIC_ROUNDING_SETTING)
// JIT kernels: the setting compiled in.
inline __device__ __nv_fp8_e4m3 toE4m3Stochastic(float x, unsigned int seed) {
    return toE4m3Stochastic<(THOR_STOCHASTIC_ROUNDING_E4M3 != 0)>(x, seed);
}

inline __device__ __nv_fp8_e5m2 toE5m2Stochastic(float x, unsigned int seed) {
    return toE5m2Stochastic<(THOR_STOCHASTIC_ROUNDING_E5M2 != 0)>(x, seed);
}

inline __device__ __nv_fp8x2_e4m3 toE4m3x2Stochastic(float x0, float x1, unsigned int seed) {
    return toE4m3x2Stochastic<(THOR_STOCHASTIC_ROUNDING_E4M3 != 0)>(x0, x1, seed);
}

inline __device__ __nv_fp8x2_e5m2 toE5m2x2Stochastic(float x0, float x1, unsigned int seed) {
    return toE5m2x2Stochastic<(THOR_STOCHASTIC_ROUNDING_E5M2 != 0)>(x0, x1, seed);
}

inline __device__ __nv_fp8x4_e4m3 toE4m3x4Stochastic(float x0, float x1, float x2, float x3, unsigned int seed) {
    return toE4m3x4Stochastic<(THOR_STOCHASTIC_ROUNDING_E4M3 != 0)>(x0, x1, x2, x3, seed);
}

inline __device__ __nv_fp8x4_e5m2 toE5m2x4Stochastic(float x0, float x1, float x2, float x3, unsigned int seed) {
    return toE5m2x4Stochastic<(THOR_STOCHASTIC_ROUNDING_E5M2 != 0)>(x0, x1, x2, x3, seed);
}
#elif !defined(__CUDACC_RTC__)
// Host code: the setting when called.
inline __host__ __nv_fp8_e4m3 toE4m3Stochastic(float x, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingE4m3) != 0 ? toE4m3Stochastic<true>(x, seed) : toE4m3Stochastic<false>(x, seed);
}

inline __host__ __nv_fp8_e5m2 toE5m2Stochastic(float x, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingE5m2) != 0 ? toE5m2Stochastic<true>(x, seed) : toE5m2Stochastic<false>(x, seed);
}

inline __host__ __nv_fp8x2_e4m3 toE4m3x2Stochastic(float x0, float x1, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingE4m3) != 0 ? toE4m3x2Stochastic<true>(x0, x1, seed) : toE4m3x2Stochastic<false>(x0, x1, seed);
}

inline __host__ __nv_fp8x2_e5m2 toE5m2x2Stochastic(float x0, float x1, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingE5m2) != 0 ? toE5m2x2Stochastic<true>(x0, x1, seed) : toE5m2x2Stochastic<false>(x0, x1, seed);
}

inline __host__ __nv_fp8x4_e4m3 toE4m3x4Stochastic(float x0, float x1, float x2, float x3, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingE4m3) != 0 ? toE4m3x4Stochastic<true>(x0, x1, x2, x3, seed) : toE4m3x4Stochastic<false>(x0, x1, x2, x3, seed);
}

inline __host__ __nv_fp8x4_e5m2 toE5m2x4Stochastic(float x0, float x1, float x2, float x3, unsigned int seed) {
    return (stochasticRoundingSetting() & kStochasticRoundingE5m2) != 0 ? toE5m2x4Stochastic<true>(x0, x1, x2, x3, seed) : toE5m2x4Stochastic<false>(x0, x1, x2, x3, seed);
}
#endif

#if defined(THOR_STOCHASTIC_ROUNDING_SETTING) || !defined(__CUDACC_RTC__)
__host__ __device__ __nv_fp8_e4m3 toE4m3Stochastic(double, unsigned int) = delete;
__host__ __device__ __nv_fp8_e5m2 toE5m2Stochastic(double, unsigned int) = delete;
#endif

}  // namespace thor::rounding

#endif  // THOR_UTILITIES_COMMON_ROUNDING_FP8_H

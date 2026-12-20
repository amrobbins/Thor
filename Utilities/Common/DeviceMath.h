// Thor's own device math functions: the ones where CUDA's built-in costs more than Thor needs to pay, or that CUDA
// doesn't have. The emitted kernels call them for their expression ops:
// - normcdf: the standard normal CDF, Phi (ExprOp::NORMCDF; exact GELU is z * Phi(z));
// - sigmoid: the logistic function, 1 / (1 + exp(-x)) (ExprOp::SIGMOID; Swish is x * sigmoid(x));
// - digamma (ExprOp::DIGAMMA).
//
// One definition for all of Thor. compileToLtoIr hands its text to every JIT program as "thor/Math.h" (CMake embeds it
// in the library at configure time; DeviceMathSource.h), and the emitters include it where a kernel calls it. It uses
// only what NVRTC has, no standard library and no CUDA header, so nvcc-compiled code can include it too.

#ifndef THOR_UTILITIES_COMMON_DEVICE_MATH_H
#define THOR_UTILITIES_COMMON_DEVICE_MATH_H

namespace thor::math {

// Phi(z), the standard normal CDF, to within a few FP32 ulps over the whole range, the negative tail included.
// It is the exact function (the CDF itself), not GELU's tanh approximation.
//
// How it is computed, for a = |z|:
//   Phi(-a) = exp(-a^2 / 2) * G(a),  G(a) = erfcx(a / sqrt(2)) / 2.
//   q = (a - 4) / (a + 4) maps a in [0, inf) onto q in [-1, 1). S(q) = (a + 4) G(a) is smooth on all of [-1, 1), and
//   1 / (a + 4) = (1 - q) / 8, so G(a) = (1 - q) S(q) / 8: no division. A degree-9 polynomial in q holds S / 8
//   (relative error 1.8e-8 for a up to 14.5; the coefficients come from benchmarks/normal_cdf_fit.py).
// - q costs one approximate reciprocal and a residual step. The step makes q accurate to an ulp or so, and the
//   reciprocal's own error then doesn't reach the result.
// - z * z is rounded; its remainder is applied to exp's result to first order. Without that, the tail would be off by
//   tens of ulps at z = -10.
// - Phi(z) for z > 0 is 1 - Phi(-z). Past a = 14.5 Phi(-a) is below FP32's smallest subnormal, so it is 0 (and 1). NaN
//   gives NaN.
//
// The exponential is CUDA's expf(-0.5f * (z * z)): the same expression as the one AutoDiff's derivative of normcdf
// (the normal density) writes, so a kernel that computes both (GELU's backward) can compute it once: it is a common
// subexpression of the two.
// Under --use_fast_math, expf becomes the fast approximation and the far tail loses accuracy, as every expf does
// there.
//
// No division and no branch: about 30 operations, one of them an approximate reciprocal and one an expf.
__device__ __forceinline__ float normcdf(float z) {
    const float a = fabsf(z);
    const float p = a + 4.0f;
    const float r = __fdividef(1.0f, p);
    float q = fmaf(-8.0f, r, 1.0f);
    // The residual (a - 4) - q (a + 4), back through r.
    const float t = fmaf(q + 1.0f, -4.0f, a);
    const float residual = fmaf(-a, q, t);
    q = fmaf(r, residual, q);

    // S(q) / 8.
    float s = -0x1.df8c38p-17f;
    s = fmaf(s, q, 0x1.c0739ap-16f);
    s = fmaf(s, q, 0x1.9c1a72p-13f);
    s = fmaf(s, q, -0x1.cfbb46p-12f);
    s = fmaf(s, q, -0x1.ed904cp-11f);
    s = fmaf(s, q, 0x1.eee1bp-8f);
    s = fmaf(s, q, -0x1.7dff66p-6f);
    s = fmaf(s, q, 0x1.8c6d76p-5f);
    s = fmaf(s, q, -0x1.373e3ap-4f);
    s = fmaf(s, q, 0x1.82b4bcp-4f);
    const float g = fmaf(-s, q, s);  // G(a) = (1 - q) S(q) / 8

    const float zz = z * z;
    const float e_rounded = expf(-0.5f * zz);
    const float zz_remainder = fmaf(z, z, -zz);
    const float e = fmaf(e_rounded, -0.5f * zz_remainder, e_rounded);

    float tail = e * g;
    tail = a > 14.5f ? 0.0f : tail;
    return z > 0.0f ? 1.0f - tail : tail;
}

// The logistic function, 1 / (1 + exp(-x)), for every x.
//
// With e = exp(-|x|) in [0, 1] (no overflow at either end) and d = 1 + e in [1, 2]:
//   sigmoid(x) = 1 / d for x >= 0, and e / d for x < 0.
// - One expf, where the stable form written in primitive expression ops took two (exp(min(x, 0)) over
//   1 + exp(-|x|)).
// - No IEEE division. That compiles to a checked fast path with a call to a slow path, and a kernel holding the call
//   keeps more in registers across it: in the ragged convolution's kernels at 16 channels a group in BF16 it took the
//   forward from 157 registers (GELU) to 172, and an SM from 12 blocks to 8
//   (plans/Thor_Convolution_Performance_Log104).
//   d lies in [1, 2], so the approximate reciprocal has nothing to special-case. One residual step makes it accurate
//   to about half an ulp, as normcdf's, and the step also takes in what rounding 1 + e to d lost (d_low; exact, as
//   1 >= e), so that the result is of 1 + e and not of d.
// - Within 1.9 FP32 ulps of the definition with an exact expf, and 5.7 with CUDA's expf at its documented 2 ulps
//   everywhere (a host emulation over 2^25 inputs; the stable form with an IEEE division: 2.4 and 6.4). The error is
//   expf's: the reciprocal's own does not reach the result.
// - x = +inf gives 1, -inf gives 0, NaN gives NaN, -0 gives 0.5. For x below about -88 the result is subnormal (0
//   where the kernel flushes subnormals), as exp(x) is.
// The derivative is sigmoid(x) (1 - sigmoid(x)), from the value: AutoDiff writes it so (ExprOp::SIGMOID's VJP).
//
// Under --use_fast_math, expf becomes the fast approximation, as every expf does there.
__device__ __forceinline__ float sigmoid(float x) {
    const float e = expf(-fabsf(x));
    const float d = 1.0f + e;
    const float d_low = (1.0f - d) + e;
    float r = __fdividef(1.0f, d);
    const float residual = fmaf(-d, r, 1.0f) - d_low * r;
    r = fmaf(r, residual, r);
    return x >= 0.0f ? r : e * r;
}

// The digamma function, psi(x): reflection below zero, recurrence up to 8, then the asymptotic series.
__device__ __forceinline__ float digamma(float x) {
    constexpr float pi = 3.14159265358979323846264338327950288f;

    if (isnan(x)) {
        return x;
    }
    if (isinf(x)) {
        return x > 0.0f ? x : nanf("");
    }

    float result = 0.0f;
    if (x <= 0.0f) {
        const float floored = floorf(x);
        if (x == floored) {
            return nanf("");
        }
        result -= pi / tanf(pi * x);
        x = 1.0f - x;
    }

    while (x < 8.0f) {
        result -= 1.0f / x;
        x += 1.0f;
    }

    const float inv = 1.0f / x;
    const float inv2 = inv * inv;
    const float inv4 = inv2 * inv2;
    const float inv6 = inv4 * inv2;
    const float inv8 = inv4 * inv4;
    const float inv10 = inv8 * inv2;

    result += logf(x) - 0.5f * inv;
    result -= inv2 * (1.0f / 12.0f);
    result += inv4 * (1.0f / 120.0f);
    result -= inv6 * (1.0f / 252.0f);
    result += inv8 * (1.0f / 240.0f);
    result -= inv10 * (1.0f / 132.0f);
    return result;
}

}  // namespace thor::math

#endif  // THOR_UTILITIES_COMMON_DEVICE_MATH_H

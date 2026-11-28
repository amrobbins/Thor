#pragma once

#include <cstdint>
#include <cstring>

namespace ThorImplementation {

// Stochastic rounding of an FP32 value to BF16 (ExprOp::STOCHASTIC_ROUND_BF16).
//
// BF16 is the upper half of an FP32 value, so rounding drops the low 16 bits. Rounded to nearest, a state updated by
// steps smaller than half its last place never moves: Adam's v = 0.999 v + 0.001 g^2 changes by 0.1% a step, BF16's
// last place is 0.4-0.8% of the value, so v could rise and never fall (measured in a host model: 204 times too large
// 10,000 steps after the gradient's scale fell tenfold). Rounded up in magnitude with the probability of the dropped
// bits and down otherwise, the stored value is right on average and the state tracks its FP32 counterpart (the same
// model: within 1% throughout).
//
// The random bits are a hash of the value's own bits and the update's seed, so the result needs no element index: a
// value rounds the same way in the dense, the sparse-row and the fused kernels, and the same way every run. The seed
// changes every update, which is what makes one element's rounding unbiased over time. (Elements holding the same
// value round alike in one update; an element whose gradient is exactly zero only decays, and such elements end up
// sharing a few values. Their moments still decay at the right rate on average.)
//
// That is a statement about one FP32 value, not about two kernels: the hash takes every bit, so a value one unit in
// its last place away rounds on its own, and two kernels need not compute the same FP32 value. Each may contract a
// different multiply of beta * state + (1 - beta) * g into the add (seen in 1659: the dense kernel contracts the
// gradient's product, and the scalar sparse-row kernel does not contract the same one), and a contracted product is
// not rounded. With betas like 0.9 a host loop and a kernel then store different BF16 values for up to a tenth of the
// elements an update (a host model of the three forms), one BF16 step apart, which is the size of the rounding's own
// noise. One kernel gives the same bits every run. A test that wants bit equality with a host reference chooses betas
// and gradients whose products are exact in FP32 (see AdamTest).
//
// The result is an FP32 value whose low 16 bits are zero, so its conversion to BF16 is exact. An infinity or a NaN is
// returned as it is (CUDA's NaN is all ones below the sign: adding to its bits would carry into the sign and give
// -0). A finite value past BF16's largest may round to infinity, as it does rounded to nearest.

// The device function, as source for the JIT emitters. __float_as_int / __int_as_float are NVRTC built-ins.
inline constexpr const char* kStochasticRoundBf16DeviceSource =
    R"(__device__ __forceinline__ float thor_stochastic_round_bf16(float x, float seed) {
  const unsigned int bits = static_cast<unsigned int>(__float_as_int(x));
  unsigned int h = (bits ^ static_cast<unsigned int>(__float_as_int(seed))) * 0x9E3779B1U;
  h = (h ^ (h >> 15)) * 0x85EBCA77U;
  const unsigned int rounded = (bits + (h >> 16)) & 0xFFFF0000U;
  return __int_as_float(static_cast<int>((bits & 0x7F800000U) == 0x7F800000U ? bits : rounded));
}
)";

// The same function on the host: the reference the tests hold the kernels to.
inline float stochasticRoundBf16(float x, float seed) {
    uint32_t bits;
    uint32_t seedBits;
    std::memcpy(&bits, &x, sizeof(bits));
    std::memcpy(&seedBits, &seed, sizeof(seedBits));
    uint32_t h = (bits ^ seedBits) * 0x9E3779B1U;
    h = (h ^ (h >> 15)) * 0x85EBCA77U;
    const uint32_t rounded = (bits + (h >> 16)) & 0xFFFF0000U;
    const uint32_t result = (bits & 0x7F800000U) == 0x7F800000U ? bits : rounded;
    float out;
    std::memcpy(&out, &result, sizeof(out));
    return out;
}

// The seed of update number `step`: a float holding a 24-bit integer (runtime scalars are floats, and a float holds
// 24 bits exactly), spread over those bits so that consecutive updates' seeds differ in many of them. Steps count
// modulo 2^24.
inline constexpr uint32_t kStochasticRoundSeedSteps = 1U << 24;
inline float stochasticRoundSeed(uint32_t step) {
    return static_cast<float>(((step & (kStochasticRoundSeedSteps - 1U)) * 0x9E3779B1U) >> 8);
}

}  // namespace ThorImplementation

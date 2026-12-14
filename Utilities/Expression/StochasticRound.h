#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSource.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ThorImplementation {

// The stochastic-round ops (Expression::stochasticRound; ExprOp::STOCHASTIC_ROUND_BF16, _FP16, _FP8_E4M3, _FP8_E5M2): an
// FP32 value rounded into the target dtype as an accumulating store does, given back as the FP32 value of the result (so
// its later conversion to the target's storage is exact). The rounding is Utilities/Common/Rounding.h's
// to*Stochastic, which follows Thor's stochastic-rounding setting for the target (RoundingSetting.h; BF16 and both FP8
// on by default, FP16 off): stochastic, or to nearest where the setting turns the target's off. This file only adapts it
// to the expression op, whose operands are FP32 values: the value and the update's seed, a float holding a 24-bit
// integer (stochasticRoundSeed), whose bits are the seed word.
//
// The rest of this note is about BF16, where the problem showed first; FP16 and FP8 have it more (FP8's last place is
// 12.5-25% of the value).
//
// Why stochastic rounding (Rounding.h has the rule). BF16 is the upper half of an FP32 value, so rounding drops the low
// 16 bits. Rounded to nearest, a state updated by steps smaller than half its last place never moves: Adam's
// v = 0.999 v + 0.001 g^2 changes by 0.1% a step, BF16's last place is 0.4-0.8% of the value, so v could rise and never
// fall (measured in a host model: 204 times too large 10,000 steps after the gradient's scale fell tenfold). Rounded up
// in magnitude with the probability of the dropped bits and down otherwise, the stored value is right on average and
// the state tracks its FP32 counterpart (the same model: within 1% throughout).
//
// The random bits are a hash of the value's own bits and the seed, so the result needs no element index: a value rounds
// the same way in the dense, the sparse-row and the fused kernels, and the same way every run. The seed changes every
// update, which is what makes one element's rounding unbiased over time. (Elements holding the same value round alike
// in one update; an element whose gradient is exactly zero only decays, and such elements end up sharing a few values.
// Their moments still decay at the right rate on average.)
//
// That is a statement about one FP32 value, not about two kernels: the hash takes every bit, so a value one unit in its
// last place away rounds on its own, and two kernels need not compute the same FP32 value. Each may contract a different
// multiply of beta * state + (1 - beta) * g into the add (it has been seen), and a contracted product is not rounded. With
// betas like 0.9 a host loop and a kernel then store different BF16 values for up to a tenth of the elements an update,
// one BF16 step apart, which is the size of the rounding's own noise. One kernel gives the same bits every run. A test
// that wants bit equality with a host reference chooses betas and gradients whose products are exact in FP32 (see
// AdamTest).

// The ops' device functions, as source for the JIT emitters (JIT kernels get thor/Rounding.h from EquationCompiler, and
// the setting compiled in): thor_stochastic_round_bf16 / _fp16 / _e4m3 / _e5m2 (x, seed), for the targets in `targets`
// (thor::rounding::kStochasticRounding* bits), each with the rounding header's section it needs.
inline std::string stochasticRoundDeviceSource(unsigned int targets) {
    using namespace thor::rounding;
    const bool bf16 = (targets & kStochasticRoundingBf16) != 0;
    const bool fp16 = (targets & kStochasticRoundingFp16) != 0;
    const bool e4m3 = (targets & kStochasticRoundingE4m3) != 0;
    const bool e5m2 = (targets & kStochasticRoundingE5m2) != 0;
    std::string source = "\n" + jitInclude(fp16, bf16, e4m3 || e5m2);
    if (bf16)
        source += "__device__ __forceinline__ float thor_stochastic_round_bf16(float x, float seed) {\n"
                  "  return __bfloat162float(thor::rounding::toBf16Stochastic(x, __float_as_uint(seed)));\n}\n";
    if (fp16)
        source += "__device__ __forceinline__ float thor_stochastic_round_fp16(float x, float seed) {\n"
                  "  return __half2float(thor::rounding::toFp16Stochastic(x, __float_as_uint(seed)));\n}\n";
    if (e4m3)
        source += "__device__ __forceinline__ float thor_stochastic_round_e4m3(float x, float seed) {\n"
                  "  return static_cast<float>(thor::rounding::toE4m3Stochastic(x, __float_as_uint(seed)));\n}\n";
    if (e5m2)
        source += "__device__ __forceinline__ float thor_stochastic_round_e5m2(float x, float seed) {\n"
                  "  return static_cast<float>(thor::rounding::toE5m2Stochastic(x, __float_as_uint(seed)));\n}\n";
    return source;
}

// The stochastic-rounding bit (thor::rounding::kStochasticRounding*) of a target.
inline unsigned int stochasticRoundTargetBit(DataType target) {
    switch (target) {
        case DataType::BF16:
            return thor::rounding::kStochasticRoundingBf16;
        case DataType::FP16:
            return thor::rounding::kStochasticRoundingFp16;
        case DataType::FP8_E4M3:
            return thor::rounding::kStochasticRoundingE4m3;
        case DataType::FP8_E5M2:
            return thor::rounding::kStochasticRoundingE5m2;
        default:
            throw std::invalid_argument("Stochastic rounding targets BF16, FP16, FP8_E4M3 or FP8_E5M2.");
    }
}

// The device function of a target's op, in stochasticRoundDeviceSource.
inline const char* stochasticRoundDeviceFunction(DataType target) {
    switch (target) {
        case DataType::BF16:
            return "thor_stochastic_round_bf16";
        case DataType::FP16:
            return "thor_stochastic_round_fp16";
        case DataType::FP8_E4M3:
            return "thor_stochastic_round_e4m3";
        case DataType::FP8_E5M2:
            return "thor_stochastic_round_e5m2";
        default:
            throw std::invalid_argument("Stochastic rounding targets BF16, FP16, FP8_E4M3 or FP8_E5M2.");
    }
}

// The same ops on the host (the setting when called): the references the tests hold the kernels to.
inline uint32_t stochasticRoundSeedWord(float seed) {
    uint32_t seedWord;
    std::memcpy(&seedWord, &seed, sizeof(seedWord));
    return seedWord;
}

inline float stochasticRoundBf16(float x, float seed) {
    return __bfloat162float(thor::rounding::toBf16Stochastic(x, stochasticRoundSeedWord(seed)));
}

inline float stochasticRound(DataType target, float x, float seed) {
    const uint32_t seedWord = stochasticRoundSeedWord(seed);
    switch (target) {
        case DataType::BF16:
            return __bfloat162float(thor::rounding::toBf16Stochastic(x, seedWord));
        case DataType::FP16:
            return __half2float(thor::rounding::toFp16Stochastic(x, seedWord));
        case DataType::FP8_E4M3:
            return static_cast<float>(thor::rounding::toE4m3Stochastic(x, seedWord));
        case DataType::FP8_E5M2:
            return static_cast<float>(thor::rounding::toE5m2Stochastic(x, seedWord));
        default:
            throw std::invalid_argument("Stochastic rounding targets BF16, FP16, FP8_E4M3 or FP8_E5M2.");
    }
}

// The seed of update number `step`: a float holding a 24-bit integer (runtime scalars are floats, and a float holds
// 24 bits exactly), spread over those bits so that consecutive updates' seeds differ in many of them. Steps count
// modulo 2^24.
inline constexpr uint32_t kStochasticRoundSeedSteps = 1U << 24;
inline float stochasticRoundSeed(uint32_t step) {
    return static_cast<float>(((step & (kStochasticRoundSeedSteps - 1U)) * 0x9E3779B1U) >> 8);
}

}  // namespace ThorImplementation

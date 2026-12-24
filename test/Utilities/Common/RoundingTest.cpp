// Rounding.h on the host: the stochastic rule against an independent model of its definition, today's BF16 bits, the
// pair and quad forms, the FP64 rule (through FP32) at every entry point, and the embedded copy NVRTC compiles. The
// GPU paths: RoundingKernelTest.cu.

#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSetting.h"
#include "Utilities/Common/RoundingSource.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Expression/StochasticRound.h"
#include "test/Utilities/Common/StochasticRoundingForTest.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace thor::rounding;

namespace {

struct Format {
    const char *name;
    int mantissaBits;
    int exponentBits;
    int bias;
    int maxField;  // the largest exponent field holding normal numbers
    unsigned int maxFinite;
    unsigned int overflow;  // what a value past the largest finite becomes: inf, or the largest finite (satfinite)
    int randomBits;
    int width;
};

const Format kFormats[] = {
    {"BF16", 7, 8, 127, 254, 0x7F7FU, 0x7F80U, kBf16StochasticBits, 16},
    {"FP16", 10, 5, 15, 30, 0x7BFFU, 0x7C00U, kFp16StochasticBits, 16},
    {"FP8_E4M3", 3, 4, 7, 15, 0x7EU, 0x7EU, kFp8StochasticBits, 8},
    {"FP8_E5M2", 2, 5, 15, 30, 0x7BU, 0x7BU, kFp8StochasticBits, 8},
};

double decode(const Format &f, unsigned int bits) {
    const unsigned int field = (bits >> f.mantissaBits) & ((1U << f.exponentBits) - 1U);
    const unsigned int mantissa = bits & ((1U << f.mantissaBits) - 1U);
    return field == 0 ? std::ldexp(static_cast<double>(mantissa), 1 - f.bias - f.mantissaBits)
                      : std::ldexp(static_cast<double>(mantissa | (1U << f.mantissaBits)), static_cast<int>(field) - f.bias - f.mantissaBits);
}

// The definition, modelled independently: the format's values (every encoding through the last normal exponent field,
// read as numbers, then the next power of two), lo <= |x| < hi, the R random bits added to the first R bits of the
// discarded fraction (|x| - lo) / (hi - lo), round up on the carry. Encodings past the largest finite overflow.
struct Model {
    const Format &f;
    std::vector<double> values;

    explicit Model(const Format &format) : f(format) {
        const unsigned int last = (static_cast<unsigned int>(f.maxField) << f.mantissaBits) | ((1U << f.mantissaBits) - 1U);
        for (unsigned int bits = 0; bits <= last; ++bits)
            values.push_back(decode(f, bits));
        values.push_back(std::ldexp(1.0, f.maxField - f.bias + 1));
    }

    unsigned int round(float x, unsigned int random) const {
        const unsigned int sign = std::signbit(x) ? 1U << (f.width - 1) : 0U;
        const double magnitude = std::fabs(static_cast<double>(x));
        if (magnitude >= values.back())
            return sign | f.overflow;
        const size_t i = static_cast<size_t>(std::upper_bound(values.begin(), values.end(), magnitude) - values.begin()) - 1;
        const double fraction = (magnitude - values[i]) / (values[i + 1] - values[i]);
        const unsigned int window = static_cast<unsigned int>(std::floor(std::ldexp(fraction, f.randomBits)));
        unsigned int result = static_cast<unsigned int>(i) + ((window + random) >> f.randomBits);
        if (result > f.maxFinite)
            result = f.overflow;
        return sign | result;
    }
};

unsigned int softwareRule(int target, float x, unsigned int random) {
    switch (target) {
        case 0: return detail::bf16StochasticBits(x, random);
        case 1: return detail::fp16StochasticBits(x, random);
        case 2: return detail::e4m3StochasticBits(x, random);
        default: return detail::e5m2StochasticBits(x, random);
    }
}

unsigned int stochasticBits(int target, float x, unsigned int seed) {
    switch (target) {
        case 0: return __bfloat16_as_ushort(toBf16Stochastic(x, seed));
        case 1: return __half_as_ushort(toFp16Stochastic(x, seed));
        case 2: return toE4m3Stochastic(x, seed).__x;
        default: return toE5m2Stochastic(x, seed).__x;
    }
}

unsigned int nearestBits(int target, float x) {
    switch (target) {
        case 0: return __bfloat16_as_ushort(toBf16(x));
        case 1: return __half_as_ushort(toFp16(x));
        case 2: return toE4m3(x).__x;
        default: return toE5m2(x).__x;
    }
}

uint32_t bitsOf(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

// Finite FP32 inputs: a spread over all of them, and the inputs around each format's boundaries, both signs.
std::vector<uint32_t> finiteInputs(const Model &m) {
    std::vector<uint32_t> inputs;
    for (uint64_t bits = 0; bits < (1ULL << 32); bits += 65537)
        inputs.push_back(static_cast<uint32_t>(bits));
    const double boundaries[] = {decode(m.f, m.f.maxFinite), m.values.back(), std::ldexp(1.0, 1 - m.f.bias),
                                 std::ldexp(1.0, 1 - m.f.bias - m.f.mantissaBits), std::ldexp(1.0, -m.f.bias - m.f.mantissaBits), 1.0};
    for (const double boundary : boundaries) {
        const uint32_t center = bitsOf(static_cast<float>(boundary));
        for (uint32_t d = 0; d < 4096; ++d)
            for (const uint32_t bits : {center + d, center - d})
                for (const uint32_t sign : {0U, 0x80000000U})
                    inputs.push_back(bits | sign);
    }
    inputs.erase(std::remove_if(inputs.begin(), inputs.end(), [](uint32_t bits) { return (bits & 0x7F800000U) == 0x7F800000U; }),
                 inputs.end());
    return inputs;
}

}  // namespace

TEST(Rounding, StochasticRuleMatchesItsDefinition) {
    for (int target = 0; target < 4; ++target) {
        const Model model(kFormats[target]);
        const unsigned int all = (1U << model.f.randomBits) - 1U;
        uint64_t mismatches = 0;
        for (const uint32_t bits : finiteInputs(model)) {
            float x;
            std::memcpy(&x, &bits, sizeof(x));
            const unsigned int hashed = stochasticRandomWord(x, 0x5EEDU) >> (32 - model.f.randomBits);
            for (const unsigned int random : {0U, all, hashed, (bits * 2654435761U) >> (32 - model.f.randomBits)}) {
                const unsigned int got = softwareRule(target, x, random);
                const unsigned int want = model.round(x, random);
                if (got != want && mismatches++ < 5)
                    ADD_FAILURE() << model.f.name << " x=" << std::hexfloat << x << " random=" << std::hex << random << ": 0x" << got
                                  << ", the definition gives 0x" << want;
            }
        }
        EXPECT_EQ(mismatches, 0U) << model.f.name;
    }
}

// The BF16 rule as StochasticRound.h first wrote it, kept here as the fixed reference.
static float bf16StochasticReference(float x, float seed) {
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

// The BF16 rule is the reference one: the same bits for every input and seed, through the header and
// through the expression op's host form.
TEST(Rounding, Bf16StochasticKeepsTodaysBits) {
    const StochasticRoundingForTest on(StochasticRoundingForTest::kAll);  // as a user would set it
    for (const float seed : {0.0f, 12345.0f, 16777215.0f, ThorImplementation::stochasticRoundSeed(77U)}) {
        uint32_t seedWord;
        std::memcpy(&seedWord, &seed, sizeof(seedWord));
        for (uint64_t bits = 0; bits < (1ULL << 32); bits += 4093) {
            float x;
            const uint32_t b = static_cast<uint32_t>(bits);
            std::memcpy(&x, &b, sizeof(x));
            const unsigned int got = __bfloat16_as_ushort(toBf16Stochastic(x, seedWord));
            const unsigned int want = __bfloat16_as_ushort(toBf16(bf16StochasticReference(x, seed)));
            ASSERT_EQ(__bfloat16_as_ushort(toBf16(ThorImplementation::stochasticRoundBf16(x, seed))), want);  // the op's host form
            ASSERT_EQ(got, want) << std::hexfloat << x << " seed " << seed;
        }
    }
}

// Each value's rounding is right on average: rounded up in proportion to the discarded fraction, over many seeds.
TEST(Rounding, StochasticRoundingIsUnbiased) {
    const StochasticRoundingForTest on(StochasticRoundingForTest::kAll);  // as a user would set it
    for (int target = 0; target < 4; ++target) {
        const Model model(kFormats[target]);
        for (const double base : {1.0, std::ldexp(1.0, 1 - model.f.bias - model.f.mantissaBits) * 3.0}) {  // normal, subnormal
            const double step = base == 1.0 ? std::ldexp(1.0, -model.f.mantissaBits) : std::ldexp(1.0, 1 - model.f.bias - model.f.mantissaBits);
            for (const double fraction : {0.1, 0.5, 0.8}) {
                const float x = static_cast<float>(base + fraction * step);
                const unsigned int down = nearestBits(target, static_cast<float>(base));
                constexpr int kSeeds = 1 << 16;
                int up = 0;
                for (int seed = 0; seed < kSeeds; ++seed) {
                    const unsigned int r = stochasticBits(target, x, static_cast<unsigned int>(seed) * 0x9E3779B1U);
                    ASSERT_TRUE(r == down || r == down + 1) << model.f.name;
                    up += r == down + 1;
                }
                EXPECT_NEAR(static_cast<double>(up) / kSeeds, fraction, 0.01) << model.f.name << " base " << base;
            }
        }
    }
}

TEST(Rounding, StochasticNonFiniteRoundsAsToNearest) {
    const StochasticRoundingForTest on(StochasticRoundingForTest::kAll);  // as a user would set it
    for (int target = 0; target < 4; ++target) {
        for (const float x : {INFINITY, -INFINITY}) {
            for (const unsigned int seed : {0U, 0xFFFFFFFFU, 0x1234567U})
                EXPECT_EQ(stochasticBits(target, x, seed), nearestBits(target, x)) << kFormats[target].name;
        }
        const unsigned int nan = stochasticBits(target, NAN, 0x1234567U);
        EXPECT_EQ(nan, nearestBits(target, NAN)) << kFormats[target].name;
    }
    // Overflow: past the largest finite, FP16 / BF16 give infinity, FP8 its largest finite (satfinite). A value in the
    // last binade rounds to the largest finite without a carry and overflows with one.
    EXPECT_EQ(__half_as_ushort(toFp16Stochastic(70000.0f, 0x1234567U)), 0x7C00U);
    EXPECT_EQ(detail::fp16StochasticBits(65535.0f, 0U), 0x7BFFU);
    EXPECT_EQ(detail::fp16StochasticBits(65535.0f, (1U << kFp16StochasticBits) - 1U), 0x7C00U);
    const float largestFloat = std::numeric_limits<float>::max();
    EXPECT_EQ(detail::bf16StochasticBits(largestFloat, 0U), 0x7F7FU);
    EXPECT_EQ(detail::bf16StochasticBits(largestFloat, 1U), 0x7F80U);
    EXPECT_EQ(detail::bf16StochasticBits(-largestFloat, 1U), 0xFF80U);
    EXPECT_EQ(toE4m3Stochastic(1.0e6f, 0x1234567U).__x, 0x7EU);
    EXPECT_EQ(toE4m3Stochastic(-470.0f, 0xFFFFFFFFU).__x, 0xFEU);
    EXPECT_EQ(toE5m2Stochastic(60000.0f, 0xFFFFFFFFU).__x, 0x7BU);
}

TEST(Rounding, PairsAndQuadsMatchScalars) {
    const StochasticRoundingForTest on(StochasticRoundingForTest::kAll);  // as a user would set it
    for (uint64_t i = 0; i < (1ULL << 32); i += 65521) {
        const uint32_t b0 = static_cast<uint32_t>(i);
        const uint32_t b1 = b0 * 7919U + 12345U;
        float x0, x1;
        std::memcpy(&x0, &b0, sizeof(x0));
        std::memcpy(&x1, &b1, sizeof(x1));
        const unsigned int seed = b0 ^ 0xA5A5A5A5U;
        const __nv_bfloat162 bf = toBf16x2Stochastic(x0, x1, seed);
        ASSERT_EQ(__bfloat16_as_ushort(bf.x), __bfloat16_as_ushort(toBf16Stochastic(x0, seed)));
        ASSERT_EQ(__bfloat16_as_ushort(bf.y), __bfloat16_as_ushort(toBf16Stochastic(x1, seed)));
        const __half2 h = toFp16x2Stochastic(x0, x1, seed);
        ASSERT_EQ(__half_as_ushort(h.x), __half_as_ushort(toFp16Stochastic(x0, seed)));
        ASSERT_EQ(__half_as_ushort(h.y), __half_as_ushort(toFp16Stochastic(x1, seed)));
        const __nv_fp8x4_e4m3 q = toE4m3x4Stochastic(x0, x1, x1, x0, seed);
        const unsigned int e0 = toE4m3Stochastic(x0, seed).__x, e1 = toE4m3Stochastic(x1, seed).__x;
        ASSERT_EQ(q.__x, e0 | (e1 << 8) | (e1 << 16) | (e0 << 24));
        const __nv_fp8x4_e5m2 q5 = toE5m2x4Stochastic(x1, x0, x0, x1, seed);
        const unsigned int f0 = toE5m2Stochastic(x0, seed).__x, f1 = toE5m2Stochastic(x1, seed).__x;
        ASSERT_EQ(q5.__x, f1 | (f0 << 8) | (f0 << 16) | (f1 << 24));
        const __nv_bfloat162 bn = toBf16x2(x0, x1);
        ASSERT_EQ(__bfloat16_as_ushort(bn.x), __bfloat16_as_ushort(toBf16(x0)));
        ASSERT_EQ(__bfloat16_as_ushort(bn.y), __bfloat16_as_ushort(toBf16(x1)));
        const __nv_fp8x4_e4m3 qn = toE4m3x4(x0, x1, x1, x0);
        ASSERT_EQ(qn.__x, static_cast<unsigned int>(toE4m3(x0).__x) | (toE4m3(x1).__x << 8) | (toE4m3(x1).__x << 16) |
                              (static_cast<unsigned int>(toE4m3(x0).__x) << 24));
    }
}

// FP64 narrows through FP32, at every entry point. Each value is a tie's neighbour: one FP64 rounding goes up, FP32
// first lands on the tie, which goes to even (down).
TEST(Rounding, Fp64NarrowsThroughFp32) {
    const double tiny = std::ldexp(1.0, -40);  // under half an FP32 step at 1
    const double fp16Value = 1.0 + std::ldexp(1.0, -11) + tiny;
    const double bf16Value = 1.0 + std::ldexp(1.0, -8) + tiny;
    const double e4m3Value = 1.0 + std::ldexp(1.0, -4) + tiny;
    const double e5m2Value = 1.0 + std::ldexp(1.0, -3) + tiny;

    EXPECT_EQ(__half_as_ushort(toFp16(fp16Value)), 0x3C00U);
    EXPECT_EQ(__bfloat16_as_ushort(toBf16(bf16Value)), 0x3F80U);
    EXPECT_EQ(toE4m3(e4m3Value).__x, 0x38U);
    EXPECT_EQ(toE5m2(e5m2Value).__x, 0x3CU);

    EXPECT_EQ(ThorLowPrecision::doubleToFp16Bits(fp16Value), 0x3C00U);
    EXPECT_EQ(ThorLowPrecision::doubleToBf16Bits(bf16Value), 0x3F80U);
    EXPECT_EQ(ThorLowPrecision::doubleToFp8E4M3Bits(e4m3Value), 0x38U);
    EXPECT_EQ(ThorLowPrecision::doubleToFp8E5M2Bits(e5m2Value), 0x3CU);

    EXPECT_EQ(__half_as_ushort(ThorLowPrecision::castToStorage<half>(fp16Value)), 0x3C00U);
    EXPECT_EQ(__bfloat16_as_ushort(ThorLowPrecision::castToStorage<__nv_bfloat16>(bf16Value)), 0x3F80U);
    EXPECT_EQ(ThorLowPrecision::castToStorage<__nv_fp8_e4m3>(e4m3Value).__x, 0x38U);
    EXPECT_EQ(ThorLowPrecision::toFp8E5M2Satfinite(e5m2Value).__x, 0x3CU);

    using ThorImplementation::DataType;
    using ThorImplementation::Tensor;
    EXPECT_EQ(Tensor::storageBitsOf(DataType::FP16, fp16Value), 0x3C00U);
    EXPECT_EQ(Tensor::storageBitsOf(DataType::BF16, bf16Value), 0x3F80U);
    EXPECT_EQ(Tensor::storageBitsOf(DataType::FP8_E4M3, e4m3Value), 0x38U);
    EXPECT_EQ(Tensor::storageBitsOf(DataType::FP8_E5M2, e5m2Value), 0x3CU);

    // FP64 -> FP32 keeps subnormals; overflow and NaN behave as rounding to nearest does.
    EXPECT_EQ(bitsOf(toFp32(std::ldexp(1.0, -140))), 0x00000200U);
    EXPECT_EQ(__half_as_ushort(toFp16(1.0e300)), 0x7C00U);
    EXPECT_EQ(toE4m3(-1.0e300).__x, 0xFEU);
    EXPECT_TRUE(std::isnan(static_cast<float>(toE5m2(std::nan("")))));
}

// With a target's stochastic rounding off, its to*Stochastic rounds to nearest, in every form; the others aren't affected.
TEST(Rounding, StochasticFunctionsFollowTheSetting) {
    for (const unsigned int setting : {0U, kStochasticRoundingBf16 | kStochasticRoundingE5m2, kStochasticRoundingFp16 | kStochasticRoundingE4m3}) {
        const StochasticRoundingForTest set(setting);
        uint64_t differ = 0;
        for (uint64_t i = 0; i < (1ULL << 32); i += 65521) {
            const uint32_t b0 = static_cast<uint32_t>(i);
            const uint32_t b1 = b0 * 7919U + 12345U;
            float x0, x1;
            std::memcpy(&x0, &b0, sizeof(x0));
            std::memcpy(&x1, &b1, sizeof(x1));
            const unsigned int seed = b0 ^ 0x3C6EF372U;
            const __nv_bfloat16 bf = toBf16Stochastic(x0, seed);
            const __half h = toFp16Stochastic(x0, seed);
            const __nv_fp8_e4m3 e4 = toE4m3Stochastic(x0, seed);
            const __nv_fp8_e5m2 e5 = toE5m2Stochastic(x0, seed);
            ASSERT_EQ(__bfloat16_as_ushort(bf), __bfloat16_as_ushort((setting & kStochasticRoundingBf16) ? toBf16Stochastic<true>(x0, seed) : toBf16(x0)));
            ASSERT_EQ(__half_as_ushort(h), __half_as_ushort((setting & kStochasticRoundingFp16) ? toFp16Stochastic<true>(x0, seed) : toFp16(x0)));
            ASSERT_EQ(e4.__x, ((setting & kStochasticRoundingE4m3) ? toE4m3Stochastic<true>(x0, seed) : toE4m3(x0)).__x);
            ASSERT_EQ(e5.__x, ((setting & kStochasticRoundingE5m2) ? toE5m2Stochastic<true>(x0, seed) : toE5m2(x0)).__x);
            const __nv_bfloat162 bf2 = toBf16x2Stochastic(x0, x1, seed);
            ASSERT_EQ(__bfloat16_as_ushort(bf2.y), __bfloat16_as_ushort(toBf16Stochastic(x1, seed)));
            const __nv_fp8x4_e5m2 q = toE5m2x4Stochastic(x0, x1, x0, x1, seed);
            ASSERT_EQ(q.__x & 0xFFU, static_cast<unsigned int>(e5.__x));
            const __nv_fp8x2_e4m3 p4 = toE4m3x2Stochastic(x0, x1, seed);
            ASSERT_EQ(p4.__x & 0xFFU, static_cast<unsigned int>(e4.__x));
            differ += __bfloat16_as_ushort(toBf16Stochastic<true>(x0, seed)) != __bfloat16_as_ushort(toBf16(x0));
        }
        EXPECT_GT(differ, 1000U) << "the inputs don't tell stochastic from nearest";
    }
}

TEST(Rounding, StochasticRoundingSettingPerDtype) {
    using ThorImplementation::DataType;
    resetStochasticRounding();
    EXPECT_EQ(stochasticRoundingSetting(), kStochasticRoundingDefault);
    EXPECT_TRUE(usesStochasticRounding(DataType::BF16));
    EXPECT_FALSE(usesStochasticRounding(DataType::FP16));
    EXPECT_TRUE(usesStochasticRounding(DataType::FP8_E4M3));
    EXPECT_TRUE(usesStochasticRounding(DataType::FP8_E5M2));

    setStochasticRounding(DataType::FP8_E4M3, false);
    setStochasticRounding(DataType::FP16, true);
    EXPECT_FALSE(usesStochasticRounding(DataType::FP8_E4M3));
    EXPECT_TRUE(usesStochasticRounding(DataType::FP16));
    EXPECT_EQ(stochasticRoundingSetting(), kStochasticRoundingBf16 | kStochasticRoundingFp16 | kStochasticRoundingE5m2);

    for (const DataType other : {DataType::FP32, DataType::FP64, DataType::INT8, DataType::INT32, DataType::BOOLEAN}) {
        EXPECT_THROW(setStochasticRounding(other, true), std::invalid_argument);
        EXPECT_THROW((void)usesStochasticRounding(other), std::invalid_argument);
    }
    resetStochasticRounding();
    EXPECT_EQ(stochasticRoundingSetting(), kStochasticRoundingDefault);
}

TEST(Rounding, ArchitecturesWithTheStochasticRoundingInstruction) {
    EXPECT_TRUE(architectureHasStochasticRounding(10, 0));
    EXPECT_TRUE(architectureHasStochasticRounding(10, 3));
    EXPECT_FALSE(architectureHasStochasticRounding(8, 9));
    EXPECT_FALSE(architectureHasStochasticRounding(9, 0));
    EXPECT_FALSE(architectureHasStochasticRounding(12, 0));
    EXPECT_FALSE(architectureHasStochasticRounding(12, 1));
}

// A block's amax is the largest magnitude of its values; a NaN is not counted, and -0 counts as 0.
TEST(Rounding, AnAmaxIsTheLargestMagnitudeANanNotCounted) {
    float running = 0.0f;
    for (const float value : {0.5f, -3.0f, 2.0f, std::numeric_limits<float>::quiet_NaN(), -0.0f}) running = amaxWith(running, value);
    EXPECT_EQ(running, 3.0f);
    EXPECT_EQ(amaxWith(0.0f, -0.0f), 0.0f);
    EXPECT_EQ(amaxWith(1.0f, -std::numeric_limits<float>::infinity()), std::numeric_limits<float>::infinity());
}

// A block's scale is the least power of 2 its amax fits under, for both formats, at every binade and on both sides of
// the format's own significand (1.75); its value and its reciprocal are exact.
TEST(Rounding, ABlockScaleIsTheLeastPowerOfTwoItsAmaxFitsUnder) {
    for (const float largest : {kE4m3Largest, kE5m2Largest}) {
        for (int exponent = -149; exponent <= 127; ++exponent) {
            for (const float significand : {1.0f, 1.25f, 1.5f, 1.7499999f, 1.75f, 1.7500001f, 1.9999999f}) {
                const float amax = std::ldexp(significand, exponent);
                if (!std::isfinite(amax))
                    continue;
                const int scale = ue8m0ScaleOf(amax, largest);
                ASSERT_LE(static_cast<long double>(amax), static_cast<long double>(largest) * std::ldexp(1.0L, scale - 127))
                    << amax << " does not fit under scale " << scale;
                if (scale > 0) {
                    ASSERT_GT(static_cast<long double>(amax), static_cast<long double>(largest) * std::ldexp(1.0L, scale - 128))
                        << amax << " fits under a smaller scale than " << scale;
                    // Stored, the block's largest value is in the upper half of the format's range.
                    ASSERT_GT(amax * ue8m0Reciprocal(static_cast<unsigned char>(scale)), largest / 2.0f);
                }
                ASSERT_LE(amax * ue8m0Reciprocal(static_cast<unsigned char>(scale)), largest);
                ASSERT_EQ(static_cast<int>(ue8m0ScaleOf(-amax, largest)), scale);
            }
        }
        EXPECT_EQ(static_cast<int>(ue8m0ScaleOf(0.0f, largest)), 0);
        EXPECT_EQ(static_cast<int>(ue8m0ScaleOf(largest, largest)), 127);
        EXPECT_EQ(static_cast<int>(ue8m0ScaleOf(std::nextafter(largest, std::numeric_limits<float>::max()), largest)), 128);
        EXPECT_EQ(static_cast<int>(ue8m0ScaleOf(largest / 2.0f, largest)), 126);
        // An infinite amax takes the scale the largest finite value does.
        EXPECT_EQ(static_cast<int>(ue8m0ScaleOf(std::numeric_limits<float>::infinity(), largest)),
                  static_cast<int>(ue8m0ScaleOf(std::numeric_limits<float>::max(), largest)));
    }
    for (int scale = 0; scale <= 254; ++scale) {
        EXPECT_EQ(ue8m0Value(static_cast<unsigned char>(scale)), std::ldexp(1.0f, scale - 127));
        EXPECT_EQ(ue8m0Reciprocal(static_cast<unsigned char>(scale)), std::ldexp(1.0f, 127 - scale));
    }
}

// The scales of a matrix lie in cuBLAS's tiles: a byte each, inside the tiles' bytes, at the places cuBLAS documents
// (within a tile, outer = ((offset % 16) / 4) * 32 + offset / 16 and block = offset % 4) and the RTX 5090 read them at
// (thor_library_support_probe --case=vec32_ue8m0).
TEST(Rounding, BlockScalesLieInTheGemmsTiles) {
    EXPECT_EQ(ue8m0ScaleOffset(0, 0, 4), 0ull);
    EXPECT_EQ(ue8m0ScaleOffset(0, 1, 4), 1ull);
    EXPECT_EQ(ue8m0ScaleOffset(1, 0, 4), 16ull);
    EXPECT_EQ(ue8m0ScaleOffset(32, 0, 4), 4ull);
    EXPECT_EQ(ue8m0ScaleOffset(127, 3, 4), 511ull);
    EXPECT_EQ(ue8m0ScaleOffset(0, 4, 8), 512ull);
    EXPECT_EQ(ue8m0ScaleOffset(128, 0, 8), 1024ull);
    EXPECT_EQ(ue8m0PaddedBlocks(1), 4ull);
    EXPECT_EQ(ue8m0PaddedBlocks(128), 4ull);
    EXPECT_EQ(ue8m0PaddedBlocks(129), 8ull);
    EXPECT_EQ(ue8m0PaddedBlocks(320), 12ull);
    EXPECT_EQ(ue8m0ScaleBytes(64, 64), 512ull);
    EXPECT_EQ(ue8m0ScaleBytes(160, 320), 3072ull);
    for (int outer = 0; outer < 128; ++outer) {
        for (int block = 0; block < 4; ++block) {
            const unsigned long long offset = ue8m0ScaleOffset(outer, block, 4);
            ASSERT_EQ(((offset % 16) / 4) * 32 + offset / 16, static_cast<unsigned long long>(outer));
            ASSERT_EQ(offset % 4, static_cast<unsigned long long>(block));
        }
    }
    for (const auto &[outers, k] : std::vector<std::pair<int, int>>{{64, 64}, {160, 256}, {160, 320}, {300, 400}, {7, 33}, {513, 4096}}) {
        const unsigned long long padded = ue8m0PaddedBlocks(k);
        std::vector<bool> taken(ue8m0ScaleBytes(outers, k), false);
        for (int outer = 0; outer < outers; ++outer) {
            for (int block = 0; block < (k + kUe8m0BlockElements - 1) / kUe8m0BlockElements; ++block) {
                const unsigned long long offset = ue8m0ScaleOffset(outer, block, padded);
                ASSERT_LT(offset, taken.size()) << outers << " x " << k << ": (" << outer << ", " << block << ")";
                ASSERT_FALSE(taken[offset]) << outers << " x " << k << ": (" << outer << ", " << block << ") shares a byte";
                taken[offset] = true;
            }
        }
    }
}

// The text NVRTC compiles is the header's current text (CMake rewrites it when the header changes).
TEST(Rounding, EmbeddedHeaderIsTheHeader) {
    std::string path = __FILE__;
    const std::string suffix = "test/Utilities/Common/RoundingTest.cpp";
    if (path.size() < suffix.size() || path.compare(path.size() - suffix.size(), suffix.size(), suffix) != 0)
        GTEST_SKIP() << "this file's path (" << path << ") doesn't locate the source tree";
    path = path.substr(0, path.size() - suffix.size()) + "Utilities/Common/Rounding.h";
    std::ifstream file(path);
    if (!file)
        GTEST_SKIP() << "the source tree isn't at " << path;
    std::stringstream text;
    text << file.rdbuf();
    EXPECT_EQ(std::string(kHeaderSource), text.str());
}

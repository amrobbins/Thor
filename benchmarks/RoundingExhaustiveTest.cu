// Rounding.h over all 2^32 FP32 inputs, for every target, round to nearest and stochastic (three seeds): the host, the
// compiled kernels (scalar, pair and quad forms) and the JIT kernels (with and without --use_fast_math) must give the
// same bits. On B200 / B300 the JIT kernels use cvt.rs, so the stochastic cases check the instruction against Thor's
// software rule (Rounding.h's header comment says what to change if they disagree).
//
// Its own executable, not part of thor_tests: cmake --build . --target thor_rounding_exhaustive_test, then run it.

#include "test/Utilities/Common/RoundingTestKernels.cuh"

#include "gtest/gtest.h"

namespace {

using namespace thor_rounding_test;

void expectAgreementOverEveryInput(unsigned int target, unsigned int mode, unsigned int seed) {
    const int deviceNum = 0;
    static JitModule jit(deviceNum, false);
    static JitModule jitFastMath(deviceNum, true);
    const CheckResult r = check(deviceNum, jit, jitFastMath, target, mode, seed, 0U, 1U, 1ULL << 32);
    EXPECT_EQ(r.host.count, 0U) << "host vs compiled: " << describe(target, mode, seed, 0U, 1U, r.host);
    EXPECT_EQ(r.compiled.count, 0U) << "compiled pair / quad vs scalar: " << describe(target, mode, seed, 0U, 1U, r.compiled);
    EXPECT_EQ(r.jit.count, 0U) << "JIT vs compiled: " << describe(target, mode, seed, 0U, 1U, r.jit);
    EXPECT_EQ(r.jitFastMath.count, 0U) << "JIT (--use_fast_math) vs compiled: " << describe(target, mode, seed, 0U, 1U, r.jitFastMath);
}

const unsigned int kSeeds[] = {0x00000000U, 0x4B3C5A11U, 0xFFFFFFFFU};

}  // namespace

TEST(RoundingExhaustive, RoundToNearest) {
    for (unsigned int target = 0; target < 4; ++target)
        expectAgreementOverEveryInput(target, 0U, 0U);
}

TEST(RoundingExhaustive, Stochastic) {
    std::printf("JIT stochastic rounding on this GPU: %s\n",
                jitUsesStochasticRoundingInstruction(0) ? "cvt.rs (the instruction)" : "the software rule");
    for (unsigned int target = 0; target < 4; ++target)
        for (const unsigned int seed : kSeeds)
            expectAgreementOverEveryInput(target, 1U, seed);
}

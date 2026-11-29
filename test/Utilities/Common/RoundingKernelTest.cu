// Rounding.h on the GPU, compiled and JIT (through EquationCompiler and the embedded header), against the host, over a
// sample of the FP32 inputs: a spread over all of them and every input near each target's boundaries. All 2^32 inputs:
// thor_rounding_exhaustive_test (benchmarks/RoundingExhaustiveTest.cu).

#include "test/Utilities/Common/RoundingTestKernels.cuh"
#include "Utilities/Common/RoundingSetting.h"
#include "test/Utilities/Common/StochasticRoundingForTest.h"

#include "gtest/gtest.h"

namespace {

using namespace thor_rounding_test;

struct Run {
    unsigned int first;
    unsigned int stride;
    uint64_t count;
};

// FP32 bit patterns: a spread over every input, then 2^16 consecutive inputs from each boundary, both signs.
const Run kRuns[] = {
    {0x9E3779B9U, 4099U, 1ULL << 20},  // a spread over all 2^32 inputs (4099 is odd: every residue class)
    {0x477FE000U - 0x8000U, 1U, 1ULL << 16},  // FP16's largest finite, 65504, and past it
    {0x43E00000U - 0x8000U, 1U, 1ULL << 16},  // E4M3's, 448
    {0x47600000U - 0x8000U, 1U, 1ULL << 16},  // E5M2's, 57344
    {0x7F7F0000U, 1U, 1ULL << 17},            // BF16's largest finite, then infinity and the NaNs
    {0x33800000U - 0x8000U, 1U, 1ULL << 16},  // FP16's smallest subnormal, 2^-24
    {0x38800000U - 0x8000U, 1U, 1ULL << 16},  // FP16's smallest normal, 2^-14
    {0x3B000000U - 0x8000U, 1U, 1ULL << 16},  // E4M3's smallest subnormal, 2^-9
    {0x37800000U - 0x8000U, 1U, 1ULL << 16},  // E5M2's smallest subnormal, 2^-16
    {0x00000000U, 1U, 1ULL << 16},            // zero and the FP32 subnormals
    {0xBF800000U - 0x8000U, 1U, 1ULL << 16},  // around -1
};

const unsigned int kSeeds[] = {0x00000000U, 0x4B3C5A11U};

void expectAgreement(unsigned int target, unsigned int mode, unsigned int seed) {
    const int deviceNum = 0;
    static JitModule jit(deviceNum, false);
    static JitModule jitFastMath(deviceNum, true);
    for (const Run &run : kRuns) {
        const CheckResult r = check(deviceNum, jit, jitFastMath, target, mode, seed, run.first, run.stride, run.count);
        EXPECT_EQ(r.host.count, 0U) << "host vs compiled: " << describe(target, mode, seed, run.first, run.stride, r.host);
        EXPECT_EQ(r.compiled.count, 0U) << "compiled pair / quad vs scalar: "
                                        << describe(target, mode, seed, run.first, run.stride, r.compiled);
        EXPECT_EQ(r.jit.count, 0U) << "JIT vs compiled: " << describe(target, mode, seed, run.first, run.stride, r.jit);
        EXPECT_EQ(r.jitFastMath.count, 0U) << "JIT (--use_fast_math) vs compiled: "
                                           << describe(target, mode, seed, run.first, run.stride, r.jitFastMath);
    }
}

}  // namespace

namespace {

// A JIT kernel calling the setting-following functions (to*Stochastic): for input i, out[8 i .. 8 i + 7] hold BF16,
// FP16, E4M3, E5M2 as scalars, then the same through pairs (inputs taken two at a time) and FP8 quads.
const char *const kSettingKernelSource = R"CUDA(
#include "thor/Rounding.h"
extern "C" __global__ void thorRoundingSettingKernel(unsigned int first, unsigned int stride, unsigned int count, unsigned int seed,
                                                     unsigned short *out) {
    const unsigned int k = (blockIdx.x * blockDim.x + threadIdx.x) * 4U;
    if (k + 4U > count)
        return;
    float x[4];
    for (unsigned int j = 0; j < 4U; ++j)
        x[j] = thor::rounding::floatOfBits(first + (k + j) * stride);
    for (unsigned int j = 0; j < 4U; ++j) {
        unsigned short *o = out + 8U * (k + j);
        o[0] = __bfloat16_as_ushort(thor::rounding::toBf16Stochastic(x[j], seed));
        o[1] = __half_as_ushort(thor::rounding::toFp16Stochastic(x[j], seed));
        o[2] = thor::rounding::toE4m3Stochastic(x[j], seed).__x;
        o[3] = thor::rounding::toE5m2Stochastic(x[j], seed).__x;
    }
    for (unsigned int j = 0; j < 4U; j += 2U) {
        const __nv_bfloat162 b = thor::rounding::toBf16x2Stochastic(x[j], x[j + 1], seed);
        const __half2 h = thor::rounding::toFp16x2Stochastic(x[j], x[j + 1], seed);
        const __nv_fp8x2_e4m3 e = thor::rounding::toE4m3x2Stochastic(x[j], x[j + 1], seed);
        out[8U * (k + j) + 4U] = __bfloat16_as_ushort(b.x);
        out[8U * (k + j + 1U) + 4U] = __bfloat16_as_ushort(b.y);
        out[8U * (k + j) + 5U] = __half_as_ushort(h.x);
        out[8U * (k + j + 1U) + 5U] = __half_as_ushort(h.y);
        out[8U * (k + j) + 6U] = e.__x & 0xFFU;
        out[8U * (k + j + 1U) + 6U] = e.__x >> 8;
    }
    const __nv_fp8x4_e5m2 q = thor::rounding::toE5m2x4Stochastic(x[0], x[1], x[2], x[3], seed);
    for (unsigned int j = 0; j < 4U; ++j)
        out[8U * (k + j) + 7U] = (q.__x >> (8U * j)) & 0xFFU;
}
)CUDA";

// What each column holds on the host, which rounds as the setting in force says (the caller sets it as the kernel's).
unsigned int hostColumn(unsigned int column, float x, unsigned int seed) {
    using namespace thor::rounding;
    switch (column) {
        case 0:
        case 4:
            return __bfloat16_as_ushort(toBf16Stochastic(x, seed));
        case 1:
        case 5:
            return __half_as_ushort(toFp16Stochastic(x, seed));
        case 2:
        case 6:
            return toE4m3Stochastic(x, seed).__x;
        default:
            return toE5m2Stochastic(x, seed).__x;
    }
}

}  // namespace

// JIT kernels round as the setting they were compiled with says, per target, giving the host's bits under the same
// setting; and the setting in force when the signature is built is the one compiled in.
TEST(RoundingKernel, StochasticFunctionsFollowTheSettingTheKernelWasCompiledWith) {
    const int deviceNum = 0;
    ScopedGpu scoped(deviceNum);
    Stream stream(deviceNum);
    constexpr unsigned int kCount = 1U << 16;
    constexpr unsigned int kFirst = 0x3E000001U;  // FP32 values from 0.125 up, with discarded bits for every target
    constexpr unsigned int kStride = 0x2F3U;
    constexpr unsigned int kSeed = 0x6A09E667U;
    unsigned short *out_d = nullptr;
    CUDA_CHECK(cudaMalloc(&out_d, 8U * kCount * sizeof(unsigned short)));
    std::vector<unsigned short> out(8U * kCount);

    // Inputs where the setting matters (stochastic and nearest differ), so the test can tell the two apart.
    uint64_t settingMatters = 0;
    {
        std::vector<unsigned int> nearest(8U * kCount);
        {
            const StochasticRoundingForTest off(0U);
            for (unsigned int i = 0; i < kCount; ++i)
                for (unsigned int column = 0; column < 8; ++column)
                    nearest[8U * i + column] = hostColumn(column, thor::rounding::floatOfBits(kFirst + i * kStride), kSeed);
        }
        const StochasticRoundingForTest on(StochasticRoundingForTest::kAll);
        for (unsigned int i = 0; i < kCount; ++i)
            for (unsigned int column = 0; column < 8; ++column)
                settingMatters += hostColumn(column, thor::rounding::floatOfBits(kFirst + i * kStride), kSeed) != nearest[8U * i + column];
    }
    EXPECT_GT(settingMatters, uint64_t(kCount)) << "the inputs don't tell stochastic from nearest";

    for (const unsigned int setting :
         {0U, StochasticRoundingForTest::kAll, thor::rounding::kStochasticRoundingDefault, thor::rounding::kStochasticRoundingFp16}) {
        const std::vector<char> cubin = compileJit(kSettingKernelSource, "thorRoundingSettingKernel", deviceNum, false, setting);
        CUmodule module = nullptr;
        CUfunction kernel = nullptr;
        CU_CHECK(cuModuleLoadData(&module, cubin.data()));
        CU_CHECK(cuModuleGetFunction(&kernel, module, "thorRoundingSettingKernel"));
        unsigned int first = kFirst, stride = kStride, count = kCount, seed = kSeed;
        void *args[] = {&first, &stride, &count, &seed, &out_d};
        CU_CHECK(cuLaunchKernel(kernel, kCount / 4 / 256, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream.getStream()), args, nullptr));
        CUDA_CHECK(cudaMemcpyAsync(out.data(), out_d, out.size() * sizeof(unsigned short), cudaMemcpyDeviceToHost, stream.getStream()));
        stream.synchronize();
        CU_CHECK(cuModuleUnload(module));

        // The host, set as the kernel was compiled, gives the same bits.
        const StochasticRoundingForTest host(setting);
        uint64_t mismatches = 0;
        for (unsigned int i = 0; i < kCount; ++i) {
            const float x = thor::rounding::floatOfBits(kFirst + i * kStride);
            for (unsigned int column = 0; column < 8; ++column) {
                const unsigned int want = hostColumn(column, x, kSeed);
                if (out[8U * i + column] != want && mismatches++ < 5)
                    ADD_FAILURE() << "setting " << setting << ", column " << column << ", x " << x << ": 0x" << std::hex
                                  << out[8U * i + column] << ", want 0x" << want;
            }
        }
        EXPECT_EQ(mismatches, 0U) << "setting " << setting;
    }
    CUDA_CHECK(cudaFree(out_d));

    // The signature takes the setting in force when it is built.
    {
        const StochasticRoundingForTest defaults(thor::rounding::kStochasticRoundingDefault);
        EXPECT_EQ(signatureStochasticRounding(deviceNum), thor::rounding::kStochasticRoundingDefault);
        thor::rounding::setStochasticRounding(ThorImplementation::DataType::BF16, false);
        thor::rounding::setStochasticRounding(ThorImplementation::DataType::FP16, true);
        EXPECT_EQ(signatureStochasticRounding(deviceNum),
                  thor::rounding::kStochasticRoundingFp16 | thor::rounding::kStochasticRoundingE4m3 | thor::rounding::kStochasticRoundingE5m2);
    }
}

TEST(RoundingKernel, RoundToNearestAgreesOnHostCompiledAndJit) {
    for (unsigned int target = 0; target < 4; ++target)
        expectAgreement(target, 0U, 0U);
}

TEST(RoundingKernel, StochasticRoundingAgreesOnHostCompiledAndJit) {
    if (jitUsesStochasticRoundingInstruction(0))
        std::printf("This GPU has cvt.rs: the JIT kernels round stochastically with it.\n");
    for (unsigned int target = 0; target < 4; ++target)
        for (const unsigned int seed : kSeeds)
            expectAgreement(target, 1U, seed);
}

// A JIT source selects the sections it uses (Rounding.h, "Sections"): each section compiles under NVRTC on its own,
// FP8 brings FP16, and including the header again with another format adds that section to what is there.
TEST(RoundingKernel, EachSectionCompilesAloneAndSectionsAddUp) {
    struct Case {
        const char *name;
        const char *source;
    };
    const Case cases[] = {
        {"fp16 alone", R"(#define THOR_ROUNDING_SELECTED
#define THOR_ROUNDING_WITH_FP16
#include "thor/Rounding.h"
extern "C" __global__ void thorRoundingSection(const float *in, unsigned short *out, unsigned int seed) {
  const __half2 pair = thor::rounding::toFp16x2(in[0], in[1]);
  out[0] = __half_as_ushort(thor::rounding::toFp16(in[2])) ^ __half_as_ushort(__low2half(pair)) ^
           __half_as_ushort(thor::rounding::toFp16Stochastic(in[3], seed)) ^
           __half_as_ushort(__low2half(thor::rounding::toFp16x2Stochastic(in[0], in[1], seed)));
})"},
        {"bf16 alone", R"(#define THOR_ROUNDING_SELECTED
#define THOR_ROUNDING_WITH_BF16
#include "thor/Rounding.h"
extern "C" __global__ void thorRoundingSection(const float *in, unsigned short *out, unsigned int seed) {
  const __nv_bfloat162 pair = thor::rounding::toBf16x2(in[0], in[1]);
  out[0] = __bfloat16_as_ushort(thor::rounding::toBf16(in[2])) ^ __bfloat16_as_ushort(__low2bfloat16(pair)) ^
           __bfloat16_as_ushort(thor::rounding::toBf16Stochastic(in[3], seed)) ^
           __bfloat16_as_ushort(__low2bfloat16(thor::rounding::toBf16x2Stochastic(in[0], in[1], seed)));
})"},
        {"fp8 alone (brings fp16)", R"(#define THOR_ROUNDING_SELECTED
#define THOR_ROUNDING_WITH_FP8
#include "thor/Rounding.h"
extern "C" __global__ void thorRoundingSection(const float *in, unsigned short *out, unsigned int seed) {
  const __half2 h = thor::rounding::toFp16x2(in[0], in[1]);
  out[0] = thor::rounding::toE4m3(in[2]).__x ^ thor::rounding::toE5m2(__low2half(h)).__x ^ thor::rounding::toE4m3x2(h).__x ^
           thor::rounding::toE5m2x2(in[0], in[1]).__x ^ thor::rounding::toE4m3Stochastic(in[3], seed).__x ^
           thor::rounding::toE5m2Stochastic(in[3], seed).__x ^
           static_cast<unsigned short>(thor::rounding::toE4m3x4Stochastic(in[0], in[1], in[2], in[3], seed).__x);
})"},
        {"fp16, then bf16 added", R"(#define THOR_ROUNDING_SELECTED
#define THOR_ROUNDING_WITH_FP16
#include "thor/Rounding.h"
#define THOR_ROUNDING_SELECTED
#define THOR_ROUNDING_WITH_BF16
#include "thor/Rounding.h"
extern "C" __global__ void thorRoundingSection(const float *in, unsigned short *out, unsigned int seed) {
  out[0] = __half_as_ushort(thor::rounding::toFp16(in[0])) ^ __bfloat16_as_ushort(thor::rounding::toBf16Stochastic(in[1], seed));
})"},
    };
    for (const Case &c : cases) {
        SCOPED_TRACE(c.name);
        for (const unsigned int setting : {0U, StochasticRoundingForTest::kAll}) {
            const std::vector<char> cubin = compileJit(c.source, "thorRoundingSection", 0, false, setting);
            EXPECT_FALSE(cubin.empty());
        }
    }
}

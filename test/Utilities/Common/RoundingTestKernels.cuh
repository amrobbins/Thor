#pragma once

// Rounding.h on the GPU, compiled two ways, checked against the host: shared by RoundingKernelTest.cu (a sample of the
// FP32 inputs, in thor_tests) and benchmarks/RoundingExhaustiveTest.cu (all 2^32 of them).
//
// The device code below is written once. It is compiled here by nvcc (the compiled kernels' Rounding.h) and its text
// is compiled by NVRTC through EquationCompiler, which supplies "thor/Rounding.h" from the text embedded in the library
// (the JIT kernels' Rounding.h). Its host half is the CPU reference. For each input:
// - the compiled kernel's scalar result is the reference on the device; the host copies it and compares it with the
//   host's own result for the same input;
// - a forms kernel, compiled and JIT, recomputes the input as a scalar, within a pair and within a quad (FP8) and
//   counts every result that differs from the reference. On B200 / B300 the JIT kernels use cvt.rs
//   (compute_100a / 103a), so a stochastic mismatch there is the instruction disagreeing with Thor's software rule.

#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "test/Utilities/Common/StochasticRoundingForTest.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

// Defines its argument as code and keeps its text for NVRTC. (Comments are gone before macros expand, so they don't
// reach the string; the code may not hold preprocessor directives.)
#define THOR_ROUNDING_TEST_SOURCE(...)                                                                                    \
    __VA_ARGS__                                                                                                           \
    inline const char *thorRoundingTestJitSource() {                                                                      \
        return "#include \"thor/Rounding.h\"\n#define THOR_ROUNDING_TEST_STOCHASTIC(function) function\n" #__VA_ARGS__; \
    }

// The stochastic functions as each kind of code calls them: the plain to*Stochastic in JIT kernels (the setting they
// were compiled with, above) and on the host (the setting when called); to*Stochastic<S> in compiled kernels, which
// launch with S from the setting. The checks run with stochastic rounding on for every target, so compiled kernels
// take S = true. (The macro reaches the code with its expansion and the JIT text unexpanded.)
#ifdef __CUDA_ARCH__
#define THOR_ROUNDING_TEST_STOCHASTIC(function) function<true>
#else
#define THOR_ROUNDING_TEST_STOCHASTIC(function) function
#endif

THOR_ROUNDING_TEST_SOURCE(
    // target: 0 BF16, 1 FP16, 2 E4M3, 3 E5M2. mode: 0 round to nearest, 1 stochastic (seed; the setting on). The bits.
    __host__ __device__ inline unsigned int thorRoundingTestOne(unsigned int target, unsigned int mode, unsigned int seed, float x) {
        if (mode == 0U) {
            if (target == 0U)
                return __bfloat16_as_ushort(thor::rounding::toBf16(x));
            if (target == 1U)
                return __half_as_ushort(thor::rounding::toFp16(x));
            if (target == 2U)
                return thor::rounding::toE4m3(x).__x;
            return thor::rounding::toE5m2(x).__x;
        }
        if (target == 0U)
            return __bfloat16_as_ushort(THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toBf16Stochastic)(x, seed));
        if (target == 1U)
            return __half_as_ushort(THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toFp16Stochastic)(x, seed));
        if (target == 2U)
            return THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toE4m3Stochastic)(x, seed).__x;
        return THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toE5m2Stochastic)(x, seed).__x;
    }

    // Two values through the pair form: element 0's bits in the low 16, element 1's in the high 16.
    __host__ __device__ inline unsigned int thorRoundingTestPair(unsigned int target, unsigned int mode, unsigned int seed, float x0,
                                                                 float x1) {
        if (target == 0U) {
            const __nv_bfloat162 p = mode == 0U ? thor::rounding::toBf16x2(x0, x1) : THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toBf16x2Stochastic)(x0, x1, seed);
            return static_cast<unsigned int>(__bfloat16_as_ushort(p.x)) | (static_cast<unsigned int>(__bfloat16_as_ushort(p.y)) << 16);
        }
        if (target == 1U) {
            const __half2 p = mode == 0U ? thor::rounding::toFp16x2(x0, x1) : THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toFp16x2Stochastic)(x0, x1, seed);
            return static_cast<unsigned int>(__half_as_ushort(p.x)) | (static_cast<unsigned int>(__half_as_ushort(p.y)) << 16);
        }
        unsigned int bits;
        if (target == 2U)
            bits = mode == 0U ? thor::rounding::toE4m3x2(x0, x1).__x : THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toE4m3x2Stochastic)(x0, x1, seed).__x;
        else
            bits = mode == 0U ? thor::rounding::toE5m2x2(x0, x1).__x : THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toE5m2x2Stochastic)(x0, x1, seed).__x;
        return (bits & 0xFFU) | ((bits >> 8) << 16);
    }

    // Four FP8 values through the quad form, one byte each.
    __host__ __device__ inline unsigned int thorRoundingTestQuad(unsigned int target, unsigned int mode, unsigned int seed, const float *x) {
        if (target == 2U)
            return mode == 0U ? thor::rounding::toE4m3x4(x[0], x[1], x[2], x[3]).__x
                              : THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toE4m3x4Stochastic)(x[0], x[1], x[2], x[3], seed).__x;
        return mode == 0U ? thor::rounding::toE5m2x4(x[0], x[1], x[2], x[3]).__x
                          : THOR_ROUNDING_TEST_STOCHASTIC(thor::rounding::toE5m2x4Stochastic)(x[0], x[1], x[2], x[3], seed).__x;
    }

    // Input number i of a run: FP32 bits first + i * stride, modulo 2^32.
    __host__ __device__ inline unsigned int thorRoundingTestInputBits(unsigned long long i, unsigned int first, unsigned int stride) {
        return first + static_cast<unsigned int>(i) * stride;
    }

    extern "C" __global__ void thorRoundingTestScalar(unsigned int target, unsigned int mode, unsigned int seed, unsigned int first,
                                                      unsigned int stride, unsigned long long begin, unsigned long long count,
                                                      unsigned short *out) {
        const unsigned long long k = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (k >= count)
            return;
        const float x = thor::rounding::floatOfBits(thorRoundingTestInputBits(begin + k, first, stride));
        out[k] = static_cast<unsigned short>(thorRoundingTestOne(target, mode, seed, x));
    }

    // mismatches[0]: the count; mismatches[1]: the lowest mismatching input number.
    __device__ inline void thorRoundingTestMismatch(unsigned long long *mismatches, unsigned long long index) {
        atomicAdd(mismatches, 1ULL);
        atomicMin(mismatches + 1, index);
    }

    // Each thread: four consecutive inputs, as scalars, as two pairs and (FP8) as a quad, against expected.
    extern "C" __global__ void thorRoundingTestForms(unsigned int target, unsigned int mode, unsigned int seed, unsigned int first,
                                                     unsigned int stride, unsigned long long begin, unsigned long long count,
                                                     const unsigned short *expected, unsigned long long *mismatches) {
        const unsigned long long k = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
        if (k >= count)
            return;
        const unsigned int n = count - k < 4ULL ? static_cast<unsigned int>(count - k) : 4U;
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        unsigned int want[4] = {0U, 0U, 0U, 0U};
        bool bad[4] = {false, false, false, false};
        for (unsigned int j = 0; j < n; ++j) {
            x[j] = thor::rounding::floatOfBits(thorRoundingTestInputBits(begin + k + j, first, stride));
            want[j] = expected[k + j];
            bad[j] = thorRoundingTestOne(target, mode, seed, x[j]) != want[j];
        }
        for (unsigned int j = 0; j + 1 < n; j += 2) {
            const unsigned int pair = thorRoundingTestPair(target, mode, seed, x[j], x[j + 1]);
            bad[j] = bad[j] || (pair & 0xFFFFU) != want[j];
            bad[j + 1] = bad[j + 1] || (pair >> 16) != want[j + 1];
        }
        if (target >= 2U && n == 4U) {
            const unsigned int quad = thorRoundingTestQuad(target, mode, seed, x);
            for (unsigned int j = 0; j < 4U; ++j)
                bad[j] = bad[j] || ((quad >> (8U * j)) & 0xFFU) != want[j];
        }
        for (unsigned int j = 0; j < n; ++j)
            if (bad[j])
                thorRoundingTestMismatch(mismatches, begin + k + j);
    })

namespace thor_rounding_test {

// The cubin of source for deviceNum, compiled as every JIT kernel is (EquationCompiler::compileToLtoIr, then
// linkToCubin), with or without --use_fast_math, and with the stochastic-rounding setting the signature takes from
// RoundingSetting.h, or stochasticRounding's bits when it is not negative. In RoundingJitCompile.cpp, away from nvcc.
std::vector<char> compileJit(const char *source, const char *kernelName, int deviceNum, bool fastMath, long long stochasticRounding = -1);

// The stochastic-rounding bits of a signature built now (FusedEquation::buildSignature), also in RoundingJitCompile.cpp.
unsigned int signatureStochasticRounding(int deviceNum);

inline const char *targetName(unsigned int target) {
    static const char *const kNames[] = {"BF16", "FP16", "FP8_E4M3", "FP8_E5M2"};
    return kNames[target];
}

struct Mismatches {
    uint64_t count = 0;
    uint64_t first = UINT64_MAX;  // input number
    void add(uint64_t n, uint64_t at) {
        count += n;
        first = std::min(first, at);
    }
};

struct CheckResult {
    Mismatches host;      // the host against the compiled kernel
    Mismatches compiled;  // the compiled kernel's pair and quad forms against its scalars
    Mismatches jit;       // the JIT kernel (scalar, pair, quad) against the compiled kernel
    Mismatches jitFastMath;
};

// The JIT kernels, compiled through EquationCompiler like every JIT kernel, with and without --use_fast_math (which
// must not change a conversion: Rounding.h's are inline PTX), with stochastic rounding on for every target.
struct JitModule {
    CUmodule module = nullptr;
    CUfunction forms = nullptr;

    JitModule(int deviceNum, bool fastMath) {
        ScopedGpu scoped(deviceNum);
        CUDA_CHECK(cudaFree(nullptr));
        const std::vector<char> cubin =
            compileJit(thorRoundingTestJitSource(), "thorRoundingTestForms", deviceNum, fastMath, StochasticRoundingForTest::kAll);
        CU_CHECK(cuModuleLoadData(&module, cubin.data()));
        CU_CHECK(cuModuleGetFunction(&forms, module, "thorRoundingTestForms"));
    }
    JitModule(const JitModule &) = delete;
    JitModule &operator=(const JitModule &) = delete;
    ~JitModule() {
        if (module != nullptr)
            (void)CudaDriverApi::instance().cuModuleUnload(module);  // Thor reaches the driver through CudaDriverApi
    }
};

inline bool jitUsesStochasticRoundingInstruction(int deviceNum) {
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, deviceNum));
    return thor::rounding::architectureHasStochasticRounding(properties.major, properties.minor);
}

// Inputs first + i * stride (i < count) for one target and mode, in chunks; every path against the compiled scalars.
inline CheckResult check(int deviceNum, const JitModule &jit, const JitModule &jitFastMath, unsigned int target, unsigned int mode,
                         unsigned int seed, unsigned int first, unsigned int stride, uint64_t count) {
    constexpr uint64_t kChunk = 1ULL << 25;
    constexpr unsigned int kThreads = 256;
    ScopedGpu scoped(deviceNum);
    // A Thor stream (non-blocking): every launch and copy below is on it, ordered, and the copies to the host are
    // followed by a synchronize.
    Stream stream(deviceNum);
    const StochasticRoundingForTest setting(StochasticRoundingForTest::kAll);  // the host's to*Stochastic reads it
    CheckResult result;
    unsigned short *expected_d = nullptr;
    unsigned long long *mismatches_d = nullptr;
    CUDA_CHECK(cudaMalloc(&expected_d, kChunk * sizeof(unsigned short)));
    CUDA_CHECK(cudaMalloc(&mismatches_d, 6 * sizeof(unsigned long long)));
    std::vector<unsigned short> expected(kChunk);
    const unsigned int hostThreads = std::max(1U, std::thread::hardware_concurrency());

    for (uint64_t begin = 0; begin < count; begin += kChunk) {
        const uint64_t n = std::min(kChunk, count - begin);
        unsigned long long reset[6] = {0, UINT64_MAX, 0, UINT64_MAX, 0, UINT64_MAX};
        CUDA_CHECK(cudaMemcpyAsync(mismatches_d, reset, sizeof(reset), cudaMemcpyHostToDevice, stream.getStream()));
        unsigned long long beginArg = begin;
        unsigned long long nArg = n;
        thorRoundingTestScalar<<<static_cast<unsigned int>((n + kThreads - 1) / kThreads), kThreads, 0, stream.getStream()>>>(target, mode, seed, first, stride,
                                                                                                       beginArg, nArg, expected_d);
        CUDA_CHECK(cudaGetLastError());
        const unsigned int formBlocks = static_cast<unsigned int>((n / 4 + 1 + kThreads - 1) / kThreads);
        thorRoundingTestForms<<<formBlocks, kThreads, 0, stream.getStream()>>>(target, mode, seed, first, stride, beginArg, nArg, expected_d, mismatches_d);
        CUDA_CHECK(cudaGetLastError());
        for (int which = 0; which < 2; ++which) {
            unsigned long long *counts = mismatches_d + 2 * (which + 1);
            const unsigned short *expectedArg = expected_d;
            void *args[] = {&target, &mode, &seed, &first, &stride, &beginArg, &nArg, &expectedArg, &counts};
            CU_CHECK(cuLaunchKernel(which == 0 ? jit.forms : jitFastMath.forms,
                                    formBlocks,
                                    1,
                                    1,
                                    kThreads,
                                    1,
                                    1,
                                    0,
                                    reinterpret_cast<CUstream>(stream.getStream()),
                                    args,
                                    nullptr));
        }
        CUDA_CHECK(cudaMemcpyAsync(expected.data(), expected_d, n * sizeof(unsigned short), cudaMemcpyDeviceToHost, stream.getStream()));
        unsigned long long counts[6];
        CUDA_CHECK(cudaMemcpyAsync(counts, mismatches_d, sizeof(counts), cudaMemcpyDeviceToHost, stream.getStream()));
        stream.synchronize();
        if (counts[0] != 0)
            result.compiled.add(counts[0], counts[1]);
        if (counts[2] != 0)
            result.jit.add(counts[2], counts[3]);
        if (counts[4] != 0)
            result.jitFastMath.add(counts[4], counts[5]);

        std::vector<Mismatches> perThread(hostThreads);
        std::vector<std::thread> threads;
        for (unsigned int t = 0; t < hostThreads; ++t) {
            threads.emplace_back([&, t] {
                for (uint64_t k = t; k < n; k += hostThreads) {
                    const float x = thor::rounding::floatOfBits(thorRoundingTestInputBits(begin + k, first, stride));
                    if (thorRoundingTestOne(target, mode, seed, x) != expected[k])
                        perThread[t].add(1, begin + k);
                }
            });
        }
        for (std::thread &thread : threads)
            thread.join();
        for (const Mismatches &m : perThread)
            if (m.count != 0)
                result.host.add(m.count, m.first);
    }
    CUDA_CHECK(cudaFree(expected_d));
    CUDA_CHECK(cudaFree(mismatches_d));
    return result;
}

// One line about a mismatching input, for the failure message.
inline std::string describe(unsigned int target, unsigned int mode, unsigned int seed, unsigned int first, unsigned int stride,
                            const Mismatches &m) {
    if (m.count == 0)
        return "none";
    const unsigned int bits = thorRoundingTestInputBits(m.first, first, stride);
    const float x = thor::rounding::floatOfBits(bits);
    char text[256];
    std::snprintf(text, sizeof(text), "%llu, first at input 0x%08x (%a): host gives 0x%x (%s, %s, seed 0x%x)",
                  static_cast<unsigned long long>(m.count), bits, static_cast<double>(x), thorRoundingTestOne(target, mode, seed, x),
                  targetName(target), mode == 0U ? "nearest" : "stochastic", seed);
    return text;
}

}  // namespace thor_rounding_test

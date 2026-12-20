// Whether the device has packed FP32 arithmetic worth emitting: PTX's fma.rn.f32x2 (two FP32 multiply-adds in one
// instruction on 64-bit registers, "sm_100 or higher") against the scalar fma, compiled the way every JIT kernel is
// (EquationCompiler). The direct convolution kernels' rate is their FP32 multiply-adds a second; this says whether a
// kernel whose threads take channels in pairs could have two of them an instruction.
//
//   thor_packed_fp32_probe [--cubin-prefix=<path>]
//
// Kernels with no memory traffic: each thread runs 16 chains a = a * m + c (m, c and a's start in registers, from the
// launch's arguments and the thread's index), `iterations` times, and stores the chains' sum. Forms:
//   scalar             fmaf, as the kernels are emitted today
//   scalar_asm         the same in inline PTX (fma.rn.f32): what the inline assembly itself costs, if anything
//   packed             8 fma.rn.f32x2 an iteration, the chains kept in 64-bit registers two a register
//   packed_from_floats the chains kept as floats, put in pairs and taken out of them around every instruction
//                      (mov.b64 with a pair of 32-bit registers): what a kernel would pay whose values are not
//                      already in pairs
// Each form is compiled alone, so one the compiler or the linker refuses is a line with its message and the others
// still run. A row is the fastest of 7 runs of SMs x 8 blocks of 256 threads: ps_per_lane is the time a multiply-add
// takes, slots_per_lane that time in FP32 issue slots (SMs x 128 lanes at the reported clock; 1 is a scalar FMA every
// slot, 0.5 would be two a slot), and same_bits whether every thread's sum is the scalar form's (the same operations
// in the same order, so it is unless a lane is not an IEEE fma).
//
// --cubin-prefix writes each form's kernel to <path>-<form>.cubin: cuobjdump -sass <file> lists it.

#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

// The chains' values, the same in every form: lane i of thread t.
const char* kPrologue = R"SRC(
#define THOR_LANES 16
#define THOR_START(i) (seed + 0.001f * (float)(t & 1023u) + (float)(i))
#define THOR_SCALE(i) (scale + 0.015625f * (float)(i))
#define THOR_TERM(i) (term + 0.125f * (float)(i))

__device__ __forceinline__ unsigned long long thorPair(float low, float high) {
    return (unsigned long long)__float_as_uint(low) | ((unsigned long long)__float_as_uint(high) << 32);
}
__device__ __forceinline__ float thorLow(unsigned long long pair) { return __uint_as_float((unsigned int)pair); }
__device__ __forceinline__ float thorHigh(unsigned long long pair) { return __uint_as_float((unsigned int)(pair >> 32)); }
)SRC";

const char* kScalar = R"SRC(
extern "C" __global__ void thorProbe(float seed, float scale, float term, int iterations, float* out) {
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    float a[THOR_LANES], m[THOR_LANES], c[THOR_LANES];
    for (int i = 0; i < THOR_LANES; ++i) {
        a[i] = THOR_START(i);
        m[i] = THOR_SCALE(i);
        c[i] = THOR_TERM(i);
    }
    for (int n = 0; n < iterations; ++n) {
#pragma unroll
        for (int i = 0; i < THOR_LANES; ++i) a[i] = fmaf(a[i], m[i], c[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < THOR_LANES; ++i) sum += a[i];
    out[t] = sum;
}
)SRC";

const char* kScalarAsm = R"SRC(
__device__ __forceinline__ float thorFma(float a, float b, float c) {
    float d;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

extern "C" __global__ void thorProbe(float seed, float scale, float term, int iterations, float* out) {
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    float a[THOR_LANES], m[THOR_LANES], c[THOR_LANES];
    for (int i = 0; i < THOR_LANES; ++i) {
        a[i] = THOR_START(i);
        m[i] = THOR_SCALE(i);
        c[i] = THOR_TERM(i);
    }
    for (int n = 0; n < iterations; ++n) {
#pragma unroll
        for (int i = 0; i < THOR_LANES; ++i) a[i] = thorFma(a[i], m[i], c[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < THOR_LANES; ++i) sum += a[i];
    out[t] = sum;
}
)SRC";

const char* kPacked = R"SRC(
__device__ __forceinline__ unsigned long long thorFma2(unsigned long long a, unsigned long long b, unsigned long long c) {
    unsigned long long d;
    asm volatile("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
    return d;
}

extern "C" __global__ void thorProbe(float seed, float scale, float term, int iterations, float* out) {
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long a[THOR_LANES / 2], m[THOR_LANES / 2], c[THOR_LANES / 2];
    for (int i = 0; i < THOR_LANES / 2; ++i) {
        a[i] = thorPair(THOR_START(2 * i), THOR_START(2 * i + 1));
        m[i] = thorPair(THOR_SCALE(2 * i), THOR_SCALE(2 * i + 1));
        c[i] = thorPair(THOR_TERM(2 * i), THOR_TERM(2 * i + 1));
    }
    for (int n = 0; n < iterations; ++n) {
#pragma unroll
        for (int i = 0; i < THOR_LANES / 2; ++i) a[i] = thorFma2(a[i], m[i], c[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < THOR_LANES / 2; ++i) {
        sum += thorLow(a[i]);
        sum += thorHigh(a[i]);
    }
    out[t] = sum;
}
)SRC";

const char* kPackedFromFloats = R"SRC(
__device__ __forceinline__ void thorFma2(float& a0, float& a1, float b0, float b1, float c0, float c1) {
    float d0, d1;
    asm volatile("{ .reg .b64 a, b, c, d; mov.b64 a, {%2, %3}; mov.b64 b, {%4, %5}; mov.b64 c, {%6, %7}; "
        "fma.rn.f32x2 d, a, b, c; mov.b64 {%0, %1}, d; }"
        : "=f"(d0), "=f"(d1)
        : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1));
    a0 = d0;
    a1 = d1;
}

extern "C" __global__ void thorProbe(float seed, float scale, float term, int iterations, float* out) {
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    float a[THOR_LANES], m[THOR_LANES], c[THOR_LANES];
    for (int i = 0; i < THOR_LANES; ++i) {
        a[i] = THOR_START(i);
        m[i] = THOR_SCALE(i);
        c[i] = THOR_TERM(i);
    }
    for (int n = 0; n < iterations; ++n) {
#pragma unroll
        for (int i = 0; i < THOR_LANES; i += 2) thorFma2(a[i], a[i + 1], m[i], m[i + 1], c[i], c[i + 1]);
    }
    float sum = 0.0f;
    for (int i = 0; i < THOR_LANES; ++i) sum += a[i];
    out[t] = sum;
}
)SRC";

struct Form {
    const char* name;
    const char* source;
};

const Form kForms[] = {{"scalar", kScalar}, {"scalar_asm", kScalarAsm}, {"packed", kPacked}, {"packed_from_floats", kPackedFromFloats}};

constexpr unsigned int kThreads = 256;
constexpr unsigned int kLanes = 16;

}  // namespace

int main(int argc, char** argv) {
    std::string cubin_prefix;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--cubin-prefix=", 0) == 0) {
            cubin_prefix = arg.substr(15);
        } else {
            std::fprintf(stderr, "usage: thor_packed_fp32_probe [--cubin-prefix=<path>]\n");
            return 2;
        }
    }

    try {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaFree(nullptr));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
        int sms = 0;
        int clock_khz = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
        std::printf("# thor_packed_fp32_probe device=%s sm=%d%d sms=%d clock_mhz=%d\n", properties.name, properties.major, properties.minor, sms,
                    clock_khz / 1000);

        const unsigned int blocks = static_cast<unsigned int>(sms) * 8U;
        const size_t threads = static_cast<size_t>(blocks) * kThreads;
        int iterations = 2048;
        const double lanes = static_cast<double>(threads) * iterations * kLanes;
        const double slots_per_ps = 1.0e-12 * clock_khz * 1.0e3 * sms * 128.0;
        float* out_d = nullptr;
        CUDA_CHECK(cudaMalloc(&out_d, threads * sizeof(float)));
        cudaEvent_t begin;
        cudaEvent_t end;
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));

        const EquationSignature signature = FusedEquation::buildSignature(0, 0, /*use_fast_math=*/false);
        std::vector<float> scalar_sums;
        std::printf("probe,form,compiled,ps_per_lane,slots_per_lane,lanes_per_second,registers,same_bits\n");
        for (const Form& form : kForms) {
            std::vector<char> cubin;
            try {
                const std::vector<char> lto = EquationCompiler::compileToLtoIr(std::string(kPrologue) + form.source, "thorProbe", signature);
                cubin = EquationCompiler::linkToCubin(lto, signature);
            } catch (const std::exception& e) {
                // The answer for this form: the device's compiler or linker does not take it.
                std::printf("probe,%s,no,,,,,\n", form.name);
                std::printf("# %s did not compile: %s\n", form.name, e.what());
                continue;
            }
            if (!cubin_prefix.empty()) {
                const std::string path = cubin_prefix + "-" + form.name + ".cubin";
                std::ofstream file(path, std::ios::binary);
                file.write(cubin.data(), static_cast<std::streamsize>(cubin.size()));
                if (!file) throw std::runtime_error("could not write " + path);
            }
            CUmodule module = nullptr;
            CU_CHECK(cuModuleLoadData(&module, cubin.data()));
            CUfunction kernel = nullptr;
            CU_CHECK(cuModuleGetFunction(&kernel, module, "thorProbe"));
            int registers = 0;
            CU_CHECK(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));

            // Chains that settle (a scale under 1): every value stays a normal number however long the run is.
            float seed = 1.0f, scale = 0.5f, term = 1.0f;
            void* args[] = {&seed, &scale, &term, &iterations, &out_d};
            CU_CHECK(cuLaunchKernel(kernel, blocks, 1, 1, kThreads, 1, 1, 0, nullptr, args, nullptr));  // warm
            float best_ms = 1.0e30f;
            for (int run = 0; run < 7; ++run) {
                CUDA_CHECK(cudaEventRecord(begin, nullptr));
                CU_CHECK(cuLaunchKernel(kernel, blocks, 1, 1, kThreads, 1, 1, 0, nullptr, args, nullptr));
                CUDA_CHECK(cudaEventRecord(end, nullptr));
                CUDA_CHECK(cudaEventSynchronize(end));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                best_ms = std::min(best_ms, ms);
            }
            // The bits are compared on a run short enough that the chains have not all settled to the same values.
            int few = 5;
            void* few_args[] = {&seed, &scale, &term, &few, &out_d};
            CU_CHECK(cuLaunchKernel(kernel, blocks, 1, 1, kThreads, 1, 1, 0, nullptr, few_args, nullptr));
            std::vector<float> sums(threads);
            CUDA_CHECK(cudaMemcpy(sums.data(), out_d, threads * sizeof(float), cudaMemcpyDeviceToHost));
            if (scalar_sums.empty()) scalar_sums = sums;
            const bool same = std::memcmp(sums.data(), scalar_sums.data(), threads * sizeof(float)) == 0;

            const double ps = static_cast<double>(best_ms) * 1.0e9 / lanes;
            std::printf("probe,%s,yes,%.3f,%.3f,%.4g,%d,%s\n", form.name, ps, ps * slots_per_ps, 1.0e12 / ps, registers, same ? "yes" : "no");
            CU_CHECK(cuModuleUnload(module));
        }
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));
        CUDA_CHECK(cudaFree(out_d));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_packed_fp32_probe: %s\n", e.what());
        return 1;
    }
    return 0;
}

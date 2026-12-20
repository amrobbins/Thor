// Thor's normal CDF (thor::math::normcdf, Utilities/Common/DeviceMath.h) against CUDA's normcdff: accuracy over every
// FP32 input, and the cost of GELU's forward and backward with each. Both are compiled the way every JIT kernel is
// (EquationCompiler, with "thor/Math.h" embedded).
//
//   thor_normcdf_benchmark [--skip-accuracy] [--cubin=<file>]
//
// Accuracy: for every FP32 input but NaNs, the error in FP32 ulps of the exact value (CUDA's double normcdf, a few
// double ulps). Rows give the largest error, the input it is at, the mean, and how many inputs are more than 1 ulp
// off. The erff row is Phi as 0.5 * (1 + erff(z / sqrt 2)), the form GELU is often written in, for comparison.
//
// Cost: kernels with no memory traffic, each thread a sweep of z over [-8, 8) in steps of 1/128, from its own start.
// gelu_forward is z * Phi(z). gelu_backward is AutoDiff's derivative of it, Phi(z) + z * (0.3989... * expf(-0.5 z z)),
// as the emitted kernels compute it. Each row is the fastest of 7 runs of SMs x 8 blocks of 256 threads, 8192 values
// each. ps_over_loop is the time per value less the loop's own (a kernel that adds max(z, 0)); slots is that time
// in FP32 issue slots (SMs x 128 lanes at the reported clock), an estimate of the instructions a value costs.
//
// --cubin writes the compiled kernels: cuobjdump -sass <file> lists them.

#include "Utilities/Common/DeviceMathSource.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

const char* kSource = R"SRC(
#include "thor/Math.h"

__device__ __forceinline__ float thorErffPhi(float z) { return 0.5f * (1.0f + erff(z * 0.70710678118654752f)); }

// An FP32 value's error against a double reference, in FP32 ulps of the reference (subnormal ulps below the normal
// range).
__device__ __forceinline__ double thorUlpError(float value, double reference) {
    int exponent = 0;
    (void)frexp(fabs(reference), &exponent);
    const int ulp_exponent = (exponent - 1 < -126 ? -126 : exponent - 1) - 23;
    return fabs((double)value - reference) / ldexp(1.0, ulp_exponent);
}

// worst[f]: (error in 1/1024 ulps) << 32 | input bits, the largest. sums[f]: the errors' sum. over[f]: inputs more
// than 1 ulp off. f: 0 Thor, 1 normcdff, 2 the erff form.
extern "C" __global__ void thorNormcdfAccuracy(unsigned long long first, unsigned long long count,
                                               unsigned long long* worst, double* sums, unsigned long long* over) {
    unsigned long long local_worst[3] = {0, 0, 0};
    double local_sum[3] = {0.0, 0.0, 0.0};
    unsigned long long local_over[3] = {0, 0, 0};
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const unsigned int bits = (unsigned int)(first + i);
        const float z = __uint_as_float(bits);
        if (z != z) continue;
        const double reference = normcdf((double)z);
        const float values[3] = {thor::math::normcdf(z), normcdff(z), thorErffPhi(z)};
        for (int f = 0; f < 3; ++f) {
            const double error = thorUlpError(values[f], reference);
            local_sum[f] += error;
            local_over[f] += error > 1.0 ? 1ULL : 0ULL;
            const double scaled = fmin(error * 1024.0, 4.0e9);
            const unsigned long long key = ((unsigned long long)scaled << 32) | bits;
            local_worst[f] = key > local_worst[f] ? key : local_worst[f];
        }
    }
    for (int f = 0; f < 3; ++f) {
        atomicMax(worst + f, local_worst[f]);
        atomicAdd(sums + f, local_sum[f]);
        atomicAdd(over + f, local_over[f]);
    }
}

#define THOR_GELU_KERNELS(NAME, PHI)                                                                                   \
    extern "C" __global__ void NAME##GeluForward(float start, int iterations, float* out) {                           \
        const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;                                                  \
        float z = start + 0.0078125f * (float)(t & 2047u);                                                             \
        float acc = 0.0f;                                                                                              \
        for (int i = 0; i < iterations; ++i) {                                                                         \
            acc += z * PHI(z);                                                                                         \
            z += 0.0078125f;                                                                                           \
            z = z >= 8.0f ? z - 16.0f : z;                                                                             \
        }                                                                                                              \
        out[t] = acc;                                                                                                  \
    }                                                                                                                  \
    extern "C" __global__ void NAME##GeluBackward(float start, int iterations, float* out) {                          \
        const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;                                                  \
        float z = start + 0.0078125f * (float)(t & 2047u);                                                             \
        float acc = 0.0f;                                                                                              \
        for (int i = 0; i < iterations; ++i) {                                                                         \
            acc += PHI(z) + z * (0.3989422804014327f * expf(-0.5f * (z * z)));                                          \
            z += 0.0078125f;                                                                                           \
            z = z >= 8.0f ? z - 16.0f : z;                                                                             \
        }                                                                                                              \
        out[t] = acc;                                                                                                  \
    }

THOR_GELU_KERNELS(thor, thor::math::normcdf)
THOR_GELU_KERNELS(normcdff, normcdff)
THOR_GELU_KERNELS(erff, thorErffPhi)

extern "C" __global__ void loopOnly(float start, int iterations, float* out) {
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    float z = start + 0.0078125f * (float)(t & 2047u);
    float acc = 0.0f;
    for (int i = 0; i < iterations; ++i) {
        acc += fmaxf(z, 0.0f);
        z += 0.0078125f;
        z = z >= 8.0f ? z - 16.0f : z;
    }
    out[t] = acc;
}
)SRC";

const char* const kFunctionNames[3] = {"thor", "normcdff", "erff"};

CUfunction function(CUmodule module, const std::string& name) {
    CUfunction f = nullptr;
    CU_CHECK(cuModuleGetFunction(&f, module, name.c_str()));
    return f;
}

void accuracy(CUmodule module) {
    const CUfunction kernel = function(module, "thorNormcdfAccuracy");
    unsigned long long* worst_d = nullptr;
    double* sums_d = nullptr;
    unsigned long long* over_d = nullptr;
    CUDA_CHECK(cudaMalloc(&worst_d, 3 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&sums_d, 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&over_d, 3 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(worst_d, 0, 3 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(sums_d, 0, 3 * sizeof(double)));
    CUDA_CHECK(cudaMemset(over_d, 0, 3 * sizeof(unsigned long long)));

    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    constexpr unsigned long long kChunk = 1ULL << 30;
    for (unsigned long long first = 0; first < (1ULL << 32); first += kChunk) {
        unsigned long long count = kChunk;
        void* args[] = {&first, &count, &worst_d, &sums_d, &over_d};
        CU_CHECK(cuLaunchKernel(kernel, static_cast<unsigned int>(sms) * 16U, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long worst[3];
    double sums[3];
    unsigned long long over[3];
    CUDA_CHECK(cudaMemcpy(worst, worst_d, sizeof(worst), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sums, sums_d, sizeof(sums), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(over, over_d, sizeof(over), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(worst_d));
    CUDA_CHECK(cudaFree(sums_d));
    CUDA_CHECK(cudaFree(over_d));

    const double inputs = 4278190082.0;  // 2^32 less the NaNs (2^24 - 2 of them)
    std::printf("accuracy,function,max_ulp,max_at,mean_ulp,over_1ulp\n");
    for (int f = 0; f < 3; ++f) {
        const unsigned int bits = static_cast<unsigned int>(worst[f] & 0xFFFFFFFFULL);
        float at = 0.0f;
        static_assert(sizeof(at) == sizeof(bits));
        __builtin_memcpy(&at, &bits, sizeof(at));
        std::printf("accuracy,%s,%.3f,%.9g,%.4f,%llu\n",
                    kFunctionNames[f],
                    static_cast<double>(worst[f] >> 32) / 1024.0,
                    static_cast<double>(at),
                    sums[f] / inputs,
                    over[f]);
    }
}

void timing(CUmodule module) {
    int sms = 0;
    int clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    const unsigned int blocks = static_cast<unsigned int>(sms) * 8U;
    constexpr unsigned int kThreads = 256;
    int iterations = 8192;
    const double values = static_cast<double>(blocks) * kThreads * iterations;
    float* out_d = nullptr;
    CUDA_CHECK(cudaMalloc(&out_d, static_cast<size_t>(blocks) * kThreads * sizeof(float)));
    cudaEvent_t begin;
    cudaEvent_t end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));

    const auto best_ps = [&](CUfunction kernel) {
        float start = -8.0f;
        void* args[] = {&start, &iterations, &out_d};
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
        return static_cast<double>(best_ms) * 1.0e9 / values;
    };
    const auto registers = [](CUfunction kernel) {
        int count = 0;
        CU_CHECK(cuFuncGetAttribute(&count, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));
        return count;
    };

    const double loop_ps = best_ps(function(module, "loopOnly"));
    const double slots_per_ps = 1.0e-12 * clock_khz * 1.0e3 * sms * 128.0;
    std::printf("# sms=%d clock_mhz=%d loop_ps=%.3f\n", sms, clock_khz / 1000, loop_ps);
    std::printf("timing,function,pass,ps_per_value,ps_over_loop,slots,registers\n");
    for (const char* pass : {"Forward", "Backward"}) {
        for (const char* name : kFunctionNames) {
            const CUfunction kernel = function(module, std::string(name) + "Gelu" + pass);
            const double ps = best_ps(kernel);
            std::printf("timing,%s,gelu_%s,%.3f,%.3f,%.1f,%d\n",
                        name,
                        std::string(pass) == "Forward" ? "forward" : "backward",
                        ps,
                        ps - loop_ps,
                        (ps - loop_ps) * slots_per_ps,
                        registers(kernel));
        }
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaFree(out_d));
}

}  // namespace

int main(int argc, char** argv) {
    bool run_accuracy = true;
    std::string cubin_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--skip-accuracy") {
            run_accuracy = false;
        } else if (arg.rfind("--cubin=", 0) == 0) {
            cubin_path = arg.substr(8);
        } else {
            std::fprintf(stderr, "usage: thor_normcdf_benchmark [--skip-accuracy] [--cubin=<file>]\n");
            return 2;
        }
    }

    try {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaFree(nullptr));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
        std::printf("# thor_normcdf_benchmark device=%s sm=%d%d\n", properties.name, properties.major, properties.minor);

        const EquationSignature signature = FusedEquation::buildSignature(0, 0, /*use_fast_math=*/false);
        const std::vector<char> lto = EquationCompiler::compileToLtoIr(kSource, "thorNormcdfAccuracy", signature);
        const std::vector<char> cubin = EquationCompiler::linkToCubin(lto, signature);
        if (!cubin_path.empty()) {
            std::ofstream file(cubin_path, std::ios::binary);
            file.write(cubin.data(), static_cast<std::streamsize>(cubin.size()));
            if (!file) throw std::runtime_error("could not write " + cubin_path);
        }
        CUmodule module = nullptr;
        CU_CHECK(cuModuleLoadData(&module, cubin.data()));

        if (run_accuracy) accuracy(module);
        timing(module);

        CU_CHECK(cuModuleUnload(module));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_normcdf_benchmark: %s\n", e.what());
        return 1;
    }
    return 0;
}

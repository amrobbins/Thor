// What Utilities/Common/Rounding.h (included by every JIT kernel with a narrow float since 1744, as "thor/Rounding.h")
// costs a JIT compile. Every compile goes through EquationCompiler, as a fused kernel's does: compileToLtoIr (NVRTC,
// with the embedded header) then linkToCubin (nvJitLink). NVRTC keeps no cache, so each sample is a full compile.
//
// Part 1, the header alone: one small FP32 -> FP16 kernel, compiled with
//   fp16                 #include <cuda_fp16.h> and __float2half_rn   (what an FP16-only kernel included before 1744)
//   all_types            + <cuda_bf16.h> and <cuda_fp8.h>
//   rounding_fp16        thor/Rounding.h with only its FP16 section selected (what the emitters write since 1753)
//   rounding_everything  thor/Rounding.h with every section (what the emitters wrote from 1744 to 1752)
//   rounding_all_forms   every section, calling every family the emitters use (pairs, FP8, stochastic)
// rounding_fp16 - fp16 is what the header adds to an FP16-only kernel now; rounding_everything - all_types is the
// header's own text when every section is parsed.
//
// Part 2, emitted kernels: CudaSourceEmitter::emitFlat's source for representative flat expressions (FP16, BF16, FP8,
// FP32, an Adam-like BF16 update with stochastic rounding), compiled the same way: the time a fused kernel's compile
// takes, for scale.
//
// Reported: the median and best ms of --samples compiles (default 10, after one warmup) of each case, split into NVRTC
// and link.

#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr const char* kKernelBody = R"(
extern "C" __global__ void rounding_compile_probe(const float* in, OUT_T* out, unsigned int n) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = CONVERT(in[i]);
}
)";

std::string probeSource(const std::string& includes, const std::string& outType, const std::string& convert) {
    return includes + "#define OUT_T " + outType + "\n#define CONVERT(x) " + convert + "\n" + kKernelBody;
}

const char* kAllFormsSource = R"(#include "thor/Rounding.h"
extern "C" __global__ void rounding_compile_probe(const float4* in, unsigned int* out, unsigned int n, unsigned int seed) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 v = in[i];
  const __half2 h = thor::rounding::toFp16x2(v.x, v.y);
  const __nv_bfloat162 b = thor::rounding::toBf16x2(v.z, v.w);
  const __nv_fp8x2_e4m3 e4 = thor::rounding::toE4m3x2(h);
  const __nv_fp8x2_e5m2 e5 = thor::rounding::toE5m2x2(v.x, v.w);
  const __nv_bfloat16 sb = thor::rounding::toBf16Stochastic(v.x, seed);
  const __half sh = thor::rounding::toFp16Stochastic(v.y, seed);
  const __nv_fp8_e4m3 s4 = thor::rounding::toE4m3Stochastic(v.z, seed);
  const __nv_fp8_e5m2 s5 = thor::rounding::toE5m2Stochastic(v.w, seed);
  out[i] = __half_as_ushort(__low2half(h)) ^ __bfloat16_as_ushort(__low2bfloat16(b)) ^ e4.__x ^ e5.__x ^
           __bfloat16_as_ushort(sb) ^ __half_as_ushort(sh) ^ s4.__x ^ s5.__x;
}
)";

std::string emittedFlat(const Expression& output, const std::vector<DataType>& inputDTypes) {
    PhysicalOutputs outputs = Expression::outputs({{"output", output}}).physicalOutputs();
    resolveOutputsDTypesInPlace(outputs, inputDTypes);
    auto stages = EquationCompiler::splitAtReductionBoundaries(outputs);
    if (stages.size() != 1u || stages[0].kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("expected one fused stage");
    }
    return CudaSourceEmitter::emitFlat(stages[0], "rounding_compile_probe");
}

std::string emittedAxpb(DataType dtype) {
    const Expression x = Expression::input("x", dtype, dtype);
    const Expression y = Expression::input("y", dtype, dtype);
    const Expression a = Expression::runtimeScalar("a", DataType::FP32, DataType::FP32);
    return emittedFlat((x * a + y).withOutputDType(dtype), {dtype, dtype, DataType::FP32});
}

// The shape of a BF16 Adam weight update: w - lr * m / (sqrt(v) + eps), rounded stochastically into BF16.
std::string emittedAdamLikeBf16() {
    const Expression w = Expression::input("w", DataType::BF16, DataType::BF16);
    const Expression m = Expression::input("m", DataType::BF16, DataType::BF16);
    const Expression v = Expression::input("v", DataType::BF16, DataType::BF16);
    const Expression lr = Expression::runtimeScalar("lr", DataType::FP32, DataType::FP32);
    const Expression seed = Expression::runtimeScalar("seed", DataType::FP32, DataType::FP32);
    const Expression next = (w - lr * m / (v.sqrt() + Expression::constantScalar(1e-8))).withOutputDType(DataType::FP32);
    return emittedFlat(next.stochasticRound(DataType::BF16, seed),
                       {DataType::BF16, DataType::BF16, DataType::BF16, DataType::FP32, DataType::FP32});
}

struct Timing {
    double nvrtcMedian = 0.0;
    double nvrtcBest = 0.0;
    double linkMedian = 0.0;
    double totalMedian = 0.0;
};

Timing timeCompiles(const std::string& source, const EquationSignature& signature, int samples) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> nvrtc;
    std::vector<double> link;
    std::vector<double> total;
    for (int s = -1; s < samples; ++s) {  // s = -1: warmup
        const auto t0 = Clock::now();
        const std::vector<char> lto = EquationCompiler::compileToLtoIr(source, "rounding_compile_probe", signature);
        const auto t1 = Clock::now();
        const std::vector<char> cubin = EquationCompiler::linkToCubin(lto, signature);
        const auto t2 = Clock::now();
        if (cubin.empty()) throw std::runtime_error("empty cubin");
        if (s < 0) continue;
        nvrtc.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        link.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        total.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    return Timing{median(nvrtc), *std::min_element(nvrtc.begin(), nvrtc.end()), median(link), median(total)};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int samples = 10;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg.rfind("--samples=", 0) == 0) {
                samples = std::max(1, std::atoi(arg.c_str() + 10));
            } else if (arg == "--help" || arg == "-h") {
                std::printf("thor_rounding_jit_compile_benchmark [--samples=N]\n");
                return 0;
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        const EquationSignature signature = FusedEquation::buildSignature(0, 0, false);

        const std::vector<std::pair<std::string, std::string>> headerCases{
            {"fp16", probeSource("#include <cuda_fp16.h>\n", "__half", "__float2half_rn(x)")},
            {"all_types", probeSource("#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#include <cuda_fp8.h>\n", "__half", "__float2half_rn(x)")},
            {"rounding_fp16",
             probeSource("#include <cuda_fp16.h>\n#define THOR_ROUNDING_SELECTED\n#define THOR_ROUNDING_WITH_FP16\n#include \"thor/Rounding.h\"\n",
                         "__half",
                         "thor::rounding::toFp16(x)")},
            {"rounding_everything", probeSource("#include <cuda_fp16.h>\n#include \"thor/Rounding.h\"\n", "__half", "thor::rounding::toFp16(x)")},
            {"rounding_all_forms", kAllFormsSource},
        };
        const std::vector<std::pair<std::string, std::string>> emittedCases{
            {"flat_fp16", emittedAxpb(DataType::FP16)},
            {"flat_bf16", emittedAxpb(DataType::BF16)},
            {"flat_fp8_e4m3", emittedAxpb(DataType::FP8_E4M3)},
            {"flat_fp32", emittedAxpb(DataType::FP32)},
            {"adam_like_bf16_stochastic", emittedAdamLikeBf16()},
        };

        std::printf("%-27s %12s %10s %10s %11s\n", "case", "nvrtc_ms", "best_ms", "link_ms", "total_ms");
        double fp16Ms = 0.0;
        double allTypesMs = 0.0;
        double roundingFp16Ms = 0.0;
        double roundingEverythingMs = 0.0;
        for (const auto& [name, source] : headerCases) {
            const Timing t = timeCompiles(source, signature, samples);
            std::printf("%-27s %12.2f %10.2f %10.2f %11.2f\n", name.c_str(), t.nvrtcMedian, t.nvrtcBest, t.linkMedian, t.totalMedian);
            std::fflush(stdout);
            if (name == "fp16") fp16Ms = t.totalMedian;
            if (name == "all_types") allTypesMs = t.totalMedian;
            if (name == "rounding_fp16") roundingFp16Ms = t.totalMedian;
            if (name == "rounding_everything") roundingEverythingMs = t.totalMedian;
        }
        std::printf("\nRounding.h added to an FP16-only kernel, FP16 section only:  %+.2f ms (rounding_fp16 - fp16)\n",
                    roundingFp16Ms - fp16Ms);
        std::printf("Rounding.h added to an FP16-only kernel, every section:     %+.2f ms (rounding_everything - fp16)\n",
                    roundingEverythingMs - fp16Ms);
        std::printf("Rounding.h's own text, every section (types included):     %+.2f ms (rounding_everything - all_types)\n\n",
                    roundingEverythingMs - allTypesMs);
        for (const auto& [name, source] : emittedCases) {
            const Timing t = timeCompiles(source, signature, samples);
            std::printf("%-27s %12.2f %10.2f %10.2f %11.2f\n", name.c_str(), t.nvrtcMedian, t.nvrtcBest, t.linkMedian, t.totalMedian);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

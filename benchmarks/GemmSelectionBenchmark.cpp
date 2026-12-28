// thor_gemm_selection_benchmark: how repeatable Thor's measured cuBLASLt kernel choice is.
//
// Thor picks a cuBLASLt algorithm for each GEMM shape by a timed contest (CublasMatrixMultiply::chooseOptimalGemmKernel):
// about 100 heuristic candidates in rotated rounds, each sample on fresh copies of the operands so that the contest is
// cold (DRAM, not L2). This benchmark repeats the choice for a set of shapes in one process (clearing the selection
// cache between repeats) and, for every kernel chosen, reports:
//   contest_us  the chosen kernel's mean time in the contest (cold)
//   cold_us     its median time re-measured with operands rotating through about 3x L2, back to back
//   warm_us     its median time on one set of operands, back to back (L2-resident when they fit)
//   select_ms   the wall time of the selection
// The summary groups the selections by kernel configuration.
//
// The contest times batches of back-to-back launches behind a hold kernel, so contest_us should be close to cold_us.
// (With a new event pair a launch, it timed the host: small GEMMs ran faster than the host launched them, contest
// times were 1.6x to 5x cold_us with large noise, and 512^3 BF16 got a different kernel in every process, up to 1.4x
// slower, and small_k4 up to 1.8x slower.)
//
// Usage: thor_gemm_selection_benchmark [--repeats=N] [--case=NAME] [--print-contest]
//   --print-contest prints the full contest (every candidate's time) for each selection.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernel.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

struct Case {
    std::string name;
    DataType dtype;
    int m;
    int n;
    int k;
    bool transpose_a;  // A stored [k, m]
    bool transpose_b;  // B stored [n, k]
    int batch;
};

const char* dtypeName(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "fp32";
        case DataType::BF16:
            return "bf16";
        case DataType::FP16:
            return "fp16";
        default:
            return "?";
    }
}

struct Layout {
    int rows_a, cols_a, ld_a;
    int rows_b, cols_b, ld_b;
    int rows_d, ld_d;
    CublasStridedBatchConfig batch = CublasStridedBatchConfig::single();
    uint64_t elements_a, elements_b, elements_d;
};

Layout layoutOf(const Case& c) {
    Layout l;
    l.rows_a = c.transpose_a ? c.k : c.m;
    l.cols_a = c.transpose_a ? c.m : c.k;
    l.ld_a = l.cols_a;
    l.rows_b = c.transpose_b ? c.n : c.k;
    l.cols_b = c.transpose_b ? c.k : c.n;
    l.ld_b = l.cols_b;
    l.rows_d = c.m;
    l.ld_d = c.n;
    const uint64_t matrix_a = static_cast<uint64_t>(l.rows_a) * l.ld_a;
    const uint64_t matrix_b = static_cast<uint64_t>(l.rows_b) * l.ld_b;
    const uint64_t matrix_d = static_cast<uint64_t>(l.rows_d) * l.ld_d;
    l.elements_a = matrix_a * c.batch;
    l.elements_b = matrix_b * c.batch;
    l.elements_d = matrix_d * c.batch;
    if (c.batch > 1) {
        l.batch = CublasStridedBatchConfig::strided(c.batch,
                                                    static_cast<int64_t>(matrix_a),
                                                    static_cast<int64_t>(matrix_b),
                                                    static_cast<int64_t>(matrix_d),
                                                    static_cast<int64_t>(matrix_d));
    }
    return l;
}

// The same calls Expression's MATMUL stage makes (StampedEquation.cpp): choose, then materialize the cached recipe.
CublasKernel chooseKernel(const Case& c, const Layout& l, int gpu, bool print_contest) {
    CublasMatrixMultiply& mm = CublasMatrixMultiply::instance();
    const CublasMatrixMultiply::MatmulDataTypes types(c.dtype, c.dtype, c.dtype, c.dtype);
    if (c.batch > 1) {
        mm.chooseOptimalStridedBatchedGemmKernel(gpu,
                                                 l.rows_a,
                                                 l.cols_a,
                                                 l.rows_b,
                                                 l.cols_b,
                                                 l.ld_a,
                                                 l.ld_b,
                                                 l.ld_d,
                                                 l.ld_d,
                                                 c.transpose_a,
                                                 c.transpose_b,
                                                 false,
                                                 types,
                                                 l.batch,
                                                 print_contest);
    } else {
        mm.chooseOptimalMatrixMultiplyKernel(
            gpu, l.rows_a, l.cols_a, l.rows_b, l.cols_b, l.ld_a, l.ld_b, l.ld_d, c.transpose_a, c.transpose_b, types, print_contest);
    }
    return mm.materializeSelectedGemmKernel(gpu,
                                            l.rows_a,
                                            l.cols_a,
                                            l.rows_b,
                                            l.cols_b,
                                            l.ld_a,
                                            l.ld_b,
                                            l.ld_d,
                                            l.ld_d,
                                            c.transpose_a,
                                            c.transpose_b,
                                            false,
                                            types,
                                            true,
                                            l.batch);
}

struct Operands {
    std::vector<Tensor> a, b, d;
};

Operands makeOperands(const Case& c, const Layout& l, size_t instances, Stream& stream) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    Operands o;
    for (size_t i = 0; i < instances; ++i) {
        o.a.emplace_back(gpu, TensorDescriptor(c.dtype, {l.elements_a}));
        o.b.emplace_back(gpu, TensorDescriptor(c.dtype, {l.elements_b}));
        o.d.emplace_back(gpu, TensorDescriptor(c.dtype, {l.elements_d}));
        o.a.back().fillRandom(-1.0, 1.0, stream);
        o.b.back().fillRandom(-1.0, 1.0, stream);
        o.d.back().fillRandom(-1.0, 1.0, stream);
    }
    stream.synchronize();
    return o;
}

// Median per-run time in microseconds over 9 passes, rotating through the given operand instances.
double medianMicroseconds(CublasKernel& kernel, Operands& o, std::optional<Tensor>& workspace, Stream& stream) {
    const float one = 1.0f;
    const float zero = 0.0f;
    size_t instance = 0;
    auto run = [&]() {
        const size_t i = instance++ % o.a.size();
        if (kernel.runWithoutChecks(o.a[i], o.b[i], o.d[i], o.d[i], workspace, &one, &zero, stream) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cuBLASLt kernel failed in thor_gemm_selection_benchmark.");
        }
    };
    for (int i = 0; i < 20; ++i) run();
    Event start = stream.putEvent(true);
    for (int i = 0; i < 20; ++i) run();
    Event stop = stream.putEvent(true, true);
    const double estimate_us = 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / 20.0;
    const int iterations = std::max(20, static_cast<int>(2000.0 / std::max(estimate_us, 0.1)));
    std::vector<double> per_run;
    for (int pass = 0; pass < 9; ++pass) {
        Event pass_start = stream.putEvent(true);
        for (int i = 0; i < iterations; ++i) run();
        Event pass_stop = stream.putEvent(true, true);
        per_run.push_back(1000.0 * pass_stop.synchronizeAndReportElapsedTimeInMilliseconds(pass_start) / iterations);
    }
    std::sort(per_run.begin(), per_run.end());
    return per_run[per_run.size() / 2];
}

struct Choice {
    std::string kernel;
    int count = 0;
    std::vector<double> contest_us, cold_us, warm_us;
};

// The kernel's configuration: toString's text up to its measured time, which differs from one selection to the next.
std::string kernelName(std::string text) {
    const size_t measured = text.find(" kernelTime:");
    if (measured != std::string::npos) text.erase(measured);
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    return text;
}

double mean(const std::vector<double>& v) {
    double sum = 0.0;
    for (double x : v) sum += x;
    return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
}

}  // namespace

int main(int argc, char** argv) {
    int repeats = 8;
    std::string only_case;
    bool print_contest = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--repeats=", 0) == 0) {
            repeats = std::max(1, std::stoi(arg.substr(10)));
        } else if (arg.rfind("--case=", 0) == 0) {
            only_case = arg.substr(7);
        } else if (arg == "--print-contest") {
            print_contest = true;
        } else {
            std::fprintf(stderr, "usage: %s [--repeats=N] [--case=NAME] [--print-contest]\n", argv[0]);
            return 2;
        }
    }

    const int gpu = 0;
    Stream stream(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);

    // The small-profile dense shapes that moved between thor_einsum_benchmark runs, their other orders and dtypes,
    // and one large shape for contrast.
    const std::vector<Case> cases = {
        {"gemm_nn_512", DataType::BF16, 512, 512, 512, false, false, 1},
        {"gemm_tn_512", DataType::BF16, 512, 512, 512, true, false, 1},
        {"gemm_nt_512", DataType::BF16, 512, 512, 512, false, true, 1},
        {"gemm_nn_512", DataType::FP16, 512, 512, 512, false, false, 1},
        {"gemm_tn_512", DataType::FP16, 512, 512, 512, true, false, 1},
        {"gemm_nn_512", DataType::FP32, 512, 512, 512, false, false, 1},
        {"gemm_nt_512", DataType::FP32, 512, 512, 512, false, true, 1},
        {"bmm_16x128", DataType::BF16, 128, 128, 128, false, false, 16},
        {"bmm_16x128", DataType::FP16, 128, 128, 128, false, false, 16},
        {"small_k4", DataType::BF16, 128, 128, 4, false, true, 32},
        {"small_k4", DataType::FP16, 128, 128, 4, false, true, 32},
        {"gemm_nn_4096", DataType::BF16, 4096, 4096, 4096, false, false, 1},
        {"gemm_nn_4096", DataType::FP32, 4096, 4096, 4096, false, false, 1},
        // thor_einsum_benchmark's large projections (heads_in_dhk, heads_out_hkd, bilinear's GEMM): 16384 x 1024 x 1024.
        // BF16 has run 7-15% over FP16 and over the canonical GEMM of the same shape in most runs.
        {"proj_16k", DataType::BF16, 16384, 1024, 1024, false, false, 1},
        {"proj_16k", DataType::FP16, 16384, 1024, 1024, false, false, 1},
    };

    std::printf("# thor_gemm_selection_benchmark: %d selections a case, L2 %.0f MiB\n", repeats, l2_bytes / 1048576.0);
    std::printf("case,dtype,repeat,kernel,contest_us,cold_us,warm_us,select_ms\n");
    std::vector<std::string> summary;
    for (const Case& c : cases) {
        if (!only_case.empty() && c.name != only_case) continue;
        const Layout l = layoutOf(c);
        const uint64_t element_bytes = c.dtype == DataType::FP32 ? 4 : 2;
        const uint64_t bytes = (l.elements_a + l.elements_b + l.elements_d) * element_bytes;
        const size_t cold_instances =
            static_cast<size_t>(std::clamp<uint64_t>((3 * l2_bytes + bytes - 1) / bytes, 2, 512));
        Operands warm = makeOperands(c, l, 1, stream);
        Operands cold = makeOperands(c, l, cold_instances, stream);

        std::map<std::string, Choice> choices;
        for (int r = 0; r < repeats; ++r) {
            CublasMatrixMultiply::instance().clearOptimalKernelSelectionCacheForTests();
            const auto select_start = std::chrono::steady_clock::now();
            CublasKernel kernel = chooseKernel(c, l, gpu, print_contest);
            const double select_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - select_start).count();
            const std::string name = kernelName(kernel.toString(gpu));
            const double contest_us = 1000.0 * kernel.getSelectionRecipe().getAverageRunTimeMilliseconds();
            std::optional<Tensor> workspace;
            const uint64_t workspace_bytes = kernel.getWorkspaceSizeInBytes(gpu);
            if (workspace_bytes > 0) {
                workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu),
                                   TensorDescriptor(DataType::UINT8, {workspace_bytes}));
            }
            const double cold_us = medianMicroseconds(kernel, cold, workspace, stream);
            const double warm_us = medianMicroseconds(kernel, warm, workspace, stream);
            std::printf("%s,%s,%d,\"%s\",%.2f,%.2f,%.2f,%.1f\n",
                        c.name.c_str(),
                        dtypeName(c.dtype),
                        r,
                        name.c_str(),
                        contest_us,
                        cold_us,
                        warm_us,
                        select_ms);
            std::fflush(stdout);
            Choice& choice = choices[name];
            choice.kernel = name;
            choice.count += 1;
            choice.contest_us.push_back(contest_us);
            choice.cold_us.push_back(cold_us);
            choice.warm_us.push_back(warm_us);
        }

        char line[512];
        std::snprintf(line, sizeof(line), "%s %s: %zu distinct kernels in %d selections", c.name.c_str(), dtypeName(c.dtype),
                      choices.size(), repeats);
        summary.emplace_back(line);
        for (const auto& [name, choice] : choices) {
            std::snprintf(line,
                          sizeof(line),
                          "  %dx contest %.2f cold %.2f warm %.2f  %s",
                          choice.count,
                          mean(choice.contest_us),
                          mean(choice.cold_us),
                          mean(choice.warm_us),
                          name.c_str());
            summary.emplace_back(line);
        }
    }

    std::printf("\n# summary (means over the selections of each kernel; us)\n");
    for (const std::string& line : summary) std::printf("%s\n", line.c_str());
    return 0;
}

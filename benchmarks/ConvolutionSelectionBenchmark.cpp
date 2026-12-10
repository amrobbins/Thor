// thor_convolution_selection_benchmark: how repeatable Thor's measured cuDNN convolution plan choice is, and how fast the
// chosen plan runs.
//
// Thor picks a cuDNN Frontend execution plan for each convolution by a timed contest at stamp time
// (StampedEquation.cpp, autotuneFrontendConvolutionSelection): up to 16 heuristic-ranked candidates, 10 rounds in
// rotated order, each sample on operands rotated through up to 12 slots, ranked by a trimmed mean. The choice is
// cached per process. This benchmark repeats the stamp for a set of 2D convolutions (clearing the selection cache
// between repeats) and, for every repeat, reports:
//   cold_us     the stamped plan's median time, back to back, rotating through stamps on about 3x L2 of operands
//   warm_us     its median time on one set of operands, back to back
//   select_ms   the wall time of the stamp that ran the contest
//   tflops      2 x N P Q K C R S / cold_us (the useful multiply-adds, per pass)
//   gemm_us     an FP32 / BF16 / FP16 GEMM of the pass's implicit-GEMM dimensions on dense operands (Thor's einsum,
//               rotating instances like cold_us): what the pass would cost as one dense GEMM, without the im2col
//               gather. fwd: M = N P Q, N = K, K = C R S; dgrad: M = N H W, N = C, K = K R S; wgrad: M = K,
//               N = C R S, K = N P Q. bwd is dgrad + wgrad.
//   workspace_mib the chosen plan's workspace (the larger of the two for bwd)
//   scratch_mib the stream's scratch buffer with every instance stamped: the instances share it, so this is the
//               largest chosen plan's workspace, rounded up to 1 MiB.
// Modes: fwd; bwd (the data and the filter gradient: two convolutions and two contests); dgrad and wgrad (one each).
//
// THOR_CONVOLUTION_DIAGNOSTICS=verbose also prints every timed candidate's score; with
// THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES=N the contest times up to N eligible plans instead of 16; with
// THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB=N it times only plans whose workspace is at most N MiB.
//
// Run with THOR_CONVOLUTION_DIAGNOSTICS=1 to see each contest's chosen plan and score on stderr
// ("[thor convolution] ... selected <plan> score_ms=...") before the repeat's row.
//
// 1773 times the contest's samples like the cuBLASLt contest's (batches of back-to-back executions behind a hold
// kernel); before, each sample was one execution between its own new events and a synchronize, and measured the host
// for small convolutions.
//
// Usage: thor_convolution_selection_benchmark [--repeats=N] [--case=NAME] [--dtypes=bf16,fp16,fp32]
//            [--modes=fwd,bwd,dgrad,wgrad] [--no-gemm]

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

struct Case {
    std::string name;
    uint64_t n, c, h, w, k, r, s;
    int32_t stride;
    int32_t pad;
};

uint64_t outputExtent(uint64_t input, uint64_t filter, int32_t stride, int32_t pad) {
    return (input + 2 * static_cast<uint64_t>(pad) - filter) / static_cast<uint64_t>(stride) + 1;
}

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

std::optional<DataType> dtypeOf(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    return std::nullopt;
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> items;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) items.push_back(item);
    }
    return items;
}

FusedEquation compileForward(const Case& c, DataType dtype, int gpu) {
    ConvolutionSpatial2d spatial;
    spatial.stride_h = c.stride;
    spatial.stride_w = c.stride;
    spatial.pre_padding_h = c.pad;
    spatial.post_padding_h = c.pad;
    spatial.pre_padding_w = c.pad;
    spatial.post_padding_w = c.pad;
    const Expression input = Expression::input("input", dtype, dtype);
    const Expression filter = Expression::input("filter", dtype, dtype);
    const Expression output = Expression::conv2d(input, filter, spatial, DataType::FP32, dtype);
    return FusedEquation::compile(Expression::outputs({{"output", output}}).physicalOutputs(), gpu);
}

Tensor randomTensor(DataType dtype, const std::vector<uint64_t>& dims, Stream& stream) {
    Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(dtype, dims));
    tensor.fillRandom(-1.0, 1.0, stream);
    return tensor;
}

// Median per-run time in microseconds over 9 passes of about 2 ms; run() launches the next instance.
double medianMicroseconds(const std::function<void()>& run, Stream& stream) {
    for (int i = 0; i < 10; ++i) run();
    Event start = stream.putEvent(true);
    for (int i = 0; i < 10; ++i) run();
    Event stop = stream.putEvent(true, true);
    const double estimate_us = 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / 10.0;
    const int iterations = std::max(10, static_cast<int>(2000.0 / std::max(estimate_us, 0.1)));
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

double medianMicroseconds(std::vector<StampedExecutionPlan>& plans, Stream& stream) {
    size_t next = 0;
    return medianMicroseconds([&]() { plans[next++ % plans.size()].runOn(stream); }, stream);
}

// One dense GEMM, m x n x k, "mk,kn->mn", rotating through instances covering about 3x L2.
double gemmMicroseconds(uint64_t m, uint64_t n, uint64_t k, DataType dtype, uint64_t l2_bytes, Stream& stream) {
    const uint64_t element_bytes = dtype == DataType::FP32 ? 4 : 2;
    const uint64_t bytes = (m * k + k * n + m * n) * element_bytes;
    const size_t instances = static_cast<size_t>(std::clamp<uint64_t>((3 * l2_bytes + bytes - 1) / bytes, 1, 16));
    const Einsum einsum("mk,kn->mn");
    std::vector<std::shared_ptr<StampedEinsum>> stamps;
    for (size_t i = 0; i < instances; ++i) {
        stamps.push_back(einsum.stamp({randomTensor(dtype, {m, k}, stream), randomTensor(dtype, {k, n}, stream)}, stream));
    }
    stream.synchronize();
    size_t next = 0;
    return medianMicroseconds([&]() { stamps[next++ % stamps.size()]->runOn(stream); }, stream);
}

struct Row {
    std::vector<double> cold_us, warm_us, select_ms;
};

}  // namespace

int main(int argc, char** argv) {
    int repeats = 4;
    std::string only_case;
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::vector<std::string> modes = {"fwd", "bwd"};
    bool gemm_floor = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--repeats=", 0) == 0) {
            repeats = std::max(1, std::stoi(arg.substr(10)));
        } else if (arg.rfind("--case=", 0) == 0) {
            only_case = arg.substr(7);
        } else if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(arg.substr(9));
        } else if (arg.rfind("--modes=", 0) == 0) {
            modes = splitList(arg.substr(8));
        } else if (arg == "--no-gemm") {
            gemm_floor = false;
        } else {
            std::fprintf(stderr,
                         "usage: %s [--repeats=N] [--case=NAME] [--dtypes=bf16,fp16,fp32] [--modes=fwd,bwd,dgrad,wgrad] [--no-gemm]\n",
                         argv[0]);
            return 2;
        }
    }
    std::vector<DataType> dtypes;
    for (const std::string& name : dtype_names) {
        const std::optional<DataType> dtype = dtypeOf(name);
        if (!dtype.has_value()) {
            std::fprintf(stderr, "unknown dtype %s\n", name.c_str());
            return 2;
        }
        dtypes.push_back(*dtype);
    }

    const int gpu = 0;
    Stream stream(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);

    // Small (L2-resident), ResNet-like 3x3 and 1x1 layers, a strided stem-like layer, and a large layer.
    const std::vector<Case> cases = {
        {"c64_32x32_3x3", 8, 64, 32, 32, 64, 3, 3, 1, 1},
        {"c256_14x14_1x1", 32, 256, 14, 14, 256, 1, 1, 1, 0},
        {"c512_7x7_3x3", 32, 512, 7, 7, 512, 3, 3, 1, 1},
        {"c128_56x56_3x3", 32, 128, 56, 56, 128, 3, 3, 1, 1},
        {"c64_112x112_3x3_s2", 16, 64, 112, 112, 128, 3, 3, 2, 1},
        {"c256_56x56_3x3", 64, 256, 56, 56, 256, 3, 3, 1, 1},
    };

    std::printf("# thor_convolution_selection_benchmark: %d selections a case, L2 %.0f MiB\n", repeats, l2_bytes / 1048576.0);
    std::printf("case,dtype,mode,repeat,cold_us,warm_us,tflops,gemm_us,select_ms,instances,workspace_mib,scratch_mib\n");
    std::fflush(stdout);
    std::vector<std::string> summary;
    for (const Case& c : cases) {
        if (!only_case.empty() && c.name != only_case) continue;
        const uint64_t p = outputExtent(c.h, c.r, c.stride, c.pad);
        const uint64_t q = outputExtent(c.w, c.s, c.stride, c.pad);
        // Conv2d is channels-last.
        const std::vector<uint64_t> input_dims = {c.n, c.h, c.w, c.c};
        const std::vector<uint64_t> filter_dims = {c.k, c.r, c.s, c.c};
        const std::vector<uint64_t> output_dims = {c.n, p, q, c.k};
        for (DataType dtype : dtypes) {
            const uint64_t element_bytes = dtype == DataType::FP32 ? 4 : 2;
            const FusedEquation forward = compileForward(c, dtype, gpu);
            for (const std::string& mode : modes) {
                if (mode != "fwd" && mode != "bwd" && mode != "dgrad" && mode != "wgrad") {
                    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
                    return 2;
                }
                const bool backward = mode != "fwd";
                std::vector<std::string> wrt;
                if (mode == "bwd" || mode == "dgrad") wrt.push_back("input");
                if (mode == "bwd" || mode == "wgrad") wrt.push_back("filter");
                const std::optional<FusedEquation> backward_equation =
                    backward ? std::optional<FusedEquation>(forward.compileBackward(wrt, std::string("doutput"))) : std::nullopt;

                // Useful multiply-adds of one pass, and the passes' implicit-GEMM floors.
                const uint64_t fmas = c.n * p * q * c.k * c.c * c.r * c.s;
                const uint64_t passes = mode == "bwd" ? 2 : 1;
                double gemm_us = 0.0;
                if (gemm_floor) {
                    if (mode == "fwd") gemm_us = gemmMicroseconds(c.n * p * q, c.k, c.c * c.r * c.s, dtype, l2_bytes, stream);
                    if (mode == "bwd" || mode == "dgrad")
                        gemm_us += gemmMicroseconds(c.n * c.h * c.w, c.c, c.k * c.r * c.s, dtype, l2_bytes, stream);
                    if (mode == "bwd" || mode == "wgrad")
                        gemm_us += gemmMicroseconds(c.k, c.c * c.r * c.s, c.n * p * q, dtype, l2_bytes, stream);
                }
                const FusedEquation& equation = backward ? *backward_equation : forward;

                // Bytes a run touches: input, filter and output (forward), or those plus both gradients (backward).
                const uint64_t elements = input_dims[0] * input_dims[1] * input_dims[2] * input_dims[3] +
                                          filter_dims[0] * filter_dims[1] * filter_dims[2] * filter_dims[3] +
                                          output_dims[0] * output_dims[1] * output_dims[2] * output_dims[3];
                const uint64_t bytes = passes * elements * element_bytes;
                const size_t instances = static_cast<size_t>(std::clamp<uint64_t>((3 * l2_bytes + bytes - 1) / bytes, 1, 16));

                std::vector<std::unordered_map<std::string, Tensor>> inputs;
                for (size_t i = 0; i < instances; ++i) {
                    std::unordered_map<std::string, Tensor> set = {{"input", randomTensor(dtype, input_dims, stream)},
                                                                   {"filter", randomTensor(dtype, filter_dims, stream)}};
                    if (backward) set.emplace("doutput", randomTensor(dtype, output_dims, stream));
                    inputs.push_back(std::move(set));
                }
                stream.synchronize();

                Row row;
                for (int r = 0; r < repeats; ++r) {
                    clearCudnnFrontendConvolutionSelectionCacheForTests();
                    std::fflush(stderr);
                    const auto select_start = std::chrono::steady_clock::now();
                    std::vector<StampedExecutionPlan> plans;
                    plans.push_back(equation.stamp(inputs[0], stream));
                    stream.synchronize();
                    const double select_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - select_start).count();
                    std::fflush(stderr);
                    for (size_t i = 1; i < instances; ++i) plans.push_back(equation.stamp(inputs[i], stream));
                    stream.synchronize();

                    const double cold_us = medianMicroseconds(plans, stream);
                    std::vector<StampedExecutionPlan> warm_plans;
                    warm_plans.push_back(equation.stamp(inputs[0], stream));
                    const double warm_us = medianMicroseconds(warm_plans, stream);
                    // Every stamped instance leases the one stream scratch buffer.
                    const double scratch_mib = static_cast<double>(stream.scratchCapacityBytes()) / 1048576.0;
                    uint64_t workspace_bytes = 0;
                    for (const auto& diagnostic : plans.front().convolutionOwnershipDiagnostics()) {
                        workspace_bytes = std::max<uint64_t>(workspace_bytes, diagnostic.workspace_bytes);
                    }
                    const double workspace_mib = static_cast<double>(workspace_bytes) / 1048576.0;

                    row.cold_us.push_back(cold_us);
                    row.warm_us.push_back(warm_us);
                    row.select_ms.push_back(select_ms);
                    const double tflops = 2.0 * static_cast<double>(fmas * passes) / (cold_us * 1e6);
                    std::printf("%s,%s,%s,%d,%.2f,%.2f,%.2f,%.2f,%.1f,%zu,%.1f,%.0f\n",
                                c.name.c_str(),
                                dtypeName(dtype),
                                mode.c_str(),
                                r,
                                cold_us,
                                warm_us,
                                tflops,
                                gemm_us,
                                select_ms,
                                instances,
                                workspace_mib,
                                scratch_mib);
                    std::fflush(stdout);
                }

                const auto [cold_min, cold_max] = std::minmax_element(row.cold_us.begin(), row.cold_us.end());
                const auto [warm_min, warm_max] = std::minmax_element(row.warm_us.begin(), row.warm_us.end());
                const auto [select_min, select_max] = std::minmax_element(row.select_ms.begin(), row.select_ms.end());
                char line[640];
                std::snprintf(line,
                              sizeof(line),
                              "%s %s %s: cold %.2f-%.2f us (max/min %.3f), warm %.2f-%.2f us, %.1f TFLOP/s, GEMM floor %.2f us, "
                              "select %.0f-%.0f ms",
                              c.name.c_str(),
                              dtypeName(dtype),
                              mode.c_str(),
                              *cold_min,
                              *cold_max,
                              *cold_max / *cold_min,
                              *warm_min,
                              *warm_max,
                              2.0 * static_cast<double>(fmas * passes) / (*cold_min * 1e6),
                              gemm_us,
                              *select_min,
                              *select_max);
                summary.push_back(line);
            }
        }
    }

    std::printf("\n# summary (over the selections of each case)\n");
    for (const std::string& line : summary) std::printf("%s\n", line.c_str());
    return 0;
}

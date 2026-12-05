// thor_attention_selection_benchmark: how good Thor's cuDNN attention plan choice is, against every candidate.
//
// Thor picks a cuDNN Frontend SDPA plan by its own contest (CudnnFrontendPlanContest.h, shared with the convolutions):
// the first 16 buildable, distinct candidates of heuristic modes A and B (1857; Mode B alone before), 10 rounds in
// rotated order, batches of back-to-back executions behind a hold kernel, operands rotated through up to 12 slots,
// ranked by a trimmed mean; a lone candidate is only checked to run (1857). 1856 compared it with cuDNN Frontend's own
// Graph::autotune (plans/Thor_Attention_Contest_Log_2026-12-04.md); that comparison is gone.
//
// For each case and pass (fwd: training forward with stats; bwd: backward), BF16, BSHD:
//   thor       --repeats times: clear the selection cache, prepare (select_ms: the wall time, the contest included),
//              then time the chosen plan.
//   candidate  every contest candidate, timed (the reference: best_cold_us is the fastest of them).
// Timing: batches of back-to-back executions behind a hold kernel (so the GPU never waits on the host), about 2 ms of
// GPU time a sample, median of 7 samples.
//   cold_us    rotating through instances of the operands spanning about 3x a 96 MiB L2 (at most 16 instances)
//   warm_us    one instance
//   over_best  cold_us / best_cold_us
//
// THOR_ATTENTION_DIAGNOSTICS=1 prints each contest's choice and score; =verbose every candidate's score.
//
// Usage: thor_attention_selection_benchmark [--repeats=N] [--case=NAME[,NAME]] [--passes=fwd,bwd] [--no-candidates]

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Common/TimingContestHold.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t MiB = 1ULL << 20;
constexpr uint64_t kColdSpanBytes = 288 * MiB;
constexpr size_t kMaxInstances = 16;
constexpr int kSamples = 7;
constexpr double kSampleTargetMicroseconds = 2000.0;
constexpr uint32_t kMaxLaunchesPerSample = 256;

struct Case {
    std::string name;
    int64_t batch, query_heads, kv_heads, sequence, head_dim;
    bool causal;
};

const std::vector<Case>& allCases() {
    static const std::vector<Case> cases = {
        {"b8_h8_s128_d64", 8, 8, 8, 128, 64, false},
        {"b32_h12_s256_d64", 32, 12, 12, 256, 64, false},
        {"b16_h16_s512_d64", 16, 16, 16, 512, 64, false},
        {"b8_h16_s1024_d128_causal", 8, 16, 16, 1024, 128, true},
        {"b4_h32kv8_s2048_d128_causal", 4, 32, 8, 2048, 128, true},
        {"b2_h32_s4096_d128_causal", 2, 32, 32, 4096, 128, true},
    };
    return cases;
}

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

CudnnAttentionDescriptor makeDescriptor(const Case& c) {
    CudnnAttentionDescriptor descriptor;
    descriptor.q = AttentionTensorSpec::bshd(c.batch, c.query_heads, c.sequence, c.head_dim, DataType::BF16);
    descriptor.k = AttentionTensorSpec::bshd(c.batch, c.kv_heads, c.sequence, c.head_dim, DataType::BF16);
    descriptor.v = AttentionTensorSpec::bshd(c.batch, c.kv_heads, c.sequence, c.head_dim, DataType::BF16);
    descriptor.o = AttentionTensorSpec::bshd(c.batch, c.query_heads, c.sequence, c.head_dim, DataType::BF16);
    descriptor.computeDataType = DataType::FP32;
    descriptor.intermediateDataType = DataType::FP32;
    descriptor.generateStats = true;
    descriptor.maskKind = c.causal ? AttentionMaskKind::CausalTopLeft : AttentionMaskKind::None;
    descriptor.debugName = c.name;
    return descriptor;
}

std::vector<uint64_t> dimsFor(const AttentionTensorSpec& spec) {
    std::vector<uint64_t> dims;
    for (const int64_t dim : spec.dimensions) {
        dims.push_back(static_cast<uint64_t>(dim));
    }
    return dims;
}

struct Instance {
    CudnnAttentionForwardArgs forward;
    std::optional<CudnnAttentionBackwardArgs> backward;
};

uint64_t instanceBytes(const CudnnAttentionDescriptor& d, bool backward) {
    auto bytes = [](const AttentionTensorSpec& s) {
        uint64_t n = 2;
        for (const int64_t dim : s.dimensions) {
            n *= static_cast<uint64_t>(dim);
        }
        return n;
    };
    const uint64_t stats = static_cast<uint64_t>(d.batchSize() * d.queryHeads() * d.queryLength()) * 4;
    uint64_t total = bytes(d.q) + bytes(d.k) + bytes(d.v) + bytes(d.o) + stats;
    if (backward) {
        total += bytes(d.o) + bytes(d.q) + bytes(d.k) + bytes(d.v);
    }
    return total;
}

std::vector<Instance> makeInstances(const CudnnAttentionDescriptor& d, bool backward, size_t count, Stream& stream) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    const std::vector<uint64_t> statsDims{static_cast<uint64_t>(d.batchSize()), static_cast<uint64_t>(d.queryHeads()),
                                          static_cast<uint64_t>(d.queryLength()), 1};
    std::vector<Instance> instances;
    for (size_t i = 0; i < count; ++i) {
        Tensor q(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.q)));
        Tensor k(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.k)));
        Tensor v(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.v)));
        Tensor o(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.o)));
        Tensor stats(gpu, TensorDescriptor(DataType::FP32, statsDims));
        q.fillRandom(-1.0, 1.0, stream);
        k.fillRandom(-1.0, 1.0, stream);
        v.fillRandom(-1.0, 1.0, stream);
        Instance instance{.forward = CudnnAttentionForwardArgs{.q = q, .k = k, .v = v, .o = o}};
        instance.forward.stats = stats;
        if (backward) {
            Tensor dO(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.o)));
            dO.fillRandom(-1.0, 1.0, stream);
            instance.backward = CudnnAttentionBackwardArgs{.q = q,
                                                           .k = k,
                                                           .v = v,
                                                           .o = o,
                                                           .dO = dO,
                                                           .stats = stats,
                                                           .dQ = Tensor(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.q))),
                                                           .dK = Tensor(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.k))),
                                                           .dV = Tensor(gpu, TensorDescriptor(DataType::BF16, dimsFor(d.v)))};
        }
        instances.push_back(std::move(instance));
    }
    stream.synchronize();
    return instances;
}

std::optional<Tensor> allocateWorkspace(uint64_t bytes, int gpu) {
    if (bytes == 0) {
        return std::nullopt;
    }
    return Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::UINT8, {bytes}), 256);
}

struct Timing {
    double cold_us = 0.0;
    double warm_us = 0.0;
};

// Median microseconds per execution: batches of `launches` back-to-back executions behind a hold kernel.
double timeExecutions(const std::function<void(size_t)>& run, size_t instances, Stream& stream) {
    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event");
    checkCuda(cudaEventCreate(&stop), "event");
    double queue_us_per_launch = 50.0;
    size_t cursor = 0;
    auto sample = [&](uint32_t launches) {
        for (int attempt = 0; attempt < 3; ++attempt) {
            const double hold_us = std::clamp(1.5 * queue_us_per_launch * launches + 50.0, 50.0, 100000.0);
            holdStreamForTimingContest(stream, static_cast<uint32_t>(hold_us));
            const auto queue_start = std::chrono::steady_clock::now();
            checkCuda(cudaEventRecord(start, stream.getStream()), "record");
            for (uint32_t i = 0; i < launches; ++i) {
                run(cursor++ % instances);
            }
            checkCuda(cudaEventRecord(stop, stream.getStream()), "record");
            const double queue_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
            queue_us_per_launch = queue_us / launches;
            checkCuda(cudaEventSynchronize(stop), "sync");
            float ms = 0.0f;
            checkCuda(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            if (queue_us <= hold_us || attempt == 2) {
                return 1000.0 * static_cast<double>(ms) / launches;
            }
        }
        return 0.0;
    };
    for (size_t i = 0; i < instances; ++i) {
        run(i);
    }
    stream.synchronize();
    const double probe_us = sample(2);
    const uint32_t launches = static_cast<uint32_t>(
        std::clamp(std::ceil(kSampleTargetMicroseconds / std::max(probe_us, 1.0)), 2.0, static_cast<double>(kMaxLaunchesPerSample)));
    std::vector<double> samples;
    for (int s = 0; s < kSamples; ++s) {
        samples.push_back(sample(launches));
    }
    checkCuda(cudaEventDestroy(start), "event");
    checkCuda(cudaEventDestroy(stop), "event");
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Timing timePlan(const CudnnAttentionExecutablePlan& plan, std::vector<Instance>& instances, Stream& stream) {
    CudnnScaledDotProductAttention& attention = CudnnScaledDotProductAttention::instance();
    std::optional<Tensor> workspace = allocateWorkspace(plan.workspaceBytes(), stream.getGpuNum());
    auto run = [&](size_t i) {
        if (plan.isBackward()) {
            attention.backward(plan, instances[i].backward.value(), workspace, stream);
        } else {
            attention.forward(plan, instances[i].forward, workspace, stream);
        }
    };
    Timing timing;
    timing.cold_us = timeExecutions(run, instances.size(), stream);
    timing.warm_us = timeExecutions(run, 1, stream);
    return timing;
}

std::string identity(const CudnnFrontendPlanSelection& selection) {
    std::ostringstream out;
    if (selection.engine_id < 0) {
        out << "serialized";
    } else {
        out << "e" << selection.engine_id;
    }
    if (!selection.knobs.empty()) {
        out << " {";
        for (size_t i = 0; i < selection.knobs.size(); ++i) {
            out << (i == 0 ? "" : " ") << selection.knobs[i].first << ':' << selection.knobs[i].second;
        }
        out << "}";
    }
    out << " ws=" << selection.expected_workspace_bytes;
    return out.str();
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::vector<std::string> splitList(const std::string& value) {
    std::vector<std::string> items;
    std::stringstream in(value);
    std::string item;
    while (std::getline(in, item, ',')) {
        if (!item.empty()) {
            items.push_back(item);
        }
    }
    return items;
}

}  // namespace

int main(int argc, char** argv) {
    int repeats = 3;
    std::vector<std::string> case_filter;
    std::vector<std::string> passes = {"fwd", "bwd"};
    bool candidates = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--repeats=", 0) == 0) {
            repeats = std::stoi(arg.substr(10));
        } else if (arg.rfind("--case=", 0) == 0) {
            case_filter = splitList(arg.substr(7));
        } else if (arg.rfind("--passes=", 0) == 0) {
            passes = splitList(arg.substr(9));
        } else if (arg == "--no-candidates") {
            candidates = false;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
            return 2;
        }
    }

    constexpr int gpu = 0;
    Stream stream(gpu);
    CudnnScaledDotProductAttention& attention = CudnnScaledDotProductAttention::instance();
    std::printf("case,pass,selector,repeat,plan,cold_us,warm_us,select_ms,over_best\n");
    std::fflush(stdout);

    for (const Case& c : allCases()) {
        if (!case_filter.empty() && std::find(case_filter.begin(), case_filter.end(), c.name) == case_filter.end()) {
            continue;
        }
        for (const std::string& pass : passes) {
            const bool backward = pass == "bwd";
            if (!backward && pass != "fwd") {
                throw std::runtime_error("--passes takes fwd and bwd");
            }
            try {
                const CudnnAttentionDescriptor descriptor = makeDescriptor(c);
                const size_t count = std::clamp<size_t>(
                    (kColdSpanBytes + instanceBytes(descriptor, backward) - 1) / instanceBytes(descriptor, backward), 1, kMaxInstances);
                std::vector<Instance> instances = makeInstances(descriptor, backward, count, stream);
                if (backward) {
                    // Backward reads the forward's output and statistics: produce them once per instance.
                    CudnnAttentionExecutablePlan forward_plan = attention.prepareForward(descriptor, instances[0].forward, stream);
                    std::optional<Tensor> workspace = allocateWorkspace(forward_plan.workspaceBytes(), gpu);
                    for (Instance& instance : instances) {
                        attention.forward(forward_plan, instance.forward, workspace, stream);
                    }
                    stream.synchronize();
                }

                struct Row {
                    std::string selector;
                    int repeat;
                    std::string plan;
                    Timing timing;
                    double select_ms;
                };
                std::vector<Row> rows;
                std::optional<CudnnAttentionExecutablePlan> reference;
                for (int r = 0; r < repeats; ++r) {
                    attention.clearSelectionCache();
                    const auto start = std::chrono::steady_clock::now();
                    CudnnAttentionExecutablePlan plan = backward
                                                            ? attention.prepareBackward(descriptor, instances[0].backward.value(), stream)
                                                            : attention.prepareForward(descriptor, instances[0].forward, stream);
                    const double select_ms = millisecondsSince(start);
                    rows.push_back({"thor", r, identity(plan.selection()), timePlan(plan, instances, stream), select_ms});
                    if (!reference.has_value()) {
                        reference.emplace(std::move(plan));
                    }
                }
                if (candidates) {
                    const std::vector<CudnnFrontendPlanSelection> selections = attention.contestCandidatesForBenchmark(*reference, stream);
                    for (size_t i = 0; i < selections.size(); ++i) {
                        try {
                            CudnnAttentionExecutablePlan plan = attention.replayForBenchmark(*reference, selections[i], stream);
                            rows.push_back({"candidate", static_cast<int>(i), identity(selections[i]), timePlan(plan, instances, stream), 0.0});
                        } catch (const std::exception& e) {
                            std::fprintf(stderr, "%s %s candidate %zu failed: %s\n", c.name.c_str(), pass.c_str(), i, e.what());
                        }
                    }
                }

                double best_cold = 0.0;
                for (const Row& row : rows) {
                    if (row.timing.cold_us > 0.0 && (best_cold == 0.0 || row.timing.cold_us < best_cold)) {
                        best_cold = row.timing.cold_us;
                    }
                }
                for (const Row& row : rows) {
                    std::printf("%s,%s,%s,%d,%s,%.2f,%.2f,%.1f,%.3f\n",
                                c.name.c_str(),
                                pass.c_str(),
                                row.selector.c_str(),
                                row.repeat,
                                row.plan.c_str(),
                                row.timing.cold_us,
                                row.timing.warm_us,
                                row.select_ms,
                                best_cold > 0.0 ? row.timing.cold_us / best_cold : 0.0);
                }
                std::fflush(stdout);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "%s %s failed: %s\n", c.name.c_str(), pass.c_str(), e.what());
            }
        }
    }
    return 0;
}

// thor_dropout_benchmark: Expression::dropout (ExprOp::DROPOUT, a JIT-emitted fused stage; every Thor dropout user's)
// against a same-traffic pointwise stage with no mask (x * 1.25), which is what dropout should cost if its Philox work
// stays hidden under the memory traffic. Also the fused dropout + residual add (FullyConnected's and Attention's output
// dropout) against x * 1.25 + r.
//
// History: with zip 1868 the op matched the precompiled DropOutKernel.cu it replaced (op / kernel time 0.99-1.03, FP32 /
// BF16 / FP16, 4M-64M elements, ~1.55 TB/s on an RTX 5090) and the mask cost nothing measurable against x * 1.25; that
// kernel was then deleted.
//
// Cold memory: each sample runs every candidate once per set, with enough sets that the inputs span at least 1 GiB
// (the RTX 5090's L2 is 96 MiB). Candidates alternate within a sample, so clock and thermal drift hit them alike.
// Reported: median time per launch and TB/s of logical traffic (read inputs + write output, active elements only).
// Before timing, the op's output is checked against the host mask (DropOutMask.h) bit for bit.
//
//   thor_dropout_benchmark [--dtypes fp32,bf16,fp16] [--elements 4194304,16777216,67108867] [--p 0.1] [--samples 21]

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DropOutMask.h"
#include "Utilities/Expression/DropOutPostOp.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct Options {
    std::vector<std::string> dtypes{"fp32", "bf16", "fp16"};
    std::vector<uint64_t> elements{4194304ULL, 16777216ULL, 67108867ULL};
    float p = 0.1f;
    int samples = 21;
};

template <typename T>
std::vector<T> parseList(const std::string& text, const std::function<T(const std::string&)>& parseOne) {
    std::vector<T> values;
    std::stringstream ss(text);
    for (std::string item; std::getline(ss, item, ',');) {
        if (!item.empty()) values.push_back(parseOne(item));
    }
    return values;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--dtypes") {
            o.dtypes = parseList<std::string>(next(), [](const std::string& s) { return s; });
        } else if (arg == "--elements") {
            o.elements = parseList<uint64_t>(next(), [](const std::string& s) { return std::stoull(s); });
        } else if (arg == "--p") {
            o.p = std::stof(next());
        } else if (arg == "--samples") {
            o.samples = std::stoi(next());
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
    if (o.p <= 0.0f || o.p >= 1.0f) throw std::invalid_argument("--p takes a value in (0, 1)");
    if (o.samples < 3) throw std::invalid_argument("--samples takes at least 3");
    return o;
}

DataType dtypeOf(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    throw std::invalid_argument("dtype must be fp32, bf16 or fp16: " + name);
}

// Multiples of 1/16 in [-8, 8): exact in every dtype here.
Tensor filledGpuTensor(DataType dtype, uint64_t n, uint32_t salt, Stream& stream) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    Tensor host(cpu, TensorDescriptor(dtype, {n}));
    uint32_t x = salt * 2654435761U + 12345U;
    for (uint64_t i = 0; i < n; ++i) {
        x = x * 1664525U + 1013904223U;
        const float v = static_cast<float>(static_cast<int32_t>((x >> 8) % 256U) - 128) / 16.0f;
        if (dtype == DataType::BF16) {
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(v);
        } else if (dtype == DataType::FP16) {
            host.getMemPtr<half>()[i] = __float2half_rn(v);
        } else {
            host.getMemPtr<float>()[i] = v;
        }
    }
    Tensor device(gpu, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

struct Candidate {
    std::string name;
    double bytesPerLaunch = 0.0;
    std::vector<std::function<void()>> launches;  // one per set
    std::vector<double> samplesUs;
};

void runCase(const Options& o, const std::string& dtypeName, uint64_t n, Stream& stream) {
    const DataType dtype = dtypeOf(dtypeName);
    const uint64_t elementBytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
    const uint64_t tensorBytes = n * elementBytes;
    const uint64_t sets = std::clamp<uint64_t>((1ULL << 30) / tensorBytes + 1, 2, 64);
    constexpr int64_t seed = 0x5EED'1234'ABCDLL;
    constexpr int64_t sequence = 7;

    DropOutRuntimeState state(seed, sequence, "thor_dropout_benchmark");
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    const std::unordered_map<std::string, TensorScalarBinding> scalars{{"seed", state.seedBinding(gpu)},
                                                                       {"sequence", state.sequenceBinding(gpu)}};
    state.uploadForForward(stream);  // the device scalars now hold (seed, sequence) for every run below

    const Expression x = Expression::input("x", dtype, dtype);
    const Expression r = Expression::input("r", dtype, dtype);
    const Expression s = Expression::tensorRuntimeScalar("seed", DataType::INT64, DataType::INT64);
    const Expression q = Expression::tensorRuntimeScalar("sequence", DataType::INT64, DataType::INT64);
    const Expression scale = Expression(1.25);
    auto compile = [&](const Expression& y) {
        return FusedEquation::compile(Expression::outputs({{"y", y.withOutputDType(dtype)}}).physicalOutputs(), 0);
    };
    FusedEquation dropoutEq = compile(x.dropout(s, q, o.p));
    FusedEquation scaleEq = compile(x * scale);
    FusedEquation dropoutResidualEq = compile(x.dropout(s, q, o.p) + r);
    FusedEquation scaleResidualEq = compile(x * scale + r);

    std::vector<Tensor> xs, rs, outs;
    std::vector<std::unique_ptr<StampedExecutionPlan>> plans;
    Candidate op{"op", 2.0 * tensorBytes};
    Candidate mul{"x*1.25", 2.0 * tensorBytes};
    Candidate opRes{"op+r", 3.0 * tensorBytes};
    Candidate mulRes{"x*1.25+r", 3.0 * tensorBytes};
    for (uint64_t set = 0; set < sets; ++set) {
        xs.push_back(filledGpuTensor(dtype, n, static_cast<uint32_t>(2 * set + 1), stream));
        rs.push_back(filledGpuTensor(dtype, n, static_cast<uint32_t>(2 * set + 2), stream));
        outs.emplace_back(gpu, TensorDescriptor(dtype, {n}));
        const Tensor xi = xs.back();
        const Tensor ri = rs.back();
        Tensor oi = outs.back();
        // An equation takes only the tensor runtime scalars it reads: the seed and sequence go to the dropout ones.
        auto stampPlan = [&](FusedEquation& eq, bool residual, bool dropout) {
            std::unordered_map<std::string, Tensor> inputs{{"x", xi}};
            if (residual) inputs.emplace("r", ri);
            const std::unordered_map<std::string, TensorScalarBinding> none;
            plans.push_back(
                std::make_unique<StampedExecutionPlan>(eq.stamp(inputs, stream, dropout ? scalars : none, {{"y", oi}})));
            StampedExecutionPlan* plan = plans.back().get();
            return [plan]() { plan->run(); };
        };
        op.launches.push_back(stampPlan(dropoutEq, false, true));
        mul.launches.push_back(stampPlan(scaleEq, false, false));
        opRes.launches.push_back(stampPlan(dropoutResidualEq, true, true));
        mulRes.launches.push_back(stampPlan(scaleResidualEq, true, false));
    }
    stream.synchronize();

    // The op against the host mask, bit for bit, on set 0 (the inputs are exact; one FP32 multiply, then the store's
    // rounding to nearest).
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    check(cudaMemsetAsync(outs[0].getMemPtr(), 0xFF, tensorBytes, stream.getStream()), "poison output");
    op.launches[0]();
    Tensor opOut = outs[0].clone(cpu);
    opOut.copyFromAsync(outs[0], stream);
    Tensor xHost = xs[0].clone(cpu);
    xHost.copyFromAsync(xs[0], stream);
    stream.synchronize();
    uint64_t mismatches = 0;
    const float keptScale = dropOutKeptScale(o.p);
    for (uint64_t i = 0; i < n; ++i) {
        const bool keeps = dropOutKeeps(i, static_cast<uint64_t>(seed), static_cast<uint64_t>(sequence), o.p);
        if (dtype == DataType::BF16) {
            const float x = __bfloat162float(xHost.getMemPtr<__nv_bfloat16>()[i]);
            const __nv_bfloat16 expected = __float2bfloat16_rn(keeps ? x * keptScale : 0.0f);
            mismatches += std::memcmp(&expected, opOut.getMemPtr<__nv_bfloat16>() + i, sizeof(expected)) != 0;
        } else if (dtype == DataType::FP16) {
            const float x = __half2float(xHost.getMemPtr<half>()[i]);
            const half expected = __float2half_rn(keeps ? x * keptScale : 0.0f);
            mismatches += std::memcmp(&expected, opOut.getMemPtr<half>() + i, sizeof(expected)) != 0;
        } else {
            const float x = xHost.getMemPtr<float>()[i];
            const float expected = keeps ? x * keptScale : 0.0f;
            mismatches += std::memcmp(&expected, opOut.getMemPtr<float>() + i, sizeof(expected)) != 0;
        }
    }

    std::vector<Candidate*> candidates{&op, &mul, &opRes, &mulRes};
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create event");
    check(cudaEventCreate(&stop), "create event");
    for (Candidate* c : candidates) {
        for (auto& launch : c->launches) launch();  // loads each kernel and touches every plan
    }
    stream.synchronize();
    for (int sample = 0; sample < o.samples + 2; ++sample) {
        for (Candidate* c : candidates) {
            check(cudaEventRecord(start, stream.getStream()), "record start");
            for (auto& launch : c->launches) launch();
            check(cudaEventRecord(stop, stream.getStream()), "record stop");
            check(cudaEventSynchronize(stop), "sync stop");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            if (sample >= 2) c->samplesUs.push_back(1000.0 * ms / static_cast<double>(sets));
        }
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);

    std::printf("%-4s n=%-10llu sets=%-3llu op==host mask: %s\n", dtypeName.c_str(), static_cast<unsigned long long>(n),
                static_cast<unsigned long long>(sets), mismatches == 0 ? "bitwise" : (std::to_string(mismatches) + " MISMATCHES").c_str());
    double mulMedian = 0.0;
    for (Candidate* c : candidates) {
        std::sort(c->samplesUs.begin(), c->samplesUs.end());
        const double median = c->samplesUs[c->samplesUs.size() / 2];
        const double p10 = c->samplesUs[c->samplesUs.size() / 10];
        const double p90 = c->samplesUs[c->samplesUs.size() * 9 / 10];
        if (c == &mul) mulMedian = median;
        std::printf("    %-9s %9.2f us  [p10 %9.2f  p90 %9.2f]  %6.3f TB/s", c->name.c_str(), median, p10, p90,
                    c->bytesPerLaunch / (median * 1e6));
        std::printf("\n");
    }
    std::printf("    op / x*1.25 time %.3f\n", op.samplesUs[op.samplesUs.size() / 2] / mulMedian);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        ScopedGpu scopedGpu(0);
        Stream stream(0);
        for (const std::string& dtype : o.dtypes) {
            for (uint64_t n : o.elements) runCase(o, dtype, n, stream);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_dropout_benchmark: %s\n", e.what());
        return 1;
    }
}

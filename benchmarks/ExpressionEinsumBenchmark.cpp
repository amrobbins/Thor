// Expression einsum benchmark (thor_expression_einsum_benchmark): Expression::einsum against the Einsum layer's own
// objects, forward and backward, on einsums deep learning models write (plans/Thor_Expression_Einsum_Staged_Design_2026-12-20.md).
//
// For every case and dtype (FP32, BF16, FP16):
//   - fwd_layer_us: Einsum::stamp (what EinsumLayer's forward runs, without its batch axis) run on its own;
//   - fwd_expr_us: a FusedEquation whose output is Expression::einsum of the inputs (one Einsum stage);
//   - bwd_layer_us: StampedEinsumOperandBackward for every operand, one after another (EinsumLayer's backward);
//   - bwd_expr_us: the backward plan of compileBackward (one EinsumBackward stage per operand);
//   - the ratios expr / layer, and whether the outputs and gradients are bitwise the same.
// The Expression path runs the same stamped einsums as the layer, so the ratios measure the stage and plan around them.
//
// Timing: each measurement runs the launch back to back for about --sample-us of GPU time between two events; the
// reported time is the median of --samples such samples over their launch count, after --warmup launches.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumBackwardPlanner.h"
#include "Utilities/TensorOperations/Einsum/EinsumOperandBackward.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

struct Options {
    int samples = 7;
    int warmup = 3;
    double sample_us = 2000.0;
    std::vector<std::string> dtypes{"fp32", "bf16", "fp16"};
    std::string case_filter;
};

struct BenchCase {
    std::string name;
    std::string equation;
    std::vector<std::vector<uint64_t>> dims;
};

const std::vector<BenchCase> kCases = {
    {"linear", "bsk,kn->bsn", {{8, 512, 1024}, {1024, 4096}}},
    {"attention_scores", "bhqd,bhkd->bhqk", {{8, 16, 512, 64}, {8, 16, 512, 64}}},
    {"attention_values", "bhqk,bhkd->bhqd", {{8, 16, 512, 512}, {8, 16, 512, 64}}},
    {"batched_gemm", "bij,bjk->bik", {{64, 256, 256}, {64, 256, 256}}},
    {"bilinear", "bi,ij,bj->b", {{4096, 256}, {256, 256}, {4096, 256}}},
    {"chain", "ij,jk,kl->il", {{1024, 1024}, {1024, 1024}, {1024, 1024}}},
    {"outer", "bi,bj->bij", {{256, 256}, {256, 256}}},
    {"row_sum", "bij->bj", {{64, 1024, 1024}}},
    {"transpose", "bij->bji", {{64, 1024, 1024}}},
};

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

DataType parseDType(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    throw std::invalid_argument("unknown dtype " + name);
}

uint64_t elementCount(const std::vector<uint64_t>& dims) {
    uint64_t count = 1;
    for (uint64_t d : dims) count *= d;
    return count;
}

Tensor randomTensor(DataType dtype, const std::vector<uint64_t>& dims, std::mt19937& rng, Stream& stream) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    Tensor host(cpu, TensorDescriptor(dtype, dims));
    std::uniform_int_distribution<int> distribution(-8, 8);
    for (uint64_t i = 0; i < host.getTotalNumElements(); ++i) {
        const float value = static_cast<float>(distribution(rng)) * 0.0625f;
        if (dtype == DataType::FP16) {
            host.getMemPtr<half>()[i] = __float2half_rn(value);
        } else if (dtype == DataType::BF16) {
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(value);
        } else {
            host.getMemPtr<float>()[i] = value;
        }
    }
    Tensor device(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

bool sameBytes(const Tensor& a, const Tensor& b, Stream& stream) {
    if (a.getDataType() != b.getDataType() || a.getDimensions() != b.getDimensions()) return false;
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    Tensor ha(cpu, a.getDescriptor());
    Tensor hb(cpu, b.getDescriptor());
    ha.copyFromAsync(a, stream);
    hb.copyFromAsync(b, stream);
    stream.synchronize();
    // Raw bytes: getMemPtr's element type must match the dtype, so read through void.
    return std::memcmp(ha.getMemPtr<void>(), hb.getMemPtr<void>(), ha.getArraySizeInBytes()) == 0;
}

double medianUs(const std::function<void()>& launch, Stream& stream, const Options& options) {
    for (int i = 0; i < options.warmup; ++i) launch();
    stream.synchronize();
    cudaEvent_t start;
    cudaEvent_t stop;
    checkCuda(cudaEventCreate(&start), "cudaEventCreate");
    checkCuda(cudaEventCreate(&stop), "cudaEventCreate");
    auto timeRuns = [&](int runs) {
        checkCuda(cudaEventRecord(start, stream.getStream()), "cudaEventRecord");
        for (int i = 0; i < runs; ++i) launch();
        checkCuda(cudaEventRecord(stop, stream.getStream()), "cudaEventRecord");
        checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        return static_cast<double>(ms) * 1000.0;
    };
    const double one = std::max(1.0, timeRuns(1));
    const int runs = std::max(1, static_cast<int>(options.sample_us / one));
    std::vector<double> samples;
    for (int s = 0; s < options.samples; ++s) {
        samples.push_back(timeRuns(runs) / runs);
    }
    checkCuda(cudaEventDestroy(start), "cudaEventDestroy");
    checkCuda(cudaEventDestroy(stop), "cudaEventDestroy");
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void runCase(const BenchCase& c, DataType dtype, const Options& options) {
    Stream stream(0);
    std::mt19937 rng(17);
    std::vector<Tensor> operands;
    std::vector<Expression> expressions;
    std::unordered_map<std::string, Tensor> inputs;
    std::vector<std::string> names;
    for (size_t i = 0; i < c.dims.size(); ++i) {
        const std::string name = "x" + std::to_string(i);
        operands.push_back(randomTensor(dtype, c.dims[i], rng, stream));
        expressions.push_back(Expression::input(name, dtype, dtype));
        inputs.emplace(name, operands.back());
        names.push_back(name);
    }

    // The layer's objects.
    std::shared_ptr<StampedEinsum> layer_forward = Einsum(c.equation).stamp(operands, stream);
    const Tensor dy = randomTensor(dtype, layer_forward->getOutputTensor().getDimensions(), rng, stream);
    std::vector<std::vector<uint64_t>> dims;
    for (const Tensor& operand : operands) dims.push_back(operand.getDimensions());
    const EinsumLayerBackwardPlan plan = EinsumBackwardPlanner::parseAndPlan(c.equation, dims);
    std::vector<Tensor> layer_gradients;
    std::vector<std::shared_ptr<StampedEinsumOperandBackward>> layer_backward;
    for (uint32_t i = 0; i < operands.size(); ++i) {
        layer_gradients.emplace_back(operands[i].getPlacement(), operands[i].getDescriptor());
        layer_backward.push_back(StampedEinsumOperandBackward::stamp(plan, i, std::nullopt, dy, operands, layer_gradients.back(), stream));
    }

    // The Expression path.
    FusedEquation forward = FusedEquation::compile(Expression::outputs({{"y", Expression::einsum(c.equation, expressions)}}).physicalOutputs(), 0);
    StampedExecutionPlan forward_plan = forward.stamp(inputs, stream);
    FusedEquation backward = forward.compileBackward(names, std::string("dy"));
    std::unordered_map<std::string, Tensor> pair_inputs = inputs;
    pair_inputs.emplace("dy", dy);
    std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(pair_inputs, stream);
    StampedExecutionPlan& pair_forward = pair.first;
    StampedExecutionPlan& backward_plan = pair.second;

    const double fwd_layer = medianUs([&] { layer_forward->runOn(stream); }, stream, options);
    const double fwd_expr = medianUs([&] { forward_plan.runOn(stream); }, stream, options);
    pair_forward.runOn(stream);
    const double bwd_layer = medianUs([&] { for (const auto& b : layer_backward) b->runOn(stream); }, stream, options);
    const double bwd_expr = medianUs([&] { backward_plan.runOn(stream); }, stream, options);

    bool same = sameBytes(forward_plan.output("y"), layer_forward->getOutputTensor(), stream);
    for (uint32_t i = 0; i < operands.size(); ++i) {
        same = same && sameBytes(backward_plan.output(names[i] + "_grad"), layer_gradients[i], stream);
    }
    std::printf("%-18s %-5s %-22s %12.2f %12.2f %6.3f %12.2f %12.2f %6.3f %s\n",
                c.name.c_str(),
                TensorDescriptor::getElementTypeName(dtype).c_str(),
                c.equation.c_str(),
                fwd_layer,
                fwd_expr,
                fwd_expr / fwd_layer,
                bwd_layer,
                bwd_expr,
                bwd_expr / bwd_layer,
                same ? "bitwise" : "DIFFERS");
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--samples") {
            options.samples = std::stoi(value());
        } else if (arg == "--warmup") {
            options.warmup = std::stoi(value());
        } else if (arg == "--sample-us") {
            options.sample_us = std::stod(value());
        } else if (arg == "--dtypes") {
            options.dtypes.clear();
            std::string list = value();
            size_t start = 0;
            while (start <= list.size()) {
                const size_t comma = list.find(',', start);
                options.dtypes.push_back(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else if (arg == "--case") {
            options.case_filter = value();
        } else {
            std::fprintf(stderr, "usage: %s [--samples N] [--warmup N] [--sample-us US] [--dtypes fp32,bf16,fp16] [--case SUBSTRING]\n", argv[0]);
            return 2;
        }
    }
    std::printf("%-18s %-5s %-22s %12s %12s %6s %12s %12s %6s %s\n",
                "case", "dtype", "equation", "fwd_layer_us", "fwd_expr_us", "ratio", "bwd_layer_us", "bwd_expr_us", "ratio", "results");
    for (const BenchCase& c : kCases) {
        if (!options.case_filter.empty() && c.name.find(options.case_filter) == std::string::npos) continue;
        for (const std::string& dtype : options.dtypes) {
            try {
                runCase(c, parseDType(dtype), options);
            } catch (const std::exception& e) {
                std::printf("%-18s %-5s %-22s failed: %s\n", c.name.c_str(), dtype.c_str(), c.equation.c_str(), e.what());
            }
        }
    }
    return 0;
}

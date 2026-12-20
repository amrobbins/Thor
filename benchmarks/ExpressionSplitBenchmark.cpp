// thor_expression_split_benchmark: where a one-equation backward spends its time, against the same graph split into
// equations, stage by stage.
//
// Follows plans/Thor_GEMM_Epilogue_Fusion_Decision_Log_2026-12-05.md: an MLP's backward compiled as one equation took
// about 200 us (one layer) to 320 us (two GEMMs, hidden value internal) more than the same graph split into equations,
// at both 16384x4096x1024 and 8192^3, i.e. in proportion to the M x N hidden value (128 MiB in BF16 there), as if the
// one equation made one or two extra passes over it.
//
// Each case is compiled two ways through FusedEquation and AutoDiff and stamped as stampForwardBackwardPair stamps it:
//   one    one equation
//   split  the same graph split into equations (pre = x * w1; h = gelu(pre + b1); y = h * w2), each with its own
//          backward, the gradients handed from one to the next
// The cases (--modes):
//   layer     h = gelu(x * w1 + b1), h the output (a FullyConnected layer); backward from dh
//   block     h and y = h * w2 both outputs; backward from dy
//   internal  y = gelu(x * w1 + b1) * w2, y the only output (h internal); backward from dy
// Gradient outputs (--grad-outputs): preallocated (as a network's layers stamp them; default) or allocated by the stamp.
//
// Output, per case: forward and backward medians of both ways; then, with --stages=all (default) or backward, every
// plan's stages in order: kind, lane, dependencies, the median time of the stage run alone, its rate (TFLOP/s for a
// GEMM, TB/s over the bytes it reads and writes for the rest), what it runs, and the tensors it reads and writes.
// Tensors are named by address: the benchmark's own (x, w1, b1, w2, dy / dh, the split's pre / h / y, the gradient
// outputs), each forward plan's outputs (fwd:...) and retained values (ret:...), each backward plan's outputs
// (bwd:...); any other buffer is tmpN, numbered as first seen in the case. A plan's output copies (values no stage
// could write to their destination) are listed and timed after its stages. Each plan's line gives its own time, the
// sum of its stages run alone, and its copies.
//
// Operands rotate through instances spanning about 3x L2 (at most 8); times are medians of 7 samples, each a batch of
// back-to-back runs of about 2 ms.
//
// Usage: thor_expression_split_benchmark [--shapes=MxNxK,...] [--modes=layer,block,internal] [--dtypes=bf16,f16]
//            [--grad-outputs=preallocated|stamped] [--stages=all|backward|none] [--gpu=N]

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct Shape {
    int m, n, k;
};

struct Options {
    std::vector<Shape> shapes = {{16384, 4096, 1024}, {8192, 8192, 8192}, {16384, 1024, 4096}};
    std::vector<std::string> modes = {"layer", "block", "internal"};
    std::vector<std::string> dtypes = {"bf16"};
    bool preallocateGrads = true;
    std::string stages = "all";
    int gpuNum = 0;
};

DataType dataTypeFor(const std::string& name) {
    if (name == "bf16")
        return DataType::BF16;
    if (name == "f16")
        return DataType::FP16;
    throw std::invalid_argument("unknown dtype " + name + " (bf16 or f16)");
}

std::string typeName(DataType dataType) { return TensorDescriptor::getElementTypeName(dataType); }

// Median time of one step, in microseconds: 7 samples, each a batch of back-to-back steps of about 2 ms.
double timeSteps(const std::function<void(uint64_t)>& step, cudaStream_t stream, int samples = 7) {
    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "event");
    checkCuda(cudaEventCreate(&stop), "event");
    auto batch = [&](uint64_t count, uint64_t first) {
        checkCuda(cudaEventRecord(start, stream), "record");
        for (uint64_t i = 0; i < count; ++i)
            step(first + i);
        checkCuda(cudaEventRecord(stop, stream), "record");
        checkCuda(cudaEventSynchronize(stop), "sync");
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        return static_cast<double>(ms) * 1000.0 / static_cast<double>(count);
    };
    batch(2, 0);  // load and warm
    const double probe = batch(4, 2);
    const uint64_t count = std::clamp<uint64_t>(static_cast<uint64_t>(2000.0 / std::max(probe, 1.0)), 4, 2000);
    std::vector<double> times;
    for (int s = 0; s < samples; ++s)
        times.push_back(batch(count, 6 + s * count));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> items;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ','))
        if (!item.empty())
            items.push_back(item);
    return items;
}

Options parseOptions(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const std::string& prefix) -> std::optional<std::string> {
            if (arg.rfind(prefix, 0) == 0)
                return arg.substr(prefix.size());
            return std::nullopt;
        };
        if (auto v = value("--shapes=")) {
            o.shapes.clear();
            for (const std::string& item : splitList(*v)) {
                Shape s{};
                if (std::sscanf(item.c_str(), "%dx%dx%d", &s.m, &s.n, &s.k) != 3)
                    throw std::invalid_argument("shape " + item + " is not MxNxK");
                o.shapes.push_back(s);
            }
        } else if (auto v = value("--modes=")) {
            o.modes = splitList(*v);
            for (const std::string& mode : o.modes)
                if (mode != "layer" && mode != "block" && mode != "internal")
                    throw std::invalid_argument("unknown mode " + mode);
        } else if (auto v = value("--dtypes=")) {
            o.dtypes = splitList(*v);
        } else if (auto v = value("--grad-outputs=")) {
            if (*v != "preallocated" && *v != "stamped")
                throw std::invalid_argument("--grad-outputs is preallocated or stamped");
            o.preallocateGrads = *v == "preallocated";
        } else if (auto v = value("--stages=")) {
            if (*v != "all" && *v != "backward" && *v != "none")
                throw std::invalid_argument("--stages is all, backward or none");
            o.stages = *v;
        } else if (auto v = value("--gpu=")) {
            o.gpuNum = std::stoi(*v);
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
    return o;
}

// The equations of one dtype, compiled once and stamped per mode, shape and instance.
struct Equations {
    FusedEquation layerBackward, blockBackward, internalBackward;  // one equation each
    FusedEquation preForward, preBackward;                         // split: pre = x * w1
    FusedEquation actForward, actBackward;                         //        h = gelu(pre + b1)
    FusedEquation outForward, outBackward;                         //        y = h * w2
};

Equations compileEquations(DataType t, int gpuNum) {
    const Expression x = Expression::input("x", t, t);
    const Expression w1 = Expression::input("w1", t, t);
    const Expression b1 = Expression::input("b1", t, t);
    const Expression w2 = Expression::input("w2", t, t);
    const Expression pre = Expression::input("pre", t, t);
    const Expression h = Expression::input("h", t, t);

    auto hiddenOf = [&](const Expression& preactivation) { return (preactivation + b1).gelu(); };
    auto firstGemm = [&]() { return Expression::matmul(x, w1, false, false, DataType::FP32, t); };
    auto secondGemm = [&](const Expression& hidden) { return Expression::matmul(hidden, w2, false, false, DataType::FP32, t); };
    auto compile = [&](const Outputs& outputs) { return FusedEquation::compile(outputs.physicalOutputs(), gpuNum); };

    const Expression hidden = hiddenOf(firstGemm());
    FusedEquation layerForward = compile(Expression::outputs({{"h", hidden}}));
    FusedEquation blockForward = compile(Expression::outputs({{"h", hidden}, {"y", secondGemm(hidden)}}));
    FusedEquation internalForward = compile(Expression::outputs({{"y", secondGemm(hidden)}}));
    FusedEquation preForward = compile(Expression::outputs({{"pre", firstGemm()}}));
    FusedEquation actForward = compile(Expression::outputs({{"h", hiddenOf(pre)}}));
    FusedEquation outForward = compile(Expression::outputs({{"y", secondGemm(h)}}));

    FusedEquation layerBackward = layerForward.compileBackward({"x", "w1", "b1"}, "dh");
    FusedEquation blockBackward =
        blockForward.compileBackward({"x", "w1", "b1", "w2"}, std::unordered_map<std::string, std::string>{{"y", "dy"}});
    FusedEquation internalBackward = internalForward.compileBackward({"x", "w1", "b1", "w2"}, "dy");
    FusedEquation preBackward = preForward.compileBackward({"x", "w1"}, "dpre");
    FusedEquation actBackward = actForward.compileBackward({"pre", "b1"}, "dh");
    FusedEquation outBackward = outForward.compileBackward({"h", "w2"}, "dy");
    return Equations{std::move(layerBackward), std::move(blockBackward), std::move(internalBackward),
                     std::move(preForward),    std::move(preBackward),   std::move(actForward),
                     std::move(actBackward),   std::move(outForward),    std::move(outBackward)};
}

// A stamped plan and the name it is reported under.
struct NamedPlan {
    std::string name;
    StampedExecutionPlan plan;
};

// One instance's stamped plans, in run order, and the tensors the benchmark made for it (by name, for the labels).
struct Plans {
    std::vector<NamedPlan> oneForward, oneBackward, splitForward, splitBackward;
    std::vector<std::pair<std::string, Tensor>> tensors;
};

// A backward that recomputes from its inputs stamps alone; one that needs its real forward is stamped as a pair, and its
// forward joins the forwards (it is part of the step).
void stampSplitBackward(const std::string& name,
                        const FusedEquation& backward,
                        const std::unordered_map<std::string, Tensor>& inputs,
                        const std::unordered_map<std::string, Tensor>& gradients,
                        Stream& stream,
                        Plans& p) {
    if (!backward.requiresForwardExecutionForBackward()) {
        p.splitBackward.push_back({name, backward.stamp(inputs, stream, {}, gradients)});
        return;
    }
    auto [forward, backwardPlan] = backward.stampForwardBackwardPair(inputs, stream, {}, gradients);
    p.splitForward.push_back({name + "(fwd)", std::move(forward)});
    p.splitBackward.push_back({name, std::move(backwardPlan)});
}

Plans stampInstance(const Equations& e, const std::string& mode, DataType t, const Shape& s, bool preallocateGrads,
                    const TensorPlacement& gpu, Stream& stream) {
    const uint64_t m = s.m, n = s.n, k = s.k;
    const bool hasSecondGemm = mode != "layer";
    Plans p;
    auto make = [&](const std::string& name, std::vector<uint64_t> dims, double range) {
        Tensor tensor = range > 0.0 ? Tensor::randoms(gpu, TensorDescriptor(t, dims), stream, -range, range)
                                    : Tensor(gpu, TensorDescriptor(t, dims));
        p.tensors.emplace_back(name, tensor);
        return tensor;
    };
    Tensor x = make("x", {m, k}, 1.0);
    Tensor w1 = make("w1", {k, n}, 0.1);
    Tensor b1 = make("b1", {n}, 0.5);
    Tensor w2 = make("w2", {n, k}, 0.1);
    Tensor grad = hasSecondGemm ? make("dy", {m, k}, 1.0) : make("dh", {m, n}, 1.0);
    Tensor pre = make("split:pre", {m, n}, 0.0);
    Tensor h = make("split:h", {m, n}, 0.0);
    Tensor y = make("split:y", {m, k}, 0.0);

    // The gradient outputs, when preallocated: the one equation's, and the split's (each backward's, h_grad and pre_grad
    // the gradients handed on).
    auto gradients = [&](const std::string& prefix, const std::vector<std::pair<std::string, std::vector<uint64_t>>>& names) {
        std::unordered_map<std::string, Tensor> out;
        if (!preallocateGrads)
            return out;
        for (const auto& [name, dims] : names)
            out.emplace(name, make(prefix + name, dims, 0.0));
        return out;
    };

    const FusedEquation& one = mode == "layer" ? e.layerBackward : mode == "block" ? e.blockBackward : e.internalBackward;
    std::unordered_map<std::string, Tensor> oneInputs{{"x", x}, {"w1", w1}, {"b1", b1}};
    std::vector<std::pair<std::string, std::vector<uint64_t>>> oneGradNames{{"x_grad", {m, k}}, {"w1_grad", {k, n}}, {"b1_grad", {n}}};
    if (hasSecondGemm) {
        oneInputs.emplace("w2", w2);
        oneInputs.emplace("dy", grad);
        oneGradNames.push_back({"w2_grad", {n, k}});
    } else {
        oneInputs.emplace("dh", grad);
    }
    auto [oneForward, oneBackward] = one.stampForwardBackwardPair(oneInputs, stream, {}, gradients("one:", oneGradNames));
    p.oneForward.push_back({"one", std::move(oneForward)});
    p.oneBackward.push_back({"one", std::move(oneBackward)});

    // Split: the forwards write the interface tensors the next equations read; the backwards hand their gradients on.
    p.splitForward.push_back({"pre", e.preForward.stamp({{"x", x}, {"w1", w1}}, stream, {}, {{"pre", pre}})});
    p.splitForward.push_back({"act", e.actForward.stamp({{"pre", pre}, {"b1", b1}}, stream, {}, {{"h", h}})});
    Tensor dh = grad;
    if (hasSecondGemm) {
        p.splitForward.push_back({"out", e.outForward.stamp({{"h", h}, {"w2", w2}}, stream, {}, {{"y", y}})});
        stampSplitBackward("out", e.outBackward, {{"h", h}, {"w2", w2}, {"dy", grad}},
                           gradients("split:", {{"h_grad", {m, n}}, {"w2_grad", {n, k}}}), stream, p);
        dh = p.splitBackward.back().plan.output("h_grad");
    }
    stampSplitBackward("act", e.actBackward, {{"pre", pre}, {"b1", b1}, {"dh", dh}},
                       gradients("split:", {{"pre_grad", {m, n}}, {"b1_grad", {n}}}), stream, p);
    const Tensor dpre = p.splitBackward.back().plan.output("pre_grad");
    stampSplitBackward("pre", e.preBackward, {{"x", x}, {"w1", w1}, {"dpre", dpre}},
                       gradients("split:", {{"x_grad", {m, k}}, {"w1_grad", {k, n}}}), stream, p);
    return p;
}

void runAll(std::vector<NamedPlan>& plans) {
    for (NamedPlan& named : plans)
        named.plan.run();
}

// Names a case's buffers by address: known tensors by their own names, any other buffer tmpN as first seen.
class BufferLabels {
   public:
    void add(const std::string& name, const Tensor& tensor) {
        if (!tensor.isInitialized())
            return;
        const uintptr_t start = reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>());
        if (known_.find(start) == known_.end())
            known_[start] = {name, std::max<uint64_t>(tensor.getArraySizeInBytes(), 1)};
    }

    void addPlan(const std::string& prefix, const StampedExecutionPlan& plan, bool forward) {
        for (const auto& [name, tensor] : plan.getFinalOutputs())
            add(prefix + (forward ? "fwd:" : "bwd:") + name, tensor);
        for (const auto& [node, tensor] : plan.retainedForwardValues())
            add(prefix + "ret:node" + std::to_string(node), tensor);
    }

    std::string label(uintptr_t address) {
        if (address == 0)
            return "-";
        auto it = known_.upper_bound(address);
        if (it != known_.begin()) {
            --it;
            if (address < it->first + it->second.bytes)
                return address == it->first ? it->second.name : it->second.name + "+" + std::to_string(address - it->first) + "B";
        }
        auto tmp = temporaries_.find(address);
        if (tmp == temporaries_.end())
            tmp = temporaries_.emplace(address, "tmp" + std::to_string(temporaries_.size())).first;
        return tmp->second;
    }

   private:
    struct Known {
        std::string name;
        uint64_t bytes;
    };
    std::map<uintptr_t, Known> known_;
    std::unordered_map<uintptr_t, std::string> temporaries_;
};

std::string dimsText(const std::vector<uint64_t>& dims) {
    std::string text = "[";
    for (size_t i = 0; i < dims.size(); ++i)
        text += (i ? "," : "") + std::to_string(dims[i]);
    return text + "]";
}

std::string tensorsText(const std::vector<StageTensorDiagnostic>& tensors, BufferLabels& labels) {
    std::string text;
    for (const StageTensorDiagnostic& tensor : tensors) {
        if (!text.empty())
            text += ", ";
        text += tensor.role + "=" + labels.label(tensor.address) + " " + dimsText(tensor.dims) + " " + typeName(tensor.dtype);
        if (!tensor.strides_elements.empty())
            text += " strides " + dimsText(tensor.strides_elements);
    }
    return text;
}

uint64_t bytesOf(const StageIoDiagnostic& io) {
    uint64_t bytes = 0;
    for (const StageTensorDiagnostic& tensor : io.reads)
        bytes += tensor.bytes;
    for (const StageTensorDiagnostic& tensor : io.writes)
        bytes += tensor.bytes;
    return bytes;
}

// Every stage of plan `index` in `group` (one per instance), timed alone; then its output copies; then the plan.
void reportPlan(const std::string& groupName,
                std::vector<Plans>& runs,
                std::vector<NamedPlan> Plans::*group,
                size_t index,
                BufferLabels& labels,
                cudaStream_t cs,
                Stream& stream) {
    const uint64_t instances = runs.size();
    const StampedExecutionPlan& plan0 = (runs[0].*group)[index].plan;
    const std::string planName = groupName + ":" + (runs[0].*group)[index].name;
    const std::vector<std::string> kinds = plan0.stageKindNames();
    const std::vector<uint32_t> lanes = plan0.stageLaneIndices();
    const std::vector<std::vector<uint32_t>> deps = plan0.stageDependencyIndices();
    const std::vector<StageIoDiagnostic> io = plan0.stageIoDiagnostics();
    std::unordered_map<uint32_t, uint64_t> gemmFlops;
    for (const StampedMatmulStageDiagnostic& matmul : plan0.matmulStageDiagnostics())
        gemmFlops[matmul.stage_index] = matmul.kernel.flop_count;

    double stageSum = 0.0;
    for (size_t s = 0; s < kinds.size(); ++s) {
        const double us = timeSteps(
            [&](uint64_t i) { (runs[i % instances].*group)[index].plan.runStageForDiagnostics(s, stream, {}); }, cs);
        stageSum += us;
        std::string depText;
        for (uint32_t dep : deps[s])
            depText += (depText.empty() ? "" : ",") + std::to_string(dep);
        std::string rate;
        char buffer[64];
        if (auto flops = gemmFlops.find(static_cast<uint32_t>(s)); flops != gemmFlops.end()) {
            std::snprintf(buffer, sizeof(buffer), "%7.1f TFLOP/s", static_cast<double>(flops->second) / (us * 1e6));
            rate = buffer;
        } else if (const uint64_t bytes = bytesOf(io[s]); bytes > 0) {
            std::snprintf(buffer, sizeof(buffer), "%7.2f TB/s   ", static_cast<double>(bytes) / (us * 1e6));
            rate = buffer;
        }
        std::printf("  %-14s #%-2zu %-20s lane %u deps %-8s %10.2f us %-16s %s\n", planName.c_str(), s, kinds[s].c_str(),
                    lanes[s], depText.empty() ? "-" : depText.c_str(), us, rate.c_str(), io[s].detail.c_str());
        if (!io[s].reads.empty())
            std::printf("      reads  %s\n", tensorsText(io[s].reads, labels).c_str());
        if (!io[s].writes.empty())
            std::printf("      writes %s\n", tensorsText(io[s].writes, labels).c_str());
    }

    double copies = 0.0;
    const std::vector<StageIoDiagnostic> copyIo = plan0.outputCopyIoDiagnostics();
    if (!copyIo.empty()) {
        copies = timeSteps([&](uint64_t i) { (runs[i % instances].*group)[index].plan.runOutputCopiesForDiagnostics(stream); }, cs);
        for (size_t c = 0; c < copyIo.size(); ++c) {
            std::printf("  %-14s copy %zu: reads %s\n", planName.c_str(), c, tensorsText(copyIo[c].reads, labels).c_str());
            std::printf("  %-14s         writes %s\n", planName.c_str(), tensorsText(copyIo[c].writes, labels).c_str());
        }
    }
    for (const auto& [node, tensor] : plan0.retainedForwardValues()) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>());
        std::printf("  %-14s retains node %u: %s %s %s\n", planName.c_str(), node, labels.label(address).c_str(),
                    dimsText(tensor.getDimensions()).c_str(), typeName(tensor.getDataType()).c_str());
    }
    const double whole = timeSteps([&](uint64_t i) { (runs[i % instances].*group)[index].plan.run(); }, cs);
    std::printf("  %-14s plan %.2f us; stages alone %.2f us; %zu output copies %.2f us\n\n", planName.c_str(), whole, stageSum,
                copyIo.size(), copies);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parseOptions(argc, argv);
        checkCuda(cudaSetDevice(o.gpuNum), "cudaSetDevice");
        cudaDeviceProp properties{};
        checkCuda(cudaGetDeviceProperties(&properties, o.gpuNum), "cudaGetDeviceProperties");
        const uint64_t l2Bytes = static_cast<uint64_t>(properties.l2CacheSize);
        Stream stream(o.gpuNum);
        const cudaStream_t cs = stream.getStream();
        const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, o.gpuNum);

        std::printf("grad outputs: %s\n", o.preallocateGrads ? "preallocated" : "stamped");
        for (const std::string& dtypeName : o.dtypes) {
            const DataType t = dataTypeFor(dtypeName);
            const Equations equations = compileEquations(t, o.gpuNum);
            for (const std::string& mode : o.modes) {
                for (const Shape& s : o.shapes) {
                    const uint64_t m = s.m, n = s.n, k = s.k;
                    char shape[32];
                    std::snprintf(shape, sizeof(shape), "%dx%dx%d", s.m, s.n, s.k);
                    const uint64_t instanceBytes = 2 * (m * k * 8 + k * n * 6 + m * n * 10);
                    const uint64_t instances = std::clamp<uint64_t>((3 * l2Bytes + instanceBytes - 1) / instanceBytes, 1, 8);

                    std::vector<Plans> runs;
                    try {
                        for (uint64_t i = 0; i < instances; ++i)
                            runs.push_back(stampInstance(equations, mode, t, s, o.preallocateGrads, gpu, stream));
                        // A backward reads its forward's values: run every forward once before timing backwards alone.
                        for (Plans& run : runs) {
                            runAll(run.oneForward);
                            runAll(run.splitForward);
                            runAll(run.oneBackward);
                            runAll(run.splitBackward);
                        }
                        stream.synchronize();
                    } catch (const std::exception& e) {
                        std::printf("%s %s %s stamp: %s\n", mode.c_str(), dtypeName.c_str(), shape, e.what());
                        (void)cudaGetLastError();
                        continue;
                    }

                    const double fwdOne = timeSteps([&](uint64_t i) { runAll(runs[i % instances].oneForward); }, cs);
                    const double fwdSplit = timeSteps([&](uint64_t i) { runAll(runs[i % instances].splitForward); }, cs);
                    const double bwdOne = timeSteps([&](uint64_t i) { runAll(runs[i % instances].oneBackward); }, cs);
                    const double bwdSplit = timeSteps([&](uint64_t i) { runAll(runs[i % instances].splitBackward); }, cs);
                    std::printf("== %s %s %s (%llu instances): forward one %.2f us, split %.2f us (%+.2f us); backward one %.2f us, "
                                "split %.2f us (%+.2f us)\n",
                                mode.c_str(), dtypeName.c_str(), shape, static_cast<unsigned long long>(instances), fwdOne,
                                fwdSplit, fwdOne - fwdSplit, bwdOne, bwdSplit, bwdOne - bwdSplit);
                    std::fflush(stdout);
                    if (o.stages == "none")
                        continue;

                    BufferLabels labels;
                    for (const auto& [name, tensor] : runs[0].tensors)
                        labels.add(name, tensor);
                    for (const NamedPlan& named : runs[0].oneForward)
                        labels.addPlan("one:", named.plan, true);
                    for (const NamedPlan& named : runs[0].oneBackward)
                        labels.addPlan("one:", named.plan, false);
                    for (const NamedPlan& named : runs[0].splitForward)
                        labels.addPlan("split:" + named.name + ":", named.plan, true);
                    for (const NamedPlan& named : runs[0].splitBackward)
                        labels.addPlan("split:" + named.name + ":", named.plan, false);

                    if (o.stages == "all") {
                        for (size_t i = 0; i < runs[0].oneForward.size(); ++i)
                            reportPlan("one.fwd", runs, &Plans::oneForward, i, labels, cs, stream);
                        for (size_t i = 0; i < runs[0].splitForward.size(); ++i)
                            reportPlan("split.fwd", runs, &Plans::splitForward, i, labels, cs, stream);
                    }
                    for (size_t i = 0; i < runs[0].oneBackward.size(); ++i)
                        reportPlan("one.bwd", runs, &Plans::oneBackward, i, labels, cs, stream);
                    for (size_t i = 0; i < runs[0].splitBackward.size(); ++i)
                        reportPlan("split.bwd", runs, &Plans::splitBackward, i, labels, cs, stream);
                    std::fflush(stdout);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_expression_split_benchmark: %s\n", e.what());
        return 1;
    }
}

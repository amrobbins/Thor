// thor_fused_convolution_benchmark: what the kernel stitcher (StitchedKernels.h) gives Thor's direct convolution
// kernels on the device: a convolution and the operations after it as one kernel, against each by itself.
//
// For each convolution (BF16, channels last), the operations after it:
//   bias, relu | scale, shift, relu (a batch normalization on running statistics) | add (a skip tensor) |
//   add, scale, shift, relu
// and of a backward: gradient, relu' (the convolution's gradient of x from dZ, then the gradient of a ReLU before it, which
//   reads that ReLU's result: here "x" is dZ and "skip" the result)
// each as:
//   today            the convolution's kernel, then one Thor expression kernel for the operations: what Thor runs with
//                    fusing off
//   separate         the stitcher's kernels, nothing fused
//   sensitive alone  the convolution by itself and the operations after it fused (where that is not one of the others)
//   fused            everything fused, as the compiler makes it
//   fused, limit     and held to the most registers that keep the convolution's own blocks an SM
// and under them which of the four the stitcher took by its own timing, with the times it had: there the convolution's
// input has just been written and all else, the skip tensor too, is out of the cache.
// "conv" is the convolution alone, as Thor compiles it.
//
// cold_us: every run on another set of tensors, sets that together are at least 3 x L2 (of x and y), so what a run reads
// comes from memory, except what an earlier kernel of the same run wrote. warm_us: one set every run. The runs of a
// convolution are timed in turn, a pass of about --pass-us each, and the median of --samples passes is given: a drift of
// the clocks is every row's. TB/s is what a row's kernels read and write, over cold_us. "saves" is against "today".
//
// Every row's results are compared with today's kernels' on one set (a separate chain rounds each kernel's result to
// BF16 and a fused kernel does not, so within a few roundings); a row that differs says so and the exit code is 1.
//
// (Zip 2409's run had the operations written into the convolution's text by hand, in up to six forms: with the skip
// tensor loaded early and the register limit, fusing was the faster in all 30 cases, cold. The stitcher makes that form.)
//
//   thor_fused_convolution_benchmark [--cases=NAME[,NAME...]] [--samples=9] [--pass-us=4000] [--csv=<file>]

#include "benchmarks/DirectKernelTiming.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/DirectConvNdSource.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusableKernels.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::DirectKernelTiming;
using KernelStitcher::Grouping;

namespace {

constexpr int kGpu = 0;

struct Case {
    std::string name;
    uint64_t n = 0, channels = 0;
    std::vector<uint64_t> size;
    std::vector<uint32_t> kernel;
    uint32_t channels_per_group = 1;
};

const std::vector<Case>& cases() {
    static const std::vector<Case> all = {
        {"dw3x3", 32, 256, {56, 56}, {3, 3}, 1},     {"dw5x5", 32, 256, {56, 56}, {5, 5}, 1},
        {"dw7x7", 32, 96, {56, 56}, {7, 7}, 1},      {"dw3x3x3", 8, 64, {16, 56, 56}, {3, 3, 3}, 1},
        {"g4_3x3", 64, 256, {28, 28}, {3, 3}, 4},
    };
    return all;
}

enum class Pointwise { None, BiasRelu, NormRelu };

struct Operations {
    std::string name;
    bool add = false;
    Pointwise pointwise = Pointwise::None;
    bool gradient = false;  // the last pair above: neither of the two before
};

const std::vector<Operations>& operations() {
    static const std::vector<Operations> all = {
        {"bias, relu", false, Pointwise::BiasRelu},
        {"scale, shift, relu", false, Pointwise::NormRelu},
        {"add", true, Pointwise::None},
        {"add, scale, shift, relu", true, Pointwise::NormRelu},
        {"gradient, relu'", false, Pointwise::None, true},
    };
    return all;
}

Tensor empty(DataType dtype, const std::vector<uint64_t>& dims) {
    return Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, kGpu), TensorDescriptor(dtype, dims));
}

std::vector<float> hostFloats(const Tensor& tensor, Stream& stream) {
    Tensor host = tensor.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
    host.copyFromAsync(tensor, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    const bool bf16 = tensor.getDataType() == DataType::BF16;
    const __nv_bfloat16* halves = bf16 ? host.getMemPtr<__nv_bfloat16>() : nullptr;
    const float* floats = bf16 ? nullptr : host.getMemPtr<float>();
#pragma omp parallel for
    for (size_t i = 0; i < values.size(); ++i) values[i] = bf16 ? __bfloat162float(halves[i]) : floats[i];
    return values;
}

// The tensors of one run, by name. Of a run each: x, skip and y, and between the kernels z, u and v (all [rows,
// channels], channels last); shared by the runs: the rest.
using Set = std::unordered_map<std::string, Tensor>;

// One row of the table.
struct Row {
    Row(std::string operation, std::string how) : operation(std::move(operation)), how(std::move(how)) {}
    std::string operation, how;
    uint32_t launches = 1;
    // The convolution's kernel, or the one it is part of.
    uint32_t registers = 0, blocks_per_sm = 0, local_bytes = 0, steps_per_lane = 0, limit = 0;
    uint64_t blocks = 0;
    double bytes = 0.0;  // a run reads and writes
    std::function<void(size_t)> run;
    size_t separate = std::numeric_limits<size_t>::max();  // the row this one is measured against
    std::vector<double> cold, warm;
    std::string note;
    bool chosen = false;  // by the stitcher
    std::string after;    // a line under the row
};

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

double microseconds(const std::function<void(size_t)>& run, size_t sets, int iterations, size_t& next, Stream& stream) {
    Event start = stream.putEvent(true);
    for (int i = 0; i < iterations; ++i) run(sets == 1 ? 0 : next++ % sets);
    Event stop = stream.putEvent(true, true);
    return 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / iterations;
}

struct Options {
    std::vector<std::string> names;
    int samples = 9;
    double pass_us = 4000.0;
    std::string csv;
};

bool runCase(const Case& shape, const Options& options, std::vector<std::string>& csv) {
    Stream stream(kGpu);
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, kGpu) != cudaSuccess) throw std::runtime_error("no device properties");
    const DataType bf16 = DataType::BF16, fp32 = DataType::FP32;
    const uint64_t channels = shape.channels;

    DirectConvNd::ForwardSpec spec;
    spec.input_dtype = spec.filter_dtype = spec.output_dtype = bf16;
    spec.channels = channels;
    spec.channels_per_group = spec.outputs_per_group = shape.channels_per_group;
    spec.input_size = spec.output_size = shape.size;
    spec.kernel = shape.kernel;
    spec.stride.assign(shape.kernel.size(), 1);
    spec.dilation = spec.stride;
    uint64_t positions = shape.n, taps = 1;
    for (uint32_t k : shape.kernel) {
        spec.pre_padding.push_back(k / 2);
        taps *= k;
    }
    for (uint64_t size : shape.size) positions *= size;
    const uint64_t elements = positions * channels;
    const double tensor_bytes = 2.0 * static_cast<double>(elements);

    // The convolution alone, as Thor compiles and launches it, and its gradient of x: a forward kernel on the filter
    // reversed, of the same sizes here.
    const DirectConvNdForward convolution(spec, kGpu);
    const DirectConvNd::ForwardSpec gradient_spec = DirectConvNd::inputGradientSpecs(spec).front();
    const DirectConvNdForward gradient(gradient_spec, kGpu);
    // The ReLU's gradient as a layer's backward has it: of "dz" (the convolution's gradient) at the result, "skip".
    PhysicalOutputs relu = Expression::outputs({{"y", Expression::input("operand").relu()}}).physicalOutputs();
    resolveOutputsDTypesInPlace(relu, {bf16});
    const SavedForwardValueInputNames relu_result = gradientAtResultInputNames(relu);
    const PhysicalOutputs relu_gradient =
        buildBackwardOutputsWithForwardValueRequirements(relu, {"operand"}, std::string("dz"), std::unordered_map<std::string, std::vector<uint64_t>>{{"operand", {positions, channels}}}, false, relu_result).outputs;

    const uint64_t l2 = static_cast<uint64_t>(properties.l2CacheSize);
    const size_t set_count = static_cast<size_t>(std::clamp<uint64_t>((3 * l2 + 4 * elements - 1) / (4 * elements), 2, 24));
    const Tensor filter = randomTensor(bf16, {channels, taps * shape.channels_per_group}, stream);
    const Tensor bias = randomTensor(bf16, {channels}, stream);
    const Tensor scale = randomTensor(fp32, {channels}, stream), shift = randomTensor(fp32, {channels}, stream);
    const Set shared = {{"filter", filter}, {"bias", bias}, {"scale", scale}, {"shift", shift}};
    std::vector<Set> sets;
    for (size_t i = 0; i < set_count; ++i) {
        Set set = shared;
        for (const char* name : {"x", "skip"}) set.emplace(name, randomTensor(bf16, {positions, channels}, stream));
        for (const char* name : {"z", "u", "v", "y"}) set.emplace(name, empty(bf16, {positions, channels}));
        sets.push_back(std::move(set));
    }
    stream.synchronize();

    // The operations as the stitcher's kernels. The last elementwise one writes y.
    const auto sequenceOf = [&](const Operations& operation) {
        std::vector<FusableKernel> sequence;
        const auto rowsOf = [&](const std::string& name) { return FusableTensor{name, bf16, elements}; };
        const auto channelsOf = [&](const std::string& name, DataType dtype) { return FusableTensor{name, dtype, channels}; };
        size_t left = (operation.add ? 1 : 0) + (operation.pointwise == Pointwise::None ? 0 : 2);
        std::string last = "z";
        sequence.push_back(DirectConvNdForward::fusable(operation.gradient ? gradient_spec : spec, shape.n, {{"x", "x"}, {"filter", "filter"}, {"y", last}}));
        const char* const between[] = {"u", "v"};
        size_t made = 0;
        const auto append = [&](const std::string& label, const Expression& value, std::map<std::string, FusableTensor> inputs) {
            const std::string to = --left == 0 ? "y" : between[made++];
            inputs.emplace("a", rowsOf(last));
            sequence.push_back(fusablePointwise(label, Expression::outputs({{"y", value}}).physicalOutputs(), inputs, {{"y", rowsOf(to)}}, channels));
            last = to;
        };
        if (operation.gradient) {
            sequence.push_back(fusablePointwise("relu_gradient", relu_gradient, {{"operand", rowsOf("operand")}, {"dz", rowsOf("z")}, {relu_result.begin()->second, rowsOf("skip")}},
                                                {{relu_gradient.outputs.front().name, rowsOf("y")}}, channels));
            return sequence;
        }
        const Expression a = Expression::input("a");
        if (operation.add) append("add", a + Expression::input("b"), {{"b", rowsOf("skip")}});
        if (operation.pointwise == Pointwise::BiasRelu) append("bias", a + Expression::input("b"), {{"b", channelsOf("bias", bf16)}});
        if (operation.pointwise == Pointwise::NormRelu)
            append("scale_shift", a * Expression::input("s") + Expression::input("t"), {{"s", channelsOf("scale", fp32)}, {"t", channelsOf("shift", fp32)}});
        if (operation.pointwise != Pointwise::None) append("relu", a.relu(), {});
        return sequence;
    };
    const std::set<std::string> stored = {"y"};

    std::vector<Row> rows;
    const auto describeConvolution = [&](Row& row, const DirectConvNdForward& kernel) {
        const DirectConvNdForward::Launch launch = kernel.launchFor(shape.n);
        row.registers = kernel.registersPerThread();
        row.blocks_per_sm = kernel.blocksPerSm();
        row.local_bytes = kernel.localBytesPerThread();
        row.steps_per_lane = launch.steps_per_lane;
        row.blocks = launch.grid_blocks;
    };
    static const std::vector<Tensor> no_operands;
    {
        Row row("conv", "as Thor compiles it");
        describeConvolution(row, convolution);
        row.bytes = 2.0 * tensor_bytes;
        row.run = [&](size_t i) { convolution.run(sets[i].at("x"), filter, no_operands, sets[i].at("y"), shape.n, stream); };
        rows.push_back(std::move(row));
    }
    // A row of the stitcher's kernels, on tensors of the sets.
    const auto addStitched = [&](const std::string& operation, const std::string& how, const std::shared_ptr<const StitchedKernels>& kernels, double bytes) -> Row& {
        const StitchedKernels::Kernel& first = kernels->kernels().front();
        Row row(operation, how);
        row.registers = first.compiled.registers_per_thread;
        row.blocks_per_sm = first.compiled.blocks_per_sm;
        row.local_bytes = first.compiled.local_bytes_per_thread;
        row.steps_per_lane = std::get<unsigned int>(first.launch.scalars.at(1));
        row.limit = first.register_limit;
        row.blocks = first.launch.blocks;
        row.launches = static_cast<uint32_t>(kernels->kernels().size());
        row.bytes = bytes;
        Set own;
        for (const auto& [name, need] : kernels->tensors())
            if (!sets.front().contains(name)) own.emplace(name, empty(need.dtype, {need.elements}));
        std::vector<Set> tensors;
        for (const Set& set : sets) {
            tensors.push_back(set);
            tensors.back().insert(own.begin(), own.end());
        }
        row.run = [&stream, kernels, tensors = std::move(tensors)](size_t i) { kernels->run(tensors[i], stream); };
        rows.push_back(std::move(row));
        return rows.back();
    };
    // The bytes a row's kernels move: every element read or written by each.
    const auto bytesOf = [&](const StitchedKernels& kernels) {
        double bytes = 0.0;
        for (const StitchedKernels::Kernel& kernel : kernels.kernels())
            for (const KernelStitcher::StitchedKernel::Argument& argument : kernel.text.arguments)
                if (!argument.is_scalar && argument.elements == elements) bytes += tensor_bytes;
        return bytes;
    };

    // Thor's expression kernels, stamped for every set: z (the convolution's result) to y.
    std::vector<std::unique_ptr<StampedExecutionPlan>> plans;
    const auto stampPointwise = [&](const Operations& operation) {
        Expression value = Expression::input("z");
        std::unordered_map<std::string, Tensor> of_every_set;
        if (operation.add) value = value + Expression::input("skip");
        if (operation.pointwise == Pointwise::BiasRelu) {
            value = (value + Expression::input("bias")).relu();
            of_every_set.emplace("bias", bias);
        }
        if (operation.pointwise == Pointwise::NormRelu) {
            value = (value * Expression::input("scale") + Expression::input("shift")).relu();
            of_every_set.emplace("scale", scale);
            of_every_set.emplace("shift", shift);
        }
        const FusedEquation equation = FusedEquation::compile(operation.gradient ? relu_gradient : Expression::outputs({{"y", value.withOutputDType(bf16)}}).physicalOutputs(), kGpu);
        const std::string result = operation.gradient ? relu_gradient.outputs.front().name : "y";
        std::vector<StampedExecutionPlan*> of_set;
        for (Set& set : sets) {
            std::unordered_map<std::string, Tensor> inputs = of_every_set;
            inputs.emplace(operation.gradient ? "dz" : "z", set.at("z"));
            if (operation.add) inputs.emplace("skip", set.at("skip"));
            if (operation.gradient) inputs.insert({{"operand", set.at("skip")}, {relu_result.begin()->second, set.at("skip")}});  // operand: not read
            plans.push_back(std::make_unique<StampedExecutionPlan>(equation.stamp(inputs, stream, {}, {{result, set.at("y")}})));
            of_set.push_back(plans.back().get());
        }
        return of_set;
    };

    bool ok = true;
    for (const Operations& operation : operations()) {
        const size_t separate = rows.size();
        {
            Row row(operation.name, "today");
            const std::vector<StampedExecutionPlan*> after = stampPointwise(operation);
            const DirectConvNdForward* const first = operation.gradient ? &gradient : &convolution;
            describeConvolution(row, *first);
            row.launches = 2;
            row.bytes = tensor_bytes * (4.0 + (operation.add || operation.gradient ? 1.0 : 0.0));
            row.run = [&, first, after](size_t i) {
                first->run(sets[i].at("x"), filter, no_operands, sets[i].at("z"), shape.n, stream);
                after[i]->runOn(stream);
            };
            rows.push_back(std::move(row));
        }
        const std::vector<FusableKernel> sequence = sequenceOf(operation);
        {
            std::vector<KernelStitcher::KernelSource> sources;
            for (const FusableKernel& kernel : sequence) sources.push_back(kernel.source);
            std::vector<KernelStitcher::Groups> tried;
            const struct {
                Grouping grouping;
                bool at_limit;
                const char* how;
            } ways[] = {{Grouping::Separate, false, "separate"}, {Grouping::SensitiveAlone, false, "sensitive alone"}, {Grouping::Fused, false, "fused"}, {Grouping::Fused, true, "fused, limit"}};
            for (const auto& [grouping, at_limit, how] : ways) {
                KernelStitcher::Groups groups = KernelStitcher::groupSequence(sources, grouping);
                if (!at_limit && std::find(tried.begin(), tried.end(), groups) != tried.end()) continue;
                tried.push_back(std::move(groups));
                const auto kernels = std::make_shared<const StitchedKernels>(sequence, stored, grouping, at_limit, stream);
                addStitched(operation.name, how, kernels, bytesOf(*kernels)).separate = separate;
            }
        }
        // What the stitcher takes by itself.
        {
            const StitchedKernels chosen(sequence, stored, StitchedKernels::LastUses{{"x", 0}}, stream);
            std::string text;
            for (const StitchedKernels::Unit& unit : chosen.units()) {
                for (const StitchedKernels::Timed& timed : unit.timed) {
                    const char* const how = timed.at_limit ? "fused, limit" : timed.grouping == Grouping::Fused ? "fused" : timed.grouping == Grouping::Separate ? "separate" : "sensitive alone";
                    text += (text.empty() ? "" : "; ") + std::string(how) + (timed.failure.empty() ? format(" %.2f us", timed.microseconds) : " (" + timed.failure + ")");
                    if (!timed.chosen) continue;
                    for (Row& row : rows) row.chosen = row.chosen || (row.operation == operation.name && row.how == how);
                }
            }
            rows.back().after = "the stitcher's own timing: " + text;
        }

        // The results of every row against today's kernels', on the first set.
        cudaMemsetAsync(sets[0].at("y").getMemPtr<void>(), 0xFF, static_cast<size_t>(tensor_bytes), stream.getStream());
        rows[separate].run(0);
        const std::vector<float> want = hostFloats(sets[0].at("y"), stream);
        for (size_t r = separate + 1; r < rows.size(); ++r) {
            cudaMemsetAsync(sets[0].at("y").getMemPtr<void>(), 0xFF, static_cast<size_t>(tensor_bytes), stream.getStream());
            rows[r].run(0);
            const std::vector<float> got = hostFloats(sets[0].at("y"), stream);
            uint64_t differ = 0;
#pragma omp parallel for reduction(+ : differ)
            for (size_t i = 0; i < got.size(); ++i) {
                // Half a unit of BF16 for each rounding: of the convolution's result (as large as 16 here) and of y.
                const float allowed = 0.05f + 0.01f * std::fabs(want[i]);
                if (!(std::fabs(got[i] - want[i]) <= allowed)) ++differ;
            }
            if (differ != 0) {
                ok = false;
                rows[r].note = format("  WRONG: %lu of %lu elements", static_cast<unsigned long>(differ), static_cast<unsigned long>(got.size()));
            }
        }
    }

    // Every row in turn, a pass each, cold and then warm; the first round is not kept.
    std::vector<size_t> next(rows.size(), 0);
    std::vector<int> iterations;
    for (size_t r = 0; r < rows.size(); ++r) {
        const double once = microseconds(rows[r].run, set_count, static_cast<int>(2 * set_count), next[r], stream);
        // Whole rounds of the sets, so that every pass is of the same tensors.
        const int rounds = static_cast<int>(options.pass_us / std::max(once, 0.1) / static_cast<double>(set_count)) + 1;
        iterations.push_back(rounds * static_cast<int>(set_count));
    }
    for (int sample = -1; sample < options.samples; ++sample) {
        for (size_t r = 0; r < rows.size(); ++r) {
            const double cold = microseconds(rows[r].run, set_count, iterations[r], next[r], stream);
            const double warm = microseconds(rows[r].run, 1, iterations[r], next[r], stream);
            if (sample < 0) continue;
            rows[r].cold.push_back(cold);
            rows[r].warm.push_back(warm);
        }
    }

    std::printf("\n%s: batch %lu, %lu channels, a tensor %.1f MB, %zu sets (*: the stitcher's choice)\n", shape.name.c_str(), static_cast<unsigned long>(shape.n),
                static_cast<unsigned long>(channels), tensor_bytes / 1.0e6, set_count);
    std::printf("  %-24s %-22s %8s %5s %5s %7s %6s %6s %9s %6s %7s %9s %7s\n", "operations", "kernels", "launches", "regs", "limit", "blk/SM", "local", "steps",
                "cold_us", "TB/s", "saves", "warm_us", "saves");
    std::string last;
    for (const Row& row : rows) {
        const double cold = median(row.cold), warm = median(row.warm);
        std::string cold_saves, warm_saves;
        if (row.separate < rows.size()) {
            cold_saves = format("%.1f%%", 100.0 * (1.0 - cold / median(rows[row.separate].cold)));
            warm_saves = format("%.1f%%", 100.0 * (1.0 - warm / median(rows[row.separate].warm)));
        }
        std::printf("  %-24s %-22s %8u %5u %5u %7u %6u %6u %9.2f %6.2f %7s %9.2f %7s%s\n", row.operation == last ? "" : row.operation.c_str(),
                    (row.how + (row.chosen ? " *" : "")).c_str(), row.launches, row.registers, row.limit, row.blocks_per_sm, row.local_bytes, row.steps_per_lane, cold,
                    row.bytes / cold / 1.0e6, cold_saves.c_str(), warm, warm_saves.c_str(), row.note.c_str());
        if (!row.after.empty()) std::printf("  %-24s %s\n", "", row.after.c_str());
        last = row.operation;
        csv.push_back(format("%s,\"%s\",\"%s\",%u,%u,%u,%u,%u,%u,%lu,%.0f,%.3f,%.3f,%d,%s", shape.name.c_str(), row.operation.c_str(), row.how.c_str(), row.launches,
                             row.registers, row.limit, row.blocks_per_sm, row.local_bytes, row.steps_per_lane, static_cast<unsigned long>(row.blocks), row.bytes, cold, warm,
                             row.chosen ? 1 : 0, row.note.empty() ? "ok" : "wrong"));
    }
    std::fflush(stdout);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&](const char* name) { return arg.substr(std::string(name).size()); };
        if (arg.rfind("--cases=", 0) == 0) {
            options.names = splitList(value("--cases="), ',');
        } else if (arg.rfind("--samples=", 0) == 0) {
            options.samples = std::max(1, std::atoi(value("--samples=").c_str()));
        } else if (arg.rfind("--pass-us=", 0) == 0) {
            options.pass_us = std::max(100.0, std::atof(value("--pass-us=").c_str()));
        } else if (arg.rfind("--csv=", 0) == 0) {
            options.csv = value("--csv=");
        } else {
            std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, kGpu) != cudaSuccess) {
        std::fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    std::printf("%s; BF16; %d samples of %.0f us a row, in turn; cold: another set of tensors every run\n", properties.name, options.samples, options.pass_us);
    std::vector<std::string> csv = {"case,operations,kernel,launches,registers,limit,blocks_per_sm,local_bytes,steps_per_lane,blocks,bytes,cold_us,warm_us,chosen,check"};
    bool ok = true, any = false;
    for (const Case& shape : cases()) {
        if (!options.names.empty() && std::find(options.names.begin(), options.names.end(), shape.name) == options.names.end()) continue;
        any = true;
        try {
            ok = runCase(shape, options, csv) && ok;
        } catch (const std::exception& error) {
            std::printf("\n%s: failed: %s\n", shape.name.c_str(), error.what());
            ok = false;
        }
    }
    if (!any) {
        std::fprintf(stderr, "no case of those names\n");
        return 2;
    }
    if (!options.csv.empty()) {
        std::FILE* file = std::fopen(options.csv.c_str(), "w");
        if (file == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", options.csv.c_str());
            return 2;
        }
        for (const std::string& line : csv) std::fprintf(file, "%s\n", line.c_str());
        std::fclose(file);
    }
    return ok ? 0 : 1;
}

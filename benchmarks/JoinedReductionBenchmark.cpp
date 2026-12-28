// thor_joined_reduction_benchmark: reductions of several separate runs of axes, as one joined pass
// (Utilities/TensorOperations/Reduction/Joined/JoinedReduction.h) and as a pass a run with FP32 between them, against a device
// copy that moves the same bytes. In TB/s of the input's and the output's bytes.
//
// It says where the joined pass is the one to take: over the factors, the last axis (`inner`: how much a thread can load at
// once), the size, the number of outputs (a thread has one slot of them), the dtypes and an input off a 16-byte boundary.
// "takes" is what the reducer takes of the two (Joined/JoinedPass.h's joinedIsFaster), with a ! where that is the slower by
// 5% or more.
//
// Method (benchmarks/ColdTiming.h, as the reducer's audits): every launch reads and writes other views of two rings larger
// than the L2, so its input is cold and it pays for its output's write-back. A sample is about --interval-us of launches back
// to back; the two alternate. The passes are the reducer's own over one run each, stamped as a user's are, the largest factor
// first (the planner's order: the smallest tensor between). There are as many stamps as it takes for their intermediates to
// span 256 MiB, one after another, because a network's reduction finds its own as cold as that.
//
// Before timing, the two outputs of one input are compared: "differ" counts the values further apart than the rounding of
// the types allows.
//
// Then the joined pass between two pointwise kernels, as the kernel stitcher joins them: a product before it (m = a b) and a
// gate after it (z = s w), each alone and both. "apart": every kernel by itself, m and s written and read back; "fused": one
// kernel. In TB/s of the bytes that have to be moved either way (a, b, w and z, or s or m at an end). Sets of tensors that
// together are three times the L2 or more, a run on each in turn.
//
// Then a sum over many rows, as a bias's gradient is ([rows, channels] to [channels]), with a product before it that is stored too
// (m = a b, which the convolution's gradients read). "apart": the product, then the reducer's own passes. "fused": the product with
// a joined pass over some rows at once, then the reducer's passes over its partials (Joined::RowsInShards), at every power of two of
// rows at once; [ ] is the one rowsInShards takes, with a ! where another is faster by 5% or more, or apart is.
//
//   thor_joined_reduction_benchmark [--dtypes bf16,fp32,fp8] [--samples 11] [--interval-us 1000] [--cases substring] [--csv file]
//       [--fused-only] [--no-fused] [--rows-only]

#include "benchmarks/ColdTiming.h"
#include "benchmarks/DirectKernelTiming.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/StitchedKernels.h"
#include "Utilities/TensorOperations/Reduction/Joined/JoinedReduction.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::ReductionBenchmarking::ColdTiming;
using ReductionInternal::Joined::JoinedReductionKernel;
using ReductionInternal::Joined::JoinedShape;

namespace {

struct Options {
    std::vector<std::string> dtypes{"bf16", "fp32", "fp8"};
    int samples = 11;
    double interval_us = 1000.0;
    std::string cases, csv;
    bool alone = true, fused = true, rows = true;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--dtypes") o.dtypes = DirectKernelTiming::splitList(next(), ',');
        else if (arg == "--samples") o.samples = std::stoi(next());
        else if (arg == "--interval-us") o.interval_us = std::stod(next());
        else if (arg == "--cases") o.cases = next();
        else if (arg == "--csv") o.csv = next();
        else if (arg == "--fused-only") o.alone = false;
        else if (arg == "--no-fused") o.fused = o.rows = false;
        else if (arg == "--rows-only") o.alone = o.fused = false;
        else throw std::invalid_argument("unknown argument " + arg);
    }
    if (o.samples < 3) throw std::invalid_argument("--samples takes at least 3");
    if (!(o.interval_us > 0)) throw std::invalid_argument("--interval-us is over 0");
    return o;
}

DataType dtypeOf(const std::string& name) {
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    if (name == "fp32") return DataType::FP32;
    if (name == "fp8" || name == "e4m3") return DataType::FP8_E4M3;
    if (name == "e5m2") return DataType::FP8_E5M2;
    throw std::invalid_argument("dtype must be bf16, fp16, fp32, fp8 (e4m3) or e5m2: " + name);
}

struct Case {
    const char* what;
    std::vector<uint64_t> dims;
    std::vector<uint32_t> axes;
    ReductionOp op = ReductionOp::Sum;
    bool fp32_output = false;     // else the input's dtype
    uint64_t offset = 0;          // of the input's first element from a 256-byte boundary, in elements
};

const std::vector<Case>& cases() {
    static const std::vector<Case> all = {
        // The factors, over about 51 M elements (the 3-d one: 103 M) of 256 channels where that fits.
        {"factors 2x2", {16, 56, 2, 56, 2, 256}, {2, 4}},
        {"factors 3x3", {16, 37, 3, 37, 3, 256}, {2, 4}},
        {"factors 4x4", {16, 28, 4, 28, 4, 256}, {2, 4}},
        {"factors 8x8", {16, 14, 8, 14, 8, 256}, {2, 4}},
        {"factors 16x16", {16, 7, 16, 7, 16, 256}, {2, 4}},
        {"factors 2x2x2", {16, 8, 2, 28, 2, 28, 2, 128}, {2, 4, 6}},
        {"factors 4x4x4", {4, 4, 4, 14, 4, 14, 4, 256}, {2, 4, 6}},
        {"factors 2x32", {16, 56, 2, 14, 32, 128}, {2, 4}},
        {"factors 32x2", {16, 14, 32, 56, 2, 128}, {2, 4}},
        {"factors 2x128", {16, 28, 2, 14, 128, 64}, {2, 4}},
        {"factors 128x2", {16, 14, 128, 28, 2, 64}, {2, 4}},
        {"factors 4x4, the first axis", {4, 1024, 4, 3136}, {0, 2}},
        {"one factor 2", {48, 4096, 2, 128}, {2}},
        // The last axis.
        {"inner 3", {16, 512, 2, 512, 2, 3}, {2, 4}},
        {"inner 4", {16, 448, 2, 448, 2, 4}, {2, 4}},
        {"inner 16", {16, 224, 2, 224, 2, 16}, {2, 4}},
        {"inner 64", {16, 112, 2, 112, 2, 64}, {2, 4}},
        {"inner 100", {16, 90, 2, 90, 2, 100}, {2, 4}},
        {"inner 1280", {16, 25, 2, 25, 2, 1280}, {2, 4}},
        // The size.
        {"size 1/256", {1, 14, 2, 14, 2, 256}, {2, 4}},
        {"size 1/64", {1, 28, 2, 28, 2, 256}, {2, 4}},
        {"size 1/16", {1, 56, 2, 56, 2, 256}, {2, 4}},
        {"size 1/4", {4, 56, 2, 56, 2, 256}, {2, 4}},
        {"size 4", {64, 56, 2, 56, 2, 256}, {2, 4}},
        // Small ones of two steps a thread.
        {"4x4, size 1/16", {1, 28, 4, 28, 4, 256}, {2, 4}},
        {"4x4, size 1/64", {1, 14, 4, 14, 4, 256}, {2, 4}},
        {"4x4, size 1/256", {1, 7, 4, 7, 4, 256}, {2, 4}},
        // Few outputs under a large factor.
        {"outputs 262144, 16x16", {16, 16, 16, 16, 1024}, {1, 3}},
        {"outputs 65536, 16x16", {4, 16, 16, 16, 1024}, {1, 3}},
        {"outputs 16384, 32x32", {4, 32, 16, 32, 256}, {1, 3}},
        {"outputs 4096, 64x64", {4, 64, 4, 64, 256}, {1, 3}},
        // An input off a 16-byte boundary: by 1 element, and by 4.
        {"offset 1", {16, 56, 2, 56, 2, 256}, {2, 4}, ReductionOp::Sum, false, 1},
        {"offset 4", {16, 56, 2, 56, 2, 256}, {2, 4}, ReductionOp::Sum, false, 4},
        // Another output and another operation.
        {"to fp32", {16, 56, 2, 56, 2, 256}, {2, 4}, ReductionOp::Sum, true},
        {"max", {16, 56, 2, 56, 2, 256}, {2, 4}, ReductionOp::Max},
        {"l2 norm", {16, 56, 2, 56, 2, 256}, {2, 4}, ReductionOp::L2Norm},
    };
    return all;
}

uint64_t elementsOf(const std::vector<uint64_t>& dims) {
    uint64_t elements = 1;
    for (const uint64_t dim : dims) elements *= dim;
    return elements;
}

uint64_t bytesOf(DataType dtype, uint64_t elements) { return TensorDescriptor(dtype, {elements}).getArraySizeInBytes(); }

// The ring filled with values in [-1, 1] of the dtype.
void fill(Ring& ring, DataType dtype, Stream& stream) {
    const uint64_t pattern_bytes = std::min<uint64_t>(64 * MiB, ring.bytes());
    const Tensor pattern = DirectKernelTiming::randomTensor(dtype, {pattern_bytes / bytesOf(dtype, 1)}, stream);
    for (uint64_t at = 0; at < ring.bytes(); at += pattern_bytes)
        checkCuda(cudaMemcpyAsync(ring.storage().getMemPtr<uint8_t>() + at, pattern.getMemPtr(), std::min(pattern_bytes, ring.bytes() - at), cudaMemcpyDeviceToDevice, stream.getStream()),
                  "fill the input ring");
    stream.synchronize();
}

std::vector<float> hostValues(const StridedSpan& span, Stream& stream) {
    const uint64_t elements = span.getTotalNumElements();
    std::vector<uint8_t> raw(span.getArraySizeInBytes());
    checkCuda(cudaMemcpyAsync(raw.data(), span.getMemPtr(), raw.size(), cudaMemcpyDeviceToHost, stream.getStream()), "copy an output to the host");
    stream.synchronize();
    std::vector<float> values(elements);
    for (uint64_t i = 0; i < elements; ++i) {
        switch (span.getDataType()) {
            case DataType::FP32: values[i] = reinterpret_cast<const float*>(raw.data())[i]; break;
            case DataType::BF16: values[i] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(raw.data())[i]); break;
            case DataType::FP16: values[i] = __half2float(reinterpret_cast<const half*>(raw.data())[i]); break;
            case DataType::FP8_E4M3: values[i] = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(raw.data())[i]); break;
            default: values[i] = static_cast<float>(reinterpret_cast<const __nv_fp8_e5m2*>(raw.data())[i]); break;
        }
    }
    return values;
}

// One step of the type, relative; the two add in another order.
double stepOf(DataType dtype) {
    switch (dtype) {
        case DataType::FP32: return 1e-3;
        case DataType::BF16: return 1.0 / 128;
        case DataType::FP16: return 1.0 / 512;
        case DataType::FP8_E4M3: return 1.0 / 8;
        default: return 1.0 / 4;
    }
}

struct Candidate {
    std::function<void()> launch;
    uint64_t launches = 1;
    std::vector<double> samples_us;
    double time(Stream& stream, uint64_t count, const TimingEvent& start, const TimingEvent& stop) const {
        checkCuda(cudaEventRecord(start.handle, stream.getStream()), "record start");
        for (uint64_t l = 0; l < count; ++l) launch();
        checkCuda(cudaEventRecord(stop.handle, stream.getStream()), "record stop");
        checkCuda(cudaEventSynchronize(stop.handle), "wait for a sample");
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, start.handle, stop.handle), "elapsed");
        return 1000.0 * ms / static_cast<double>(count);
    }
};

struct Result {
    uint64_t moved = 0, factor = 0;
    uint32_t slot = 0, registers = 0;
    double compile_ms = 0, joined_us = 0, passes_us = 0, intermediate_bytes = 0;
    size_t passes = 0;
    bool takes_joined = false;
    uint64_t differ = 0;
};

// A pass a run, with FP32 between them. Of the operations that are a reduction of their own partial results: all of
// ReductionOp but SumSquares.
struct PassARun {
    std::vector<std::shared_ptr<StampedReducer>> stamps;
    double intermediate_bytes = 0;
    size_t passes = 0;

    PassARun(const Case& c, DataType output_dtype, const StridedSpan& input, const Stream& stream) {
        std::vector<uint32_t> axes = c.axes;
        std::stable_sort(axes.begin(), axes.end(), [&](uint32_t a, uint32_t b) { return c.dims[a] > c.dims[b]; });
        StridedSpan from = input;
        for (size_t i = 0; i < axes.size(); ++i) {
            const bool last = i + 1 == axes.size();
            stamps.push_back(Reducer(c.op, axes[i], last ? output_dtype : DataType::FP32).stamp(from, stream));
            from = stamps.back()->getOutputTensor();
            if (!last) intermediate_bytes += static_cast<double>(from.getArraySizeInBytes());
            for (const DensePhysicalPassDiagnostic& pass : stamps.back()->getDensePhysicalPassDiagnostics()) {
                ++passes;
                intermediate_bytes += static_cast<double>(pass.intermediate_bytes);
            }
        }
    }
    void run(const StridedSpan& input, const StridedSpan& output, Stream& stream) const {
        for (size_t i = 0; i < stamps.size(); ++i)
            stamps[i]->runOnTensorsForBenchmark(i == 0 ? input : StridedSpan(stamps[i - 1]->getOutputTensor()),
                                                i + 1 == stamps.size() ? output : StridedSpan(stamps[i]->getOutputTensor()), stream);
    }
};

Result run(const Options& o, const Case& c, DataType dtype, Ring& in, Ring& out, Stream& stream) {
    const DataType output_dtype = c.fp32_output ? DataType::FP32 : dtype;
    std::vector<uint64_t> output_dims;
    uint64_t factor = 1;
    for (uint32_t axis = 0; axis < c.dims.size(); ++axis) {
        if (std::find(c.axes.begin(), c.axes.end(), axis) == c.axes.end()) output_dims.push_back(c.dims[axis]);
        else factor *= c.dims[axis];
    }
    const uint64_t input_bytes = bytesOf(dtype, elementsOf(c.dims)), output_bytes = bytesOf(output_dtype, elementsOf(output_dims)), offset_bytes = bytesOf(dtype, 1) * c.offset;
    const auto nextInput = [&]() { return in.view(dtype, c.dims, in.take(input_bytes + offset_bytes) + offset_bytes); };
    const auto nextOutput = [&]() { return out.view(output_dtype, output_dims, out.take(output_bytes)); };

    Result result;
    result.moved = input_bytes + output_bytes;
    result.factor = factor;

    // The joined pass.
    ReductionInternal::DenseReductionOutputSpec spec;
    spec.value_dtype = output_dtype;
    const JoinedShape shape = ReductionInternal::Joined::joinedShapeOf(
        ReductionInternal::makeInitialDenseReductionProblem(c.dims, c.axes, ReductionInternal::DenseReductionAggregateKind::Value, spec));
    const ReductionInternal::ReductionStageSemantics semantics = ReductionInternal::makeValueReductionStageSemantics(c.op, ReductionInternal::ReductionStageRole::Complete, factor);
    const JoinedReductionKernel kernel(shape, semantics, dtype, output_dtype, stream.getGpuNum(), static_cast<uint32_t>(nextInput().alignmentBytes(16)));
    result.slot = kernel.slotElements();
    result.registers = kernel.kernel().registers_per_thread;
    result.compile_ms = kernel.kernel().compile_ms;

    // What the reducer takes, and its passes over one run each.
    const std::shared_ptr<StampedReducer> taken = Reducer(c.op, c.axes, output_dtype).stamp(nextInput(), stream);
    for (const DensePhysicalPassDiagnostic& pass : taken->getDensePhysicalPassDiagnostics()) result.takes_joined = result.takes_joined || pass.family.starts_with("joined:");
    std::vector<PassARun> stamps;
    stamps.emplace_back(c, output_dtype, nextInput(), stream);
    result.passes = stamps.front().passes;
    result.intermediate_bytes = stamps.front().intermediate_bytes;
    const uint64_t copies = result.intermediate_bytes == 0 ? 1 : std::clamp<uint64_t>(ceilDiv(256 * MiB, static_cast<uint64_t>(result.intermediate_bytes)), 1, 64);
    while (stamps.size() < copies) stamps.emplace_back(c, output_dtype, nextInput(), stream);
    size_t turn = 0;

    // Both on one input.
    {
        const StridedSpan input = nextInput(), joined = nextOutput();
        kernel.launch(input, joined, 1.0f, stream);
        const std::vector<float> got = hostValues(joined, stream);
        const StridedSpan reduced = nextOutput();
        stamps.front().run(input, reduced, stream);
        const std::vector<float> want = hostValues(reduced, stream);
        const double allowed = stepOf(output_dtype);
        for (size_t i = 0; i < got.size(); ++i) result.differ += !(std::fabs(got[i] - want[i]) <= allowed * (1.0 + std::fabs(want[i])));
    }

    Candidate joined, separate;
    joined.launch = [&]() { kernel.launch(nextInput(), nextOutput(), 1.0f, stream); };
    separate.launch = [&]() { stamps[turn++ % stamps.size()].run(nextInput(), nextOutput(), stream); };
    const TimingEvent start, stop;
    for (Candidate* candidate : {&joined, &separate}) {
        candidate->launch();
        candidate->launches = launchesPerSample(candidate->time(stream, 2, start, stop), o.interval_us, 128);
    }
    for (int sample = 0; sample < o.samples; ++sample)
        for (Candidate* candidate : {&joined, &separate}) candidate->samples_us.push_back(candidate->time(stream, candidate->launches, start, stop));
    stream.synchronize();
    result.joined_us = median(joined.samples_us);
    result.passes_us = median(separate.samples_us);
    return result;
}

struct FusedResult {
    double needed = 0, apart_us = 0, fused_us = 0;  // needed: bytes
    uint32_t slot = 0, registers = 0;
};

// The case's reduction with a product before it and a gate after it, or one of the two, apart and as one kernel.
FusedResult runFused(const Options& o, const Case& c, DataType dtype, bool product, bool gate, Stream& stream) {
    using KernelStitcher::PortAccess;
    uint64_t factor = 1;
    for (const uint32_t axis : c.axes) factor *= c.dims[axis];
    ReductionInternal::DenseReductionOutputSpec spec;
    spec.value_dtype = dtype;
    const JoinedShape shape = ReductionInternal::Joined::joinedShapeOf(
        ReductionInternal::makeInitialDenseReductionProblem(c.dims, c.axes, ReductionInternal::DenseReductionAggregateKind::Value, spec));
    const uint64_t inputs = shape.inputElements(), outputs = shape.outputElements();
    std::vector<FusableKernel> sequence;
    if (product) {
        KernelStitcher::KernelSource& source = sequence.emplace_back().source;
        source.label = "product";
        source.value = "{m} = {a} * {b};";
        source.inputs = {{"a", "a", dtype, PortAccess::Elementwise, inputs}, {"b", "b", dtype, PortAccess::Elementwise, inputs}};
        source.outputs = {{"m", "m", dtype, PortAccess::Elementwise, inputs}};
    }
    sequence.push_back(ReductionInternal::Joined::fusableJoinedReduction(
        shape, ReductionInternal::makeValueReductionStageSemantics(c.op, ReductionInternal::ReductionStageRole::Complete, factor), dtype, dtype, "m", "s", 1.0f));
    if (gate) {
        KernelStitcher::KernelSource& source = sequence.emplace_back().source;
        source.label = "gate";
        source.value = "{z} = {w} > 0.0f ? {s} : 0.0f;";
        source.inputs = {{"s", "s", dtype, PortAccess::Elementwise, outputs}, {"w", "w", dtype, PortAccess::Elementwise, outputs}};
        source.outputs = {{"z", "z", dtype, PortAccess::Elementwise, outputs}};
    }

    FusedResult result;
    result.needed = static_cast<double>(bytesOf(dtype, inputs) * (product ? 2 : 1) + bytesOf(dtype, outputs) * (gate ? 2 : 1));
    const StitchedKernels apart(sequence, {}, KernelStitcher::Grouping::Separate, /*at_limit=*/false, stream), fused(sequence, {}, KernelStitcher::Grouping::Fused, /*at_limit=*/false, stream);
    if (fused.kernels().size() != 1) throw std::runtime_error("the kernels do not fuse");
    result.slot = fused.kernels().front().text.elements_per_slot;
    result.registers = fused.kernels().front().compiled.registers_per_thread;

    cudaDeviceProp properties{};
    checkCuda(cudaGetDeviceProperties(&properties, stream.getGpuNum()), "device properties");
    const uint64_t sets = std::clamp<uint64_t>(ceilDiv(3 * static_cast<uint64_t>(properties.l2CacheSize), static_cast<uint64_t>(result.needed)), 2, 64);
    std::vector<StitchedKernels::Bound> bound_apart, bound_fused;
    for (uint64_t set = 0; set < sets; ++set) {
        std::unordered_map<std::string, Tensor> tensors;
        for (const auto& [name, need] : apart.tensors()) {  // every tensor of either
            Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(need.dtype, {need.elements}));
            tensor.fill(0.25f, stream);
            tensors.emplace(name, std::move(tensor));
        }
        bound_apart.push_back(apart.bind(tensors, stream.getGpuNum()));
        bound_fused.push_back(fused.bind(tensors, stream.getGpuNum()));
    }
    size_t turn_apart = 0, turn_fused = 0;
    Candidate separate, one;
    separate.launch = [&]() { bound_apart[turn_apart++ % sets].run(stream); };
    one.launch = [&]() { bound_fused[turn_fused++ % sets].run(stream); };
    const TimingEvent start, stop;
    for (Candidate* candidate : {&separate, &one}) {
        candidate->launch();
        candidate->launches = launchesPerSample(candidate->time(stream, 2, start, stop), o.interval_us, 128);
    }
    for (int sample = 0; sample < o.samples; ++sample)
        for (Candidate* candidate : {&separate, &one}) candidate->samples_us.push_back(candidate->time(stream, candidate->launches, start, stop));
    stream.synchronize();
    result.apart_us = median(separate.samples_us);
    result.fused_us = median(one.samples_us);
    return result;
}

struct RowsResult {
    double needed = 0, apart_us = 0;  // needed: bytes
    std::vector<std::pair<uint64_t, double>> fused_us;  // by the rows at once
    uint64_t taken = 0;                                 // by rowsInShards; 0: none
    uint64_t differ = 0;
};

// The sum of [rows, channels] over the rows, with what makes them.
RowsResult runRows(const Options& o, uint64_t rows, uint64_t channels, DataType dtype, Stream& stream) {
    namespace Joined = ReductionInternal::Joined;
    using KernelStitcher::PortAccess;
    const uint64_t elements = rows * channels;
    FusableKernel product;
    product.source.label = "product";
    product.source.value = "{m} = {a} * {b};";
    product.source.inputs = {{"a", "a", dtype, PortAccess::Elementwise, elements}, {"b", "b", dtype, PortAccess::Elementwise, elements}};
    product.source.outputs = {{"m", "m", dtype, PortAccess::Elementwise, elements}};

    cudaDeviceProp properties{};
    checkCuda(cudaGetDeviceProperties(&properties, stream.getGpuNum()), "device properties");
    int multiprocessors = 0;
    checkCuda(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, stream.getGpuNum()), "multiprocessors");
    const uint32_t slot = Joined::joinedSlotElements(channels, dtype, Joined::kSlotBytes, DataType::FP32, Joined::kSlotBytes);
    const std::optional<Joined::RowsInShards> taken = Joined::rowsInShards(1, rows, channels, dtype, slot, static_cast<uint32_t>(multiprocessors));

    RowsResult result;
    result.taken = taken.has_value() ? taken->pass.reduced.back() : 0;
    result.needed = static_cast<double>(3 * bytesOf(dtype, elements) + bytesOf(DataType::FP32, channels));
    const uint64_t sets = std::clamp<uint64_t>(ceilDiv(3 * static_cast<uint64_t>(properties.l2CacheSize), static_cast<uint64_t>(result.needed)), 2, 64);
    const auto made = [&](DataType of, const std::vector<uint64_t>& dims) {
        Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(of, dims));
        tensor.fill(0.25f, stream);
        return tensor;
    };
    std::vector<std::unordered_map<std::string, Tensor>> tensors(sets);
    std::vector<Tensor> sums;
    for (auto& set : tensors) {
        for (const char* const name : {"a", "b", "m"}) set.emplace(name, made(dtype, {rows, channels}));
        sums.push_back(made(DataType::FP32, {channels}));
    }

    // Each way: a kernel, then a reducer of its own.
    struct Way {
        uint64_t at_once = 0;
        std::vector<StitchedKernels::Bound> bound;
        std::vector<std::shared_ptr<StampedReducer>> reducers;
        size_t turn = 0;
        Candidate timed;
    };
    std::vector<std::unique_ptr<Way>> ways;
    const auto addWay = [&](uint64_t at_once) {
        auto way = std::make_unique<Way>();
        way->at_once = at_once;
        std::vector<FusableKernel> sequence = {product};
        if (at_once != 0) {
            Joined::JoinedShape shape;
            shape.kept.back() = rows / at_once;
            shape.reduced.back() = static_cast<uint32_t>(at_once);
            shape.inner = channels;
            sequence.push_back(Joined::fusableJoinedReduction(shape, {}, dtype, DataType::FP32, "m", "partials", 1.0f));
        }
        const StitchedKernels kernels(sequence, {"m"}, KernelStitcher::Grouping::Fused, /*at_limit=*/false, stream);
        if (kernels.kernels().size() != 1) throw std::runtime_error("the kernels do not fuse");
        for (uint64_t set = 0; set < sets; ++set) {
            std::unordered_map<std::string, Tensor> of_set = tensors[set];
            Tensor summed = of_set.at("m");
            if (at_once != 0) {
                summed = made(DataType::FP32, {rows / at_once, channels});
                of_set.emplace("partials", summed);
            }
            way->bound.push_back(kernels.bind(of_set, stream.getGpuNum()));
            way->reducers.push_back(Reducer(ReductionOp::Sum, 0U, DataType::FP32).stamp(summed, sums[set], stream));
        }
        way->timed.launch = [&stream, way = way.get(), sets]() {
            const size_t set = way->turn++ % sets;
            way->bound[set].run(stream);
            way->reducers[set]->run();
        };
        ways.push_back(std::move(way));
    };
    addWay(0);
    for (uint64_t at_once = 8; at_once <= Joined::kMostFactor && 2 * at_once <= rows; at_once *= 2)
        if (rows % at_once == 0) addWay(at_once);
    if (result.taken != 0 && std::none_of(ways.begin(), ways.end(), [&](const auto& way) { return way->at_once == result.taken; })) addWay(result.taken);

    const TimingEvent start, stop;
    for (const auto& way : ways) {
        way->timed.launch();
        const std::vector<float> got = hostValues(sums.front(), stream);
        const double want = 0.0625 * static_cast<double>(rows);
        for (const float value : got) result.differ += !(std::fabs(value - want) <= 1e-4 * want);
        way->timed.launches = launchesPerSample(way->timed.time(stream, 2, start, stop), o.interval_us, 64);
    }
    for (int sample = 0; sample < o.samples; ++sample)
        for (const auto& way : ways) way->timed.samples_us.push_back(way->timed.time(stream, way->timed.launches, start, stop));
    stream.synchronize();
    result.apart_us = median(ways.front()->timed.samples_us);
    for (const auto& way : ways)
        if (way->at_once != 0) result.fused_us.emplace_back(way->at_once, median(way->timed.samples_us));
    return result;
}

std::string text(const std::vector<uint64_t>& dims) {
    std::string out;
    for (const uint64_t dim : dims) out += (out.empty() ? "" : "x") + std::to_string(dim);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
        Stream stream(0);
        ScopedGpu scoped(0);
        Ring in(gpu, 4 * GiB), out(gpu, 2 * GiB);
        const CopyCurve copy = copyCurve(in, out, stream, 2 * GiB, o.interval_us);
        std::FILE* csv = nullptr;
        if (!o.csv.empty()) {
            csv = std::fopen(o.csv.c_str(), "w");
            if (csv == nullptr) throw std::runtime_error("cannot write " + o.csv);
            std::fprintf(csv, "dtype,case,dims,factor,moved_bytes,joined_us,passes_us,copy_us,joined_tbs,passes_tbs,copy_tbs,passes,intermediate_bytes,takes,slot_elements,registers,compile_ms,differ\n");
        }
        for (const std::string& name : o.dtypes) {
            if (!o.alone) break;
            const DataType dtype = dtypeOf(name);
            fill(in, dtype, stream);
            std::printf("\n%s                                                         TB/s\n%-28s %-24s %8s | %7s %7s %7s | %13s %-8s | %6s %4s %4s %7s | %s\n", name.c_str(), "case", "dims", "MB", "joined", "passes", "copy",
                        "passes/joined", "takes", "passes", "slot", "regs", "JIT ms", "differ");
            for (const Case& c : cases()) {
                if (!o.cases.empty() && std::string(c.what).find(o.cases) == std::string::npos) continue;
                try {
                    const Result r = run(o, c, dtype, in, out, stream);
                    const double moved = static_cast<double>(r.moved), copy_us = copy.us(moved);
                    const auto tbs = [&](double us) { return moved / us / 1e6; };
                    const double gain = r.passes_us / r.joined_us;
                    const std::string takes = r.takes_joined ? "joined" : "passes";
                    const bool slower = r.takes_joined ? gain <= 0.95 : gain >= 1.05;
                    std::printf("%-28s %-24s %8.1f | %7.2f %7.2f %7.2f | %13.2f %-8s | %6zu %4u %4u %7.0f | %llu\n", c.what, text(c.dims).c_str(), moved / 1e6, tbs(r.joined_us), tbs(r.passes_us), tbs(copy_us),
                                gain, (takes + (slower ? " !" : "")).c_str(), r.passes, r.slot, r.registers, r.compile_ms, static_cast<unsigned long long>(r.differ));
                    if (csv != nullptr)
                        std::fprintf(csv, "%s,\"%s\",%s,%llu,%llu,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%zu,%.0f,%s,%u,%u,%.1f,%llu\n", name.c_str(), c.what, text(c.dims).c_str(), static_cast<unsigned long long>(r.factor),
                                     static_cast<unsigned long long>(r.moved), r.joined_us, r.passes_us, copy_us, tbs(r.joined_us), tbs(r.passes_us), tbs(copy_us), r.passes, r.intermediate_bytes, takes.c_str(), r.slot, r.registers,
                                     r.compile_ms, static_cast<unsigned long long>(r.differ));
                } catch (const std::exception& error) {
                    std::printf("%-28s %-24s not run: %s\n", c.what, text(c.dims).c_str(), error.what());
                }
                std::fflush(stdout);
                if (csv != nullptr) std::fflush(csv);
            }
        }
        if (csv != nullptr) std::fclose(csv);
        in = Ring(gpu, MiB), out = Ring(gpu, MiB);  // their memory is the sets'
        if (o.rows) {
            std::FILE* rows_csv = o.csv.empty() ? nullptr : std::fopen((o.csv + ".rows.csv").c_str(), "w");
            if (rows_csv != nullptr) std::fprintf(rows_csv, "dtype,rows,channels,needed_bytes,rows_at_once,us,taken\n");
            std::printf("\na sum over rows, after a product that is stored too: apart in TB/s, then apart/fused by the rows at once\n");
            for (const std::string& name : o.dtypes) {
                for (const auto& [rows, channels] : std::vector<std::pair<uint64_t, uint64_t>>{{32 * 224 * 224, 64}, {32 * 112 * 112, 64}, {32 * 112 * 112, 128}, {32 * 56 * 56, 128}, {32 * 56 * 56, 256}, {32 * 28 * 28, 256},
                                                                                              {32 * 28 * 28, 512}, {32 * 14 * 14, 512}, {8 * 2048, 512}, {8 * 2048, 2048}, {8 * 2048, 8192}, {4 * 1024, 4096}, {32 * 112 * 112, 20}}) {
                    try {
                        const RowsResult r = runRows(o, rows, channels, dtypeOf(name), stream);
                        std::printf("%-5s %8llu x %-5llu %8.1f MB  %5.2f |", name.c_str(), static_cast<unsigned long long>(rows), static_cast<unsigned long long>(channels), r.needed / 1e6, r.needed / r.apart_us / 1e6);
                        double best = r.apart_us, chosen = r.apart_us;
                        for (const auto& [at_once, us] : r.fused_us) {
                            best = std::min(best, us);
                            if (at_once == r.taken) chosen = us;
                        }
                        for (const auto& [at_once, us] : r.fused_us) {
                            const bool taken = at_once == r.taken;
                            std::printf(taken ? " [%llu: %.2f]" : " %llu: %.2f", static_cast<unsigned long long>(at_once), r.apart_us / us);
                            if (rows_csv != nullptr)
                                std::fprintf(rows_csv, "%s,%llu,%llu,%.0f,%llu,%.3f,%d\n", name.c_str(), static_cast<unsigned long long>(rows), static_cast<unsigned long long>(channels), r.needed, static_cast<unsigned long long>(at_once), us, taken ? 1 : 0);
                        }
                        if (rows_csv != nullptr)
                            std::fprintf(rows_csv, "%s,%llu,%llu,%.0f,0,%.3f,%d\n", name.c_str(), static_cast<unsigned long long>(rows), static_cast<unsigned long long>(channels), r.needed, r.apart_us, r.taken == 0 ? 1 : 0);
                        std::printf("%s%s\n", r.taken == 0 ? " [apart]" : "", chosen >= 1.05 * best ? " !" : "");
                        if (r.differ != 0) std::printf("      %llu sums differ\n", static_cast<unsigned long long>(r.differ));
                    } catch (const std::exception& error) {
                        std::printf("%-5s %8llu x %-5llu not run: %s\n", name.c_str(), static_cast<unsigned long long>(rows), static_cast<unsigned long long>(channels), error.what());
                    }
                    std::fflush(stdout);
                }
            }
            if (rows_csv != nullptr) std::fclose(rows_csv);
        }
        if (!o.fused) return 0;
        std::FILE* fused_csv = o.csv.empty() ? nullptr : std::fopen((o.csv + ".fused.csv").c_str(), "w");
        if (fused_csv != nullptr) std::fprintf(fused_csv, "dtype,case,dims,fused_with,needed_bytes,apart_us,fused_us,slot_elements,registers\n");
        std::printf("\nbetween pointwise kernels                              TB/s\n%-5s %-28s %-24s %-16s %8s | %7s %7s | %11s | %4s %4s\n", "", "case", "dims", "with", "MB", "apart", "fused", "apart/fused",
                    "slot", "regs");
        for (const std::string& name : o.dtypes) {
            for (const Case& c : cases()) {
                const std::string what = c.what;
                if (what != "factors 2x2" && what != "factors 3x3" && what != "factors 4x4" && what != "factors 2x2x2" && what != "inner 3" && what != "size 1/16") continue;
                if (!o.cases.empty() && what.find(o.cases) == std::string::npos) continue;
                for (const auto& [with, product, gate] : {std::tuple{"a product before", true, false}, {"a gate after", false, true}, {"both", true, true}}) {
                    try {
                        const FusedResult r = runFused(o, c, dtypeOf(name), product, gate, stream);
                        std::printf("%-5s %-28s %-24s %-16s %8.1f | %7.2f %7.2f | %11.2f | %4u %4u\n", name.c_str(), c.what, text(c.dims).c_str(), with, r.needed / 1e6, r.needed / r.apart_us / 1e6,
                                    r.needed / r.fused_us / 1e6, r.apart_us / r.fused_us, r.slot, r.registers);
                        if (fused_csv != nullptr)
                            std::fprintf(fused_csv, "%s,\"%s\",%s,%s,%.0f,%.3f,%.3f,%u,%u\n", name.c_str(), c.what, text(c.dims).c_str(), with, r.needed, r.apart_us, r.fused_us, r.slot, r.registers);
                    } catch (const std::exception& error) {
                        std::printf("%-5s %-28s %-24s %-16s not run: %s\n", name.c_str(), c.what, text(c.dims).c_str(), with, error.what());
                    }
                    std::fflush(stdout);
                }
            }
        }
        if (fused_csv != nullptr) std::fclose(fused_csv);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

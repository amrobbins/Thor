// thor_conv1d_benchmark: Thor's 1D convolution.
//
// Default path, "direct": Thor's direct kernel (Utilities/Expression/DirectConv1d.h) on packed ragged values [A, C]
// with a [B + 1] row partition, depthwise, bias and ReLU fused. Forward (mode fwd) and backward: bwd (dX, dW and dBias
// from x and dY), bwd_nodx (dW and dBias only), bwd_nodw (dX only); their bytes are the active x, dY and, when written,
// dX. bwd_finish: the second launch of bwd alone, over the scratch bytes (a launch of more than one set of sums takes
// one: a set per lane, or per block where a block holds several lanes). The backward's default tap form is the one
// DirectConv1d::preferredTaps picks for it: window wherever it applies. Its default packet size is the one
// DirectConv1d::preferredMaxPacketElements picks (--max-packet=rule); --max-packet=8,2,1 times the backward at each
// packet size that gives. --steps=1,2,4,8 times the window kernels, forward and backward, at each count of values
// taken per pass of a strand's loop; the default, rule, is the one DirectConv1d::preferredValuesPerStep picks.
//
//   path, case, dtype, mode, epilogue, lengths   what ran. lengths is the row-length mix (full: every row M; uniform:
//                       U[1, M]; skewed: one row M, the rest U[1, M/8]; short: U[1, M/4]).
//   n, c, r, dilation, padding                   the geometry (n rows of up to M values, c channels, r taps).
//   taps                gather (r loads per value) or window (one load per value; dilation 1 only). By default the
//                       form DirectConv1d::preferredTaps picks; --taps=gather,window times both.
//   active              active values (the sum of the row lengths).
//   packet              channels per thread (--max-packet caps it).
//   step                values a strand takes per pass of its loop (--steps; window taps only).
//   lane_values, blocks the launch: values per lane and blocks (--min-lane and --grid-multiple change them; --min-lane=0
//                       is the launch's own rule).
//   us                  median time of one run, back to back, rotating through instances spanning about 3x L2.
//   tbps                minimal bytes / us, in TB/s: the active x, the filter and the active y.
//   copy_us, copy_tbps  a device copy of the active x bytes into y on the same instances: its time, and bytes read +
//                       written / us. Below a few MiB a launch's fixed cost dominates, so compare us with copy_us there.
//   host_us             host time to enqueue one run (the mean of 20 enqueues after a synchronize).
//   compile_ms          wall time to generate, compile and load the kernel (once per case, dtype and epilogue).
//   instances           (x, y) pairs rotated through.
//   resident, blocks_per_sm   blocks resident at once, and per SM (--blocks-per-sm caps it).
//   regs                registers a thread of the kernel uses (an SM has 65536 and holds whole blocks).
//   scratch_mib, launches     backward: the strands' sums between the two launches, and launches per run.
//
// Default path "direct_dense": the direct kernels on dense [N, C, W] (NCW), bias and ReLU fused. Forward (mode fwd):
// depthwise and grouped. Backward, depthwise only: bwd (dX, dW and dBias from x and dY, two launches), bwd_nodx
// (dW and dBias only) and bwd_nodw (dX only); their bytes are x, dY and, when written, dX. bwd_finish: the second
// launch of bwd alone, over the scratch bytes, where the launch takes one (column launches). --neighbors chooses the form of the backward's main kernel where it
// writes dX: rule (default) is the one DirectConv1d::preferredNeighbors picks; --neighbors=recompute,shared times both
// (shared only where it exists).
//   n, c_in, c, cg, m, w, w_out, r, stride, dilation, padding  the geometry: c output channels in groups of m, each
//                       group reading cg input channels (depthwise: cg = m = 1).
//   packet              positions per thread; in_packets: aligned input packets one output packet reads per input row
//                       (backward: the x and dY packets a strand reads per batch item).
//   lane_rows, blocks   the launch: batch items per lane and blocks.
//   tbps                the x, the filter and the y bytes / us. tflops: multiply-adds x 2 / us.
//   copy_us, copy_tbps  a device copy of as many bytes as the smaller of x and y holds, from x into y.
//   scratch_mib         backward: the partial sums of dW and dBias kept between the two launches.
//   neighbors, threads  backward: the main kernel's form and its block size.
//   launches            backward: 1 where the main kernel stores dW and dBias itself, 2 with the finish.
//   resident            blocks of the (main) kernel the device holds at once: blocks_per_sm times its SMs.
//   blocks_per_sm       resident blocks on an SM. --blocks-per-sm=0,2,3,... also times the kernels capped at 2, 3, ...
//                       (a cap at or above what a kernel reaches by itself is skipped): fewer threads at work at once.
//                       --blocks-per-sm=0,tune adds a row where tuneBlocksPerSm, timing the kernel, picks a cap.
//
// --paths=layer times the equations the Convolution1d layer builds for the cases its rule sends to the direct kernels
// (rule T: depthwise, and dense groups of up to 8 channels in and out with at most 28 taps, channels times kernel width;
// through Expression::directConv1d / RaggedExpression::directConv1d, bias and activation fused), with the dense and
// ragged columns below; rows layer_dense and layer_ragged. They should equal the direct paths' rows; stamp_ms is the
// layer's cold stamp. --epilogues takes bias_gelu (the layer's default activation) too.
// --paths=ragged_gemm times the GEMMs of channel mixing on packed ragged values done as X x W for every tap at once
// (the redo plan's engine B1, described where it is timed), with the ragged columns; the mixing cases of --paths=ragged.
// Its rows name the compute type in the path column: ragged_gemm_bf16, ragged_gemm_fp32 and ragged_gemm_tf32; a
// _native suffix marks the rows that start from the layer's [C_out, C_in, R] filter.
// --paths=ragged_group_gemm times the same for the grouped cases of --paths=ragged (groups other than 1, not depthwise)
// as a GEMM by group over column blocks of the packed values, described where it is timed.
// --paths=ragged_group_buckets probes those GEMMs at every row bucket a layer builds, described where it runs.
// --no-arena: ragged_mix without a plan-temporary scope.
// --paths=ragged_group_trigger --trial=NAME --rows=N [--csv-append]: one of those GEMMs in one layout, a process a
// trial, described where it runs.
// --contest-slack=A,B,C,D and --contest-sync: diagnostics of the cuBLASLt selection contests (any path).
// --paths=ragged_group_blocks times those GEMMs straight on cuBLASLt with every packed operand, the outputs too, as
// column blocks of its rows and only the active rows multiplied, described where it is timed.
// --paths=ragged_fold times the kernel that finishes that forward: the GEMM's tap planes summed into the output, with
// the epilogue (RaggedForwardSpec::fold), and the same keeping its pre-activation. --paths=ragged_unfold times the
// kernel that starts the backward: the tap planes' gradient and the bias gradient from dY. --max-packet,
// --grid-multiple and --blocks-per-sm apply to both. --paths=ragged_filter times the filter's copy to the GEMM's layout
// and back.
// --paths=ragged_mix times those two as the layer will run them: one equation, RaggedExpression::mixConv1d (the GEMM
// into tap planes, then the fold with the bias and the activation), stamped with the planes as a plan temporary. The
// mixing and grouped cases of --paths=ragged with the same columns, so a row compares with the ragged row of its case, dtype,
// mode, epilogue and lengths. The backward is the unfold and the GEMM's own two gradients. Where the result does not
// give the epilogue's derivative (bias_gelu), the forward stamped with a backward also stores the fold's
// pre-activation: its bwd rows are followed by fwd_keep rows, that training forward, to set against the fwd rows
// (the forward alone, which stores none). FP32 values compute on TF32 tensor cores, as a convolution may.
// The older paths are timed only when asked for (--paths=dense,ragged): cuDNN's contests make them slow to stamp.
//   dense   Expression::conv1d on [N, C, W] (NCW): a reshape to [N, C, 1, W] and one cuDNN convolution.
//   ragged  RaggedExpression::causalConv1d: packs the rows into a padded [B, C, 1, W] batch (W picked from the
//           placement-time width family by the longest row), zeroes the tail, runs cuDNN, unpacks.
//   Modes: fwd; bwd (the data and the filter gradient). Their columns: active is N x W_out for dense; width is the
//   padded width W the ragged run selected (W_out for dense); tflops is useful multiply-adds x 2 / us; padded_us is a
//   dense conv1d of the same convolution at the selected W (the cuDNN part of the ragged run); stamp_ms is the first
//   stamp with an empty convolution-selection cache (dense, and the first ragged lengths mix of a case); stages is the
//   plan's stage kinds.
//
// --paths=ragged_group_guard [--trial=family|batched|dense|dense_in] [--form=fwd|dx|dw] [--rows=N] [--guard-bytes=K] [--csv-append]: every candidate
// algorithm of those GEMMs' selection contests, launched on operands that end K bytes before unmapped memory (a read
// or a write further on faults and ends the process).
//
// Usage: thor_conv1d_benchmark [--paths=direct,direct_dense[,layer,dense,ragged,ragged_gemm,ragged_group_gemm,ragged_group_blocks,ragged_group_buckets,ragged_group_trigger,ragged_group_guard,ragged_fold,ragged_unfold,ragged_filter,ragged_mix]] [--dtypes=bf16,fp32] [--epilogues=bias_relu[,none,bias_gelu]]
//            [--lengths=full,uniform,skewed,short[,tiny]] [--case=NAME[,NAME...]] [--taps=rule[,gather,window]]
//            [--neighbors=rule[,recompute,shared]]
//            [--max-packet=rule[,N...]] [--steps=rule[,N...]] [--min-lane=0[,N...]] [--grid-multiple=1[,X...]]
//            [--blocks-per-sm=0[,N...|,tune]] [--modes=fwd,bwd] [--csv=FILE]

#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Tensor/RaggedTensorDescriptor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/GpuTailPageAllocation.h"
#include "Utilities/Common/GuardedDeviceTensor.h"
#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/RaggedExpression.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BucketedCublasGemm.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernel.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

enum class Padding { CAUSAL, SAME, VALID };

struct DenseCase {
    std::string name;
    uint64_t n, c_in, w, c_out, r;
    int32_t stride, dilation;
    uint64_t groups;
    Padding padding;
};

struct RaggedCase {
    std::string name;
    uint64_t batch, max_row, c_in, c_out, r;
    int32_t dilation;
    uint64_t groups;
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

std::optional<DataType> dtypeOf(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    return std::nullopt;
}

uint64_t elementBytes(DataType dtype) { return dtype == DataType::FP32 ? 4 : 2; }

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> items;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) items.push_back(item);
    }
    return items;
}

bool contains(const std::vector<std::string>& list, const std::string& item) {
    return std::find(list.begin(), list.end(), item) != list.end();
}

Tensor randomTensor(DataType dtype, const std::vector<uint64_t>& dims, Stream& stream) {
    Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(dtype, dims));
    tensor.fillRandom(-1.0, 1.0, stream);
    return tensor;
}

ConvolutionSpatial1d spatialFor(Padding padding, uint64_t w, uint64_t r, int32_t stride, int32_t dilation) {
    switch (padding) {
        case Padding::CAUSAL:
            return ConvolutionSpatial1d::causal(r, stride, dilation);
        case Padding::SAME:
            return ConvolutionSpatial1d::sameUpper(w, r, stride, dilation);
        case Padding::VALID:
            return ConvolutionSpatial1d::valid(stride, dilation);
    }
    throw std::logic_error("unknown padding");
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

// Mean host time to enqueue one run, over 20 enqueues after a synchronize (few enough not to fill the launch queue).
double hostMicroseconds(const std::function<void()>& run, Stream& stream) {
    stream.synchronize();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) run();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20.0;
    stream.synchronize();
    return us;
}

// A GPU tensor's values on the host (FP32 or BF16).
std::vector<float> hostValues(const Tensor& gpu, Stream& stream) {
    Tensor cpu = gpu.clone(TensorPlacement(TensorPlacement::MemDevices::CPU));
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    std::vector<float> values(cpu.getTotalNumElements());
    if (gpu.getDataType() == DataType::FP32) {
        std::memcpy(values.data(), cpu.getMemPtr(), values.size() * sizeof(float));
    } else if (gpu.getDataType() == DataType::BF16) {
        const uint16_t* raw = static_cast<const uint16_t*>(cpu.getMemPtr());
        for (size_t i = 0; i < values.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(raw[i]) << 16;
            std::memcpy(&values[i], &bits, sizeof(float));
        }
    } else {
        throw std::invalid_argument("hostValues: FP32 or BF16.");
    }
    return values;
}

size_t instancesFor(uint64_t bytes, uint64_t l2_bytes) {
    return static_cast<size_t>(std::clamp<uint64_t>((3 * l2_bytes + bytes - 1) / std::max<uint64_t>(bytes, 1), 1, 16));
}

std::string joinStages(const StampedExecutionPlan& plan) {
    std::string out;
    for (const std::string& name : plan.stageKindNames()) {
        if (!out.empty()) out += '|';
        out += name;
    }
    return out;
}

// One stamped instance: the plan that is timed and, for a backward that needs it, the forward it is paired with.
struct Instance {
    std::optional<StampedExecutionPlan> forward;
    StampedExecutionPlan plan;
};

// Stamps one instance of equation (a forward, or a backward from compileBackward) on inputs.
Instance stampInstance(const FusedEquation& equation,
                       bool backward,
                       const std::unordered_map<std::string, Tensor>& inputs,
                       Stream& stream) {
    if (backward && equation.requiresForwardExecutionForBackward()) {
        auto [forward, plan] = equation.stampForwardBackwardPair(inputs, stream);
        forward.run();
        return Instance{std::move(forward), std::move(plan)};
    }
    return Instance{std::nullopt, equation.stamp(inputs, stream)};
}

struct Timed {
    double us = 0.0;
    double host_us = 0.0;
    double stamp_ms = 0.0;
    size_t instances = 0;
    std::string stages;
    std::vector<RaggedConv1dStageDiagnostic> ragged_diagnostics;
};

// Stamps one instance per input set, then times the plans in rotation. With clear_selection_cache the first stamp
// starts from an empty convolution-selection cache, so its time includes every cuDNN plan contest.
// With time_paired_forward (a backward that is stamped with its forward): the forwards are timed, as training runs them,
// with whatever they retain for their backward.
Timed timeInstances(const FusedEquation& equation,
                    bool backward,
                    const std::vector<std::unordered_map<std::string, Tensor>>& input_sets,
                    Stream& stream,
                    bool clear_selection_cache,
                    bool time_paired_forward = false) {
    Timed timed;
    if (clear_selection_cache) clearCudnnFrontendConvolutionSelectionCacheForTests();
    std::vector<Instance> instances;
    const auto stamp_start = std::chrono::steady_clock::now();
    instances.push_back(stampInstance(equation, backward, input_sets.front(), stream));
    stream.synchronize();
    timed.stamp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stamp_start).count();
    for (size_t i = 1; i < input_sets.size(); ++i) instances.push_back(stampInstance(equation, backward, input_sets[i], stream));
    stream.synchronize();

    if (time_paired_forward && !instances.front().forward.has_value()) {
        throw std::runtime_error("timeInstances: this equation is not stamped with a forward to time.");
    }
    size_t next = 0;
    const auto run = [&]() {
        Instance& instance = instances[next++ % instances.size()];
        (time_paired_forward ? *instance.forward : instance.plan).runOn(stream);
    };
    timed.us = medianMicroseconds(run, stream);
    timed.host_us = hostMicroseconds(run, stream);
    timed.instances = instances.size();
    const StampedExecutionPlan& shown = time_paired_forward ? *instances.front().forward : instances.front().plan;
    timed.stages = joinStages(shown);
    timed.ragged_diagnostics = shown.raggedConv1dStageDiagnostics();
    return timed;
}

// The activation of an epilogue name: none, bias_relu (bias then ReLU), bias_gelu (bias then GELU, the layer's default).
Expression activated(const Expression& value, const std::string& epilogue) {
    if (epilogue == "bias_relu") return value.relu();
    if (epilogue == "bias_gelu") return value.gelu();
    return value;
}

// The direct kernels' epilogue for an epilogue name, as the Convolution1d layer builds it: an expression of "z".
std::optional<Expression> directEpilogue(const std::string& epilogue) {
    if (epilogue == "none") return std::nullopt;
    return activated(Expression::input(kDirectConv1dEpilogueInput), epilogue);
}

// The standalone kernels' epilogue for an epilogue name; bias_gelu comes from the emitter, as the layer's does.
DirectConv1d::Epilogue kernelEpilogue(const std::string& epilogue, DataType dtype) {
    if (epilogue == "bias_relu") return DirectConv1d::Epilogue::biasRelu(dtype);
    if (epilogue == "bias_gelu") return directConv1dKernelEpilogue(Expression::input(kDirectConv1dEpilogueInput).gelu(), dtype);
    return DirectConv1d::Epilogue::none();
}

// Dense conv1d: input [N, C_in, W], filter [C_out, C_in / groups, R], bias [C_out]. direct: Expression::directConv1d, as
// the Convolution1d layer builds a depthwise convolution (rule T); otherwise Expression::conv1d and a pointwise pass.
FusedEquation compileDense(DataType dtype,
                           const ConvolutionSpatial1d& spatial,
                           uint64_t groups,
                           uint64_t r,
                           const std::string& epilogue,
                           bool direct,
                           int gpu) {
    const Expression input = Expression::input("input", dtype, dtype);
    const Expression filter = Expression::input("filter", dtype, dtype);
    std::optional<Expression> bias;
    if (epilogue != "none") bias = Expression::input("bias", dtype, dtype);
    Expression output = direct ? Expression::directConv1d(input, filter, bias, r, spatial, groups, directEpilogue(epilogue), dtype)
                               : Expression::conv1d(input, filter, spatial, DataType::FP32, dtype, groups);
    if (!direct && bias.has_value()) output = activated(output + bias->unsqueeze({0, 2}), epilogue).withOutputDType(dtype);
    return FusedEquation::compile(Expression::outputs({{"output", output}}).physicalOutputs(), gpu);
}

// Ragged causal conv1d: values [B*M, C_in], offsets [B+1], filter [C_out, C_in / groups, R], bias [C_out]. direct:
// RaggedExpression::directConv1d, as the layer builds a depthwise convolution; otherwise causalConv1d.
FusedEquation compileRagged(DataType dtype, const RaggedCase& c, const std::string& epilogue, bool direct, int gpu) {
    const RaggedTensorDescriptor descriptor(
        dtype, {c.c_in}, c.batch, c.batch * c.max_row, c.max_row, DataType::UINT32);
    const RaggedExpression input = RaggedExpression::input("tokens", descriptor);
    const Expression filter = Expression::input("filter", dtype, dtype);
    std::optional<Expression> bias;
    if (epilogue != "none") bias = Expression::input("bias", dtype, dtype);
    RaggedExpression output = input;
    if (direct) {
        output = input.directConv1d(filter, bias, c.c_out, c.r, static_cast<uint32_t>(c.dilation),
                                    static_cast<uint32_t>(c.dilation * (c.r - 1)), c.groups, directEpilogue(epilogue), dtype);
    } else {
        output = input.causalConv1d(filter, c.c_out, c.r, c.dilation, DataType::FP32, dtype, c.groups);
        if (bias.has_value()) {
            output = output.mapValues([&](const Expression& values) { return activated(values + *bias, epilogue); });
        }
    }
    return FusedEquation::compile(Expression::outputs({{"output", output.getValues()}}).physicalOutputs(), gpu);
}

std::vector<uint64_t> rowLengths(const std::string& mix, uint64_t batch, uint64_t max_row, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const auto uniform = [&](uint64_t hi) { return 1 + rng() % std::max<uint64_t>(hi, 1); };
    std::vector<uint64_t> lengths(batch);
    for (uint64_t b = 0; b < batch; ++b) {
        if (mix == "full") {
            lengths[b] = max_row;
        } else if (mix == "uniform") {
            lengths[b] = uniform(max_row);
        } else if (mix == "skewed") {
            lengths[b] = b == 0 ? max_row : uniform(max_row / 8);
        } else if (mix == "short") {
            lengths[b] = uniform(max_row / 4);
        } else if (mix == "tiny") {
            // A few values a row: a batch of under 128 packed rows (not in the default mixes).
            lengths[b] = std::min<uint64_t>(max_row, 3);
        } else {
            throw std::invalid_argument("unknown lengths mix " + mix);
        }
    }
    return lengths;
}

// A [B+1] UINT32 offsets tensor on the GPU with its host partition published.
Tensor raggedOffsets(const std::vector<uint64_t>& host_offsets, uint64_t max_row, Stream& stream) {
    const uint64_t batch = host_offsets.size() - 1;
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(DataType::UINT32, {batch + 1}));
    uint32_t* data = host.getMemPtr<uint32_t>();
    for (uint64_t i = 0; i <= batch; ++i) data[i] = static_cast<uint32_t>(host_offsets[i]);
    Tensor device(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()),
                  TensorDescriptor(DataType::UINT32, {batch + 1}));
    device.copyFromAsync(host, stream);
    stream.synchronize();
    RowPartitionRuntime(device, RowPartitionDescriptor(batch, batch * max_row, DataType::UINT32, max_row))
        .setHostOffsets(host_offsets);
    return device;
}

struct Output {
    FILE* csv = nullptr;
    void row(const std::string& line) {
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
        if (csv != nullptr) {
            std::fprintf(csv, "%s\n", line.c_str());
            std::fflush(csv);
        }
    }
};

std::string format(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string format(const char* fmt, ...) {
    char buffer[4096];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    return buffer;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> paths = {"direct", "direct_dense"};
    std::vector<std::string> modes = {"fwd", "bwd"};
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::vector<std::string> epilogues = {"bias_relu"};
    std::vector<std::string> length_mixes = {"full", "uniform", "skewed", "short"};
    std::vector<std::string> only_cases;
    std::vector<std::string> tap_forms = {"rule"};
    std::vector<std::string> neighbor_forms = {"rule"};
    // 0: the rule (the ragged backward's DirectConv1d::preferredMaxPacketElements; 8 elsewhere).
    std::vector<uint32_t> max_packets = {0};
    // 0: the rule (DirectConv1d::preferredValuesPerStep).
    std::vector<uint32_t> steps = {0};
    std::vector<uint32_t> min_lanes = {0};
    std::vector<double> grid_multiples = {1.0};
    // --blocks-per-sm=tune: the cap DirectConv1d's tuneBlocksPerSm picks by timing (a row only where it picks one).
    constexpr uint32_t kTuneCap = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> sm_caps = {0};
    std::string csv_path;
    // --no-arena: ragged_mix stamps its equations without a plan-temporary scope, so the tap planes and their gradient
    // are tensors of their own.
    bool no_arena = false;
    // --csv-append: rows are added to the CSV file (a run a process, one file). --trial and --rows: ragged_group_trigger's.
    bool csv_append = false;
    std::string trial = "blocks_blocks";
    uint64_t trial_rows = 16;
    // --contest-slack=A,B,C,D: elements allocated after each operand of a strided-batched selection contest;
    // --contest-sync: every contest launch waited for and recorded, so a fault's row names its kernel
    // (CublasMatrixMultiply::contestDiagnosticsForTests).
    std::vector<uint64_t> contest_slack;
    bool contest_sync = false;
    // ragged_group_guard: the readable bytes between an operand's end and unmapped memory.
    uint64_t guard_bytes = 0;
    std::string guard_form;  // fwd, dx or dw; empty: all three
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--paths=", 0) == 0) {
            paths = splitList(arg.substr(8));
        } else if (arg.rfind("--modes=", 0) == 0) {
            modes = splitList(arg.substr(8));
        } else if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(arg.substr(9));
        } else if (arg.rfind("--epilogues=", 0) == 0) {
            epilogues = splitList(arg.substr(12));
        } else if (arg.rfind("--lengths=", 0) == 0) {
            length_mixes = splitList(arg.substr(10));
        } else if (arg.rfind("--case=", 0) == 0) {
            only_cases = splitList(arg.substr(7));
        } else if (arg.rfind("--taps=", 0) == 0) {
            tap_forms = splitList(arg.substr(7));
        } else if (arg.rfind("--neighbors=", 0) == 0) {
            neighbor_forms = splitList(arg.substr(12));
        } else if (arg.rfind("--max-packet=", 0) == 0) {
            max_packets.clear();
            for (const std::string& item : splitList(arg.substr(13)))
                max_packets.push_back(item == "rule" ? 0U : static_cast<uint32_t>(std::stoul(item)));
        } else if (arg.rfind("--steps=", 0) == 0) {
            steps.clear();
            for (const std::string& item : splitList(arg.substr(8)))
                steps.push_back(item == "rule" ? 0U : static_cast<uint32_t>(std::stoul(item)));
        } else if (arg.rfind("--min-lane=", 0) == 0) {
            min_lanes.clear();
            for (const std::string& item : splitList(arg.substr(11))) min_lanes.push_back(static_cast<uint32_t>(std::stoul(item)));
        } else if (arg.rfind("--grid-multiple=", 0) == 0) {
            grid_multiples.clear();
            for (const std::string& item : splitList(arg.substr(16))) grid_multiples.push_back(std::stod(item));
        } else if (arg.rfind("--blocks-per-sm=", 0) == 0) {
            sm_caps.clear();
            for (const std::string& item : splitList(arg.substr(16)))
                sm_caps.push_back(item == "tune" ? kTuneCap : static_cast<uint32_t>(std::stoul(item)));
        } else if (arg == "--no-arena") {
            no_arena = true;
        } else if (arg == "--csv-append") {
            csv_append = true;
        } else if (arg.rfind("--trial=", 0) == 0) {
            trial = arg.substr(8);
        } else if (arg.rfind("--rows=", 0) == 0) {
            trial_rows = std::stoull(arg.substr(7));
        } else if (arg.rfind("--guard-bytes=", 0) == 0) {
            guard_bytes = std::stoull(arg.substr(14));
        } else if (arg.rfind("--form=", 0) == 0) {
            guard_form = arg.substr(7);
        } else if (arg.rfind("--contest-slack=", 0) == 0) {
            for (const std::string& item : splitList(arg.substr(16))) contest_slack.push_back(std::stoull(item));
            if (contest_slack.size() != 4) {
                std::fprintf(stderr, "--contest-slack takes four element counts: A,B,C,D\n");
                return 2;
            }
        } else if (arg == "--contest-sync") {
            contest_sync = true;
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = arg.substr(6);
        } else {
            std::fprintf(stderr,
                         "usage: %s [--paths=direct,direct_dense[,layer,dense,ragged,ragged_gemm,ragged_group_gemm,ragged_group_blocks,ragged_group_buckets,ragged_group_trigger,ragged_group_guard,ragged_fold,ragged_unfold,ragged_filter,ragged_mix]] [--dtypes=bf16,fp16,fp32] [--epilogues=bias_relu[,none,bias_gelu]] "
                         "[--lengths=full,uniform,skewed,short] [--case=NAME[,NAME...]] [--taps=rule[,gather,window]] "
                         "[--neighbors=rule[,recompute,shared]] "
                         "[--max-packet=rule[,N...]] [--steps=rule[,N...]] [--min-lane=0[,N...]] [--grid-multiple=1[,X...]] "
                         "[--blocks-per-sm=0[,N...|,tune]] "
                         "[--modes=fwd,bwd] [--no-arena] "
                         "[--csv=FILE]\n",
                         argv[0]);
            return 2;
        }
    }
    {
        CublasMatrixMultiply::ContestDiagnostics& diagnostics = CublasMatrixMultiply::contestDiagnosticsForTests();
        for (size_t i = 0; i < contest_slack.size(); ++i) diagnostics.slackElements[i] = contest_slack[i];
        diagnostics.synchronous = contest_sync;
    }
    // What a row of a faulted run adds: the diagnostics in force and, with --contest-sync, the contest launch it was in.
    const auto contestNote = [&]() {
        std::string note;
        if (!contest_slack.empty()) {
            note += " | contest slack " + std::to_string(contest_slack[0]) + " " + std::to_string(contest_slack[1]) + " " +
                    std::to_string(contest_slack[2]) + " " + std::to_string(contest_slack[3]);
        }
        if (contest_sync) note += " | contest sync; last launch: " + CublasMatrixMultiply::contestDiagnosticsForTests().lastLaunch;
        for (char& ch : note) {
            if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
        }
        return note;
    };
    std::vector<DataType> dtypes;
    for (const std::string& name : dtype_names) {
        const std::optional<DataType> dtype = dtypeOf(name);
        if (!dtype.has_value()) {
            std::fprintf(stderr, "unknown dtype %s\n", name.c_str());
            return 2;
        }
        dtypes.push_back(*dtype);
    }
    for (const std::string& mode : modes) {
        if (mode != "fwd" && mode != "bwd") {
            std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
            return 2;
        }
    }
    for (const std::string& epilogue : epilogues) {
        if (epilogue != "none" && epilogue != "bias_relu" && epilogue != "bias_gelu") {
            std::fprintf(stderr, "unknown epilogue %s\n", epilogue.c_str());
            return 2;
        }
    }
    for (const std::string& form : tap_forms) {
        if (form != "rule" && form != "gather" && form != "window") {
            std::fprintf(stderr, "unknown tap form %s\n", form.c_str());
            return 2;
        }
    }

    Output out;
    if (!csv_path.empty()) {
        out.csv = std::fopen(csv_path.c_str(), csv_append ? "a" : "w");
        if (out.csv == nullptr) {
            std::fprintf(stderr, "cannot open %s\n", csv_path.c_str());
            return 2;
        }
    }

    const int gpu = 0;
    Stream stream(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);

    // Dense NCW: an audio front end (Whisper-like, 80 -> 512 then a stride-2 layer), a depthwise causal short conv,
    // channel-mixing causal convolutions (TCN-like, dilated), and a grouped one.
    const std::vector<DenseCase> dense_cases = {
        {"audio_c80_c512_r3_same", 8, 80, 3000, 512, 3, 1, 1, 1, Padding::SAME},
        {"audio_c512_r3_s2_same", 8, 512, 3000, 512, 3, 2, 1, 1, Padding::SAME},
        {"dw_c1024_r4_causal", 16, 1024, 2048, 1024, 4, 1, 1, 1024, Padding::CAUSAL},
        {"dw_c4096_r4_causal", 8, 4096, 2048, 4096, 4, 1, 1, 4096, Padding::CAUSAL},
        {"mix_c256_r3_d1_causal", 32, 256, 1024, 256, 3, 1, 1, 1, Padding::CAUSAL},
        {"mix_c256_r3_d28_causal", 32, 256, 1024, 256, 3, 1, 28, 1, Padding::CAUSAL},
        {"mix_c1024_r3_causal", 16, 1024, 1024, 1024, 3, 1, 1, 1, Padding::CAUSAL},
        {"grp_c512_g8_r3_causal", 16, 512, 1024, 512, 3, 1, 1, 8, Padding::CAUSAL},
        // Small groups, the shapes of the direct path's dg_ cases: 2 in 2 out, 4 in 4 out at 3 and 7 taps (the layer's
        // rule sends these to the direct kernels), then 8, 16 and 32 a group (the library's rate there is what would
        // move the rule's channel limit).
        {"grp_c1024_g512_r3_same", 16, 1024, 2048, 1024, 3, 1, 1, 512, Padding::SAME},
        {"grp_c1024_g256_r3_same", 16, 1024, 2048, 1024, 3, 1, 1, 256, Padding::SAME},
        {"grp_c1024_g256_r7_same", 16, 1024, 2048, 1024, 7, 1, 1, 256, Padding::SAME},
        {"grp_c1024_g128_r3_same", 16, 1024, 2048, 1024, 3, 1, 1, 128, Padding::SAME},
        {"grp_c1024_g64_r3_same", 16, 1024, 2048, 1024, 3, 1, 1, 64, Padding::SAME},
        {"grp_c1024_g32_r3_same", 16, 1024, 2048, 1024, 3, 1, 1, 32, Padding::SAME},
    };
    // Ragged: B rows of up to M values. The same convolutions as the dense causal cases.
    const std::vector<RaggedCase> ragged_cases = {
        {"dw_c1024_r4", 16, 2048, 1024, 1024, 4, 1, 1024},
        {"dw_c4096_r4", 8, 2048, 4096, 4096, 4, 1, 4096},
        {"mix_c256_r3_d1", 32, 1024, 256, 256, 3, 1, 1},
        {"mix_c256_r3_d28", 32, 1024, 256, 256, 3, 28, 1},
        {"mix_c1024_r3", 16, 1024, 1024, 1024, 3, 1, 1},
        {"grp_c512_g8_r3", 16, 1024, 512, 512, 3, 1, 8},
        // More group counts for the grouped GEMM's comparison: 256, 16 and 4 channels a group (grp_c512_g8_r3 is 64).
        {"grp_c512_g2_r3", 16, 1024, 512, 512, 3, 1, 2},
        {"grp_c512_g32_r3", 16, 1024, 512, 512, 3, 1, 32},
        {"grp_c512_g128_r3", 16, 1024, 512, 512, 3, 1, 128},
        // An odd group width (15 channels a group): the grouped fold and unfold then go one channel a packet.
        {"grp_c480_g32_r3", 16, 1024, 480, 480, 3, 1, 32},
        // Wider matrices and more taps, for the guard probe of the grouped GEMM (does its row minimum hold there?).
        {"grp_c1024_g2_r3", 4, 1024, 1024, 1024, 3, 1, 2},
        {"grp_c2048_g8_r3", 4, 1024, 2048, 2048, 3, 1, 8},
        {"grp_c512_g8_r7", 16, 1024, 512, 512, 7, 1, 8},
        {"small_c64_r3", 8, 128, 64, 64, 3, 1, 1},
    };

    std::printf("# thor_conv1d_benchmark: %s, L2 %.0f MiB\n", properties.name, l2_bytes / 1048576.0);
    std::vector<std::string> summary;

    // Launch tunings to time: every grid multiple, uncapped and at every cap asked for.
    struct Tuning {
        double grid_multiple;
        uint32_t sm_cap;  // resident blocks per SM at most; 0: no cap
    };
    std::vector<Tuning> tunings;
    for (double grid_multiple : grid_multiples) {
        for (uint32_t sm_cap : sm_caps) tunings.push_back(Tuning{grid_multiple, sm_cap});
    }
    // Sets the cap asked for, or the one timing `run` picks. False where that repeats the uncapped kernel.
    const auto applyCap = [&](auto& conv, uint32_t sm_cap, const std::function<void()>& run) {
        if (sm_cap == kTuneCap) return conv.tuneBlocksPerSm(run, stream).blocks_per_sm != 0;
        conv.setMaxBlocksPerSm(sm_cap);
        return sm_cap == 0 || conv.blocksPerSm() != conv.naturalBlocksPerSm();
    };

    if (contains(paths, "direct")) {
        // Depthwise convolutions on packed ragged values: the Mamba-style short causal one at two widths, with 5, 7
        // and 8 taps, with same padding, dilated, channel counts that are not powers of two (at 4 and 8 taps), a
        // Conformer-style long kernel, a small one for host time and a large one (1 GiB of FP32 input).
        struct DirectCase {
            std::string name;
            uint64_t batch, max_row, channels;
            uint32_t r, dilation;
            bool same_padding;
        };
        const std::vector<DirectCase> direct_cases = {
            {"dw_c1024_r4", 16, 2048, 1024, 4, 1, false},      {"dw_c4096_r4", 8, 2048, 4096, 4, 1, false},
            {"dw_c256_r3", 32, 1024, 256, 3, 1, false},        {"dw_c256_r3_d28", 32, 1024, 256, 3, 28, false},
            {"dw_c1024_r8", 16, 2048, 1024, 8, 1, false},      {"dw_c1024_r4_same", 16, 2048, 1024, 4, 1, true},
            {"dw_c1024_r5", 16, 2048, 1024, 5, 1, false},      {"dw_c1024_r7", 16, 2048, 1024, 7, 1, true},
            {"dw_c1000_r4", 16, 2048, 1000, 4, 1, false},      {"dw_c1022_r4", 16, 2048, 1022, 4, 1, false},
            {"dw_c1000_r8", 16, 2048, 1000, 8, 1, false},      {"dw_c512_r31_same", 32, 1024, 512, 31, 1, true},
            {"dw_c64_r3_small", 8, 128, 64, 3, 1, false},      {"dw_c1024_r4_large", 64, 4096, 1024, 4, 1, false},
        };
        out.row("path,case,dtype,mode,epilogue,lengths,n,c,r,dilation,padding,taps,active,packet,step,lane_values,blocks,us,tbps,copy_us,"
                "copy_tbps,host_us,compile_ms,instances,resident,blocks_per_sm,regs,scratch_mib,launches");
        for (const DirectCase& c : direct_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                Tensor filter = randomTensor(dtype, {c.channels, 1, c.r}, stream);
                Tensor bias = randomTensor(dtype, {c.channels}, stream);
                for (const std::string& epilogue : epilogues) {
                    // One kernel per tap form, packet cap and values per pass (settings that repeat a kernel are skipped).
                    struct Variant {
                        std::string taps;
                        uint32_t step;
                        std::unique_ptr<RaggedDirectConv1dForward> conv;
                    };
                    std::vector<Variant> variants;
                    std::vector<std::tuple<std::string, uint32_t, uint32_t>> built;
                    for (const std::string& form : tap_forms) {
                        for (uint32_t max_packet : max_packets) {
                          for (uint32_t step : steps) {
                            DirectConv1d::RaggedForwardSpec spec;
                            spec.input_dtype = spec.filter_dtype = spec.output_dtype = dtype;
                            spec.channels = c.channels;
                            spec.kernel_width = c.r;
                            spec.dilation = c.dilation;
                            spec.pre_padding = c.dilation * (c.r - 1) / (c.same_padding ? 2 : 1);
                            spec.epilogue =
                                kernelEpilogue(epilogue, dtype);
                            spec.max_packet_elements = max_packet == 0 ? 8 : max_packet;
                            spec.taps = form == "rule"     ? DirectConv1d::preferredTaps(spec)
                                        : form == "window" ? DirectConv1d::Taps::WINDOW
                                                           : DirectConv1d::Taps::GATHER;
                            if (spec.taps == DirectConv1d::Taps::WINDOW && !DirectConv1d::windowTapsApply(spec)) continue;
                            // Gather taps take one value per pass.
                            spec.values_per_step = spec.taps != DirectConv1d::Taps::WINDOW ? 1
                                                   : step == 0                             ? DirectConv1d::preferredValuesPerStep(spec)
                                                                                           : step;
                            const std::string taps = spec.taps == DirectConv1d::Taps::WINDOW ? "window" : "gather";
                            const std::tuple<std::string, uint32_t, uint32_t> key{taps, DirectConv1d::packetElements(spec),
                                                                                  spec.values_per_step};
                            if (std::find(built.begin(), built.end(), key) != built.end()) continue;
                            built.push_back(key);
                            variants.push_back(Variant{taps, spec.values_per_step, std::make_unique<RaggedDirectConv1dForward>(spec, gpu)});
                          }
                        }
                    }
                    const std::vector<Tensor> operands = epilogue != "none" ? std::vector<Tensor>{bias} : std::vector<Tensor>{};

                    for (const std::string& mix : length_mixes) {
                        const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1814);
                        std::vector<uint64_t> host_offsets(c.batch + 1, 0);
                        for (uint64_t b = 0; b < c.batch; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                        const uint64_t active = host_offsets.back();
                        Tensor offsets = raggedOffsets(host_offsets, c.max_row, stream);

                        // The tensors hold exactly the active values: the kernel never touches more.
                        const uint64_t value_bytes = active * c.channels * eb;
                        const uint64_t bytes = 2 * value_bytes + c.channels * c.r * eb;
                        struct Pair {
                            Tensor x, y;
                        };
                        std::vector<Pair> pairs;
                        for (size_t i = 0; i < instancesFor(bytes, l2_bytes); ++i) {
                            pairs.push_back(Pair{randomTensor(dtype, {active, c.channels}, stream),
                                                 randomTensor(dtype, {active, c.channels}, stream)});
                        }
                        stream.synchronize();

                        size_t next = 0;
                        const auto copy = [&]() {
                            Pair& pair = pairs[next++ % pairs.size()];
                            cudaMemcpyAsync(pair.y.getMemPtr<void>(), pair.x.getMemPtr<void>(), value_bytes, cudaMemcpyDeviceToDevice,
                                            stream.getStream());
                        };
                        const double copy_us = medianMicroseconds(copy, stream);
                        const double copy_tbps = 2.0 * static_cast<double>(value_bytes) / (copy_us * 1e6);

                        for (Variant& variant : variants) {
                            if (!contains(modes, "fwd")) break;
                            RaggedDirectConv1dForward& conv = *variant.conv;
                            for (uint32_t min_lane : min_lanes) {
                                for (const Tuning& tuning : tunings) {
                                    const double grid_multiple = tuning.grid_multiple;
                                    conv.setMinValuesPerLane(min_lane);
                                    conv.setResidentGridMultiple(grid_multiple);
                                    const auto run = [&]() {
                                        Pair& pair = pairs[next++ % pairs.size()];
                                        conv.run(pair.x, offsets, filter, operands, pair.y, active, c.batch, stream);
                                    };
                                    if (!applyCap(conv, tuning.sm_cap, run)) continue;
                                    const RaggedDirectConv1dForward::Launch launch = conv.launchFor(active);
                                    const double us = medianMicroseconds(run, stream);
                                    const double host_us = hostMicroseconds(run, stream);
                                    const double tbps = static_cast<double>(bytes) / (us * 1e6);
                                    out.row(format(
                                        "direct,%s,%s,fwd,%s,%s,%lu,%lu,%u,%u,%s,%s,%lu,%u,%u,%u,%u,%.2f,%.3f,%.2f,%.3f,%.1f,%.1f,%zu,%lu,%u,%u,0.000,1",
                                        c.name.c_str(), dtypeName(dtype), epilogue.c_str(), mix.c_str(), c.batch, c.channels, c.r,
                                        c.dilation, c.same_padding ? "same" : "causal", variant.taps.c_str(), active,
                                        conv.packetElements(), variant.step, launch.values_per_lane, launch.grid_blocks, us, tbps, copy_us,
                                        copy_tbps, host_us, conv.compileMilliseconds(), pairs.size(), conv.residentBlocks(),
                                        conv.blocksPerSm(), conv.registersPerThread()));
                                    summary.push_back(format(
                                        "direct %-18s %s %-9s %-7s %-6s p%u s%u r%u: %9.2f us, %6.3f TB/s (copy %8.2f us, %6.3f TB/s), lanes of "
                                        "%u, %u blocks, host %.1f us",
                                        c.name.c_str(), dtypeName(dtype), epilogue.c_str(), mix.c_str(), variant.taps.c_str(),
                                        conv.packetElements(), variant.step, conv.registersPerThread(), us, tbps, copy_us, copy_tbps,
                                        launch.values_per_lane, launch.grid_blocks, host_us));
                                }
                            }
                        }
                        if (!contains(modes, "bwd")) continue;

                        // Backward: dY is the pair's y; dX gets tensors of its own. "rule" is the form
                        // DirectConv1d::preferredTaps picks for the backward: window wherever it applies.
                        std::vector<Tensor> dxs;
                        for (size_t i = 0; i < pairs.size(); ++i) dxs.push_back(randomTensor(dtype, {active, c.channels}, stream));
                        Tensor dw = randomTensor(DataType::FP32, {c.channels, 1, c.r}, stream);
                        Tensor dbias = randomTensor(DataType::FP32, {c.channels}, stream);
                        DirectConv1d::RaggedForwardSpec forward_spec;
                        forward_spec.input_dtype = forward_spec.filter_dtype = forward_spec.output_dtype = dtype;
                        forward_spec.channels = c.channels;
                        forward_spec.kernel_width = c.r;
                        forward_spec.dilation = c.dilation;
                        forward_spec.pre_padding = c.dilation * (c.r - 1) / (c.same_padding ? 2 : 1);
                        forward_spec.epilogue =
                            kernelEpilogue(epilogue, dtype);
                        const bool window_applies = DirectConv1d::windowTapsApply(forward_spec);
                        std::vector<DirectConv1d::Taps> backward_forms;
                        const auto addForm = [&](DirectConv1d::Taps taps) {
                            if (taps == DirectConv1d::Taps::WINDOW && !window_applies) return;
                            if (std::find(backward_forms.begin(), backward_forms.end(), taps) == backward_forms.end()) backward_forms.push_back(taps);
                        };
                        for (const std::string& form : tap_forms) {
                            if (form == "rule") {
                                DirectConv1d::RaggedBackwardSpec probe;
                                probe.forward = forward_spec;
                                addForm(DirectConv1d::preferredTaps(probe));
                            } else {
                                addForm(form == "window" ? DirectConv1d::Taps::WINDOW : DirectConv1d::Taps::GATHER);
                            }
                        }
                        struct BackwardMode {
                            const char* name;
                            bool dx, dw;
                        };
                        // A lane recomputes the outputs its dX needs from the lanes beside it, so --min-lane matters here.
                        std::vector<std::pair<uint32_t, uint32_t>> backward_tunings;
                        for (uint32_t min_lane : min_lanes) {
                            for (uint32_t sm_cap : sm_caps) backward_tunings.emplace_back(min_lane, sm_cap);
                        }
                        for (DirectConv1d::Taps taps : backward_forms) {
                            const char* taps_name = taps == DirectConv1d::Taps::WINDOW ? "window" : "gather";
                            // Every mode at every packet size --max-packet gives (a strand's sums, and with them scratch, grow
                            // with its packet; "rule" is the mode's own preferredMaxPacketElements), and with window taps at
                            // every --steps count of outputs per pass.
                            struct BackwardVariant {
                                BackwardMode mode;
                                uint32_t max_packet;
                                uint32_t step;
                            };
                            std::vector<BackwardVariant> backward_variants;
                            for (const BackwardMode& mode : {BackwardMode{"bwd", true, true}, BackwardMode{"bwd_nodx", false, true},
                                                             BackwardMode{"bwd_nodw", true, false}}) {
                                std::vector<uint32_t> packets_timed;
                                for (uint32_t max_packet : max_packets) {
                                    DirectConv1d::RaggedBackwardSpec probe;
                                    probe.forward = forward_spec;
                                    probe.forward.taps = taps;
                                    probe.input_gradient = mode.dx;
                                    probe.filter_gradient = mode.dw;
                                    if (max_packet == 0) max_packet = DirectConv1d::preferredMaxPacketElements(probe);
                                    probe.forward.max_packet_elements = max_packet;
                                    const uint32_t packet = DirectConv1d::packetElements(probe.forward);
                                    if (std::find(packets_timed.begin(), packets_timed.end(), packet) != packets_timed.end()) continue;
                                    packets_timed.push_back(packet);
                                    std::vector<uint32_t> steps_timed;
                                    for (uint32_t step : steps) {
                                        if (step == 0) step = DirectConv1d::preferredValuesPerStep(probe);
                                        if (taps != DirectConv1d::Taps::WINDOW) step = 1;
                                        if (std::find(steps_timed.begin(), steps_timed.end(), step) != steps_timed.end()) continue;
                                        steps_timed.push_back(step);
                                        backward_variants.push_back(BackwardVariant{mode, max_packet, step});
                                    }
                                }
                            }
                            for (const BackwardVariant& variant : backward_variants) {
                                const BackwardMode& mode = variant.mode;
                                DirectConv1d::RaggedBackwardSpec backward_spec;
                                backward_spec.forward = forward_spec;
                                backward_spec.forward.taps = taps;
                                backward_spec.forward.max_packet_elements = variant.max_packet;
                                backward_spec.forward.values_per_step = variant.step;
                                backward_spec.input_gradient = mode.dx;
                                backward_spec.filter_gradient = mode.dw;
                                RaggedDirectConv1dBackward backward(backward_spec, gpu);
                                for (const auto& [min_lane, sm_cap] : backward_tunings) {
                                    backward.setMinValuesPerLane(min_lane);
                                    // Scratch for the uncapped launch: no cap needs more.
                                    backward.setMaxBlocksPerSm(0);
                                    Tensor scratch = randomTensor(DataType::FP32, {std::max<uint64_t>(backward.scratchElements(active), 1)}, stream);
                                    stream.synchronize();
                                    const auto run = [&]() {
                                        const size_t i = next++ % pairs.size();
                                        backward.run(pairs[i].x, pairs[i].y, offsets, filter, operands, dxs[i], dw, dbias, scratch, active, c.batch,
                                                     stream);
                                    };
                                    if (!applyCap(backward, sm_cap, run)) continue;
                                    const RaggedDirectConv1dBackward::Launch launch = backward.launchFor(active);
                                    const double scratch_bytes = 4.0 * static_cast<double>(backward.scratchElements(active));
                                    const double backward_bytes = static_cast<double>(value_bytes) * (mode.dx ? 3.0 : 2.0);
                                    const int launches = backward.needsFinish(active) ? 2 : 1;
                                    const auto report = [&](const char* name, double us, double host_us, double bytes_moved) {
                                        const double tbps = bytes_moved / (us * 1e6);
                                        out.row(format(
                                            "direct,%s,%s,%s,%s,%s,%lu,%lu,%u,%u,%s,%s,%lu,%u,%u,%u,%u,%.2f,%.3f,%.2f,%.3f,%.1f,%.1f,%zu,%lu,%u,%u,%.3f,%d",
                                            c.name.c_str(), dtypeName(dtype), name, epilogue.c_str(), mix.c_str(), c.batch, c.channels, c.r,
                                            c.dilation, c.same_padding ? "same" : "causal", taps_name, active, backward.packetElements(),
                                            variant.step, launch.values_per_lane, launch.grid_blocks, us, tbps, copy_us, copy_tbps, host_us,
                                            backward.compileMilliseconds(), pairs.size(), backward.residentBlocks(), backward.blocksPerSm(),
                                            backward.registersPerThread(), scratch_bytes / (1024.0 * 1024.0), launches));
                                        summary.push_back(format(
                                            "direct %-18s %s %-9s %-7s %-9s %-6s p%u s%u r%u: %9.2f us, %6.3f TB/s (copy %8.2f us, %6.3f TB/s), lanes of "
                                            "%u, %u blocks, %d launch%s, scratch %.1f KiB, host %.1f us",
                                            c.name.c_str(), dtypeName(dtype), epilogue.c_str(), mix.c_str(), name, taps_name,
                                            backward.packetElements(), variant.step, backward.registersPerThread(), us, tbps, copy_us, copy_tbps,
                                            launch.values_per_lane, launch.grid_blocks,
                                            launches, launches == 1 ? "" : "es", scratch_bytes / 1024.0, host_us));
                                    };
                                    report(mode.name, medianMicroseconds(run, stream), hostMicroseconds(run, stream), backward_bytes);
                                    if (mode.dx && mode.dw && backward.needsFinish(active)) {
                                        // The second launch alone, on the scratch the last run left.
                                        const auto finish = [&]() { backward.finish(scratch, dw, dbias, active, stream); };
                                        report("bwd_finish", medianMicroseconds(finish, stream), hostMicroseconds(finish, stream), scratch_bytes);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (contains(paths, "direct_dense")) {
        // Depthwise convolutions on dense [N, C, W]: the ragged cases' shapes with every row full, a strided audio-style
        // one (packets of 4: 3000 -> 1500), a width that is odd (one position per thread), and a small one. Then
        // grouped ones, 2 to 64 channels per group in and out, a depth multiplier and a channel reduction (their
        // backward up to 8 channels a group).
        struct DenseDirectCase {
            std::string name;
            uint64_t batch, channels, width;
            uint32_t r, stride, dilation;
            Padding padding;
            uint64_t cg = 1, m = 1;
        };
        const std::vector<DenseDirectCase> dense_direct_cases = {
            {"dn_c1024_w2048_r4", 16, 1024, 2048, 4, 1, 1, Padding::CAUSAL},
            {"dn_c1024_w2048_r4_same", 16, 1024, 2048, 4, 1, 1, Padding::SAME},
            {"dn_c4096_w2048_r4", 8, 4096, 2048, 4, 1, 1, Padding::CAUSAL},
            {"dn_c256_w1024_r3_d28", 32, 256, 1024, 3, 1, 28, Padding::CAUSAL},
            {"dn_c1024_w2048_r8", 16, 1024, 2048, 8, 1, 1, Padding::CAUSAL},
            {"dn_c512_w1024_r31_same", 32, 512, 1024, 31, 1, 1, Padding::SAME},
            {"dn_c512_w3000_r3_s2_same", 8, 512, 3000, 3, 2, 1, Padding::SAME},
            {"dn_c1024_w2048_r5_valid", 16, 1024, 2048, 5, 1, 1, Padding::VALID},
            {"dn_c1024_w2047_r4", 16, 1024, 2047, 4, 1, 1, Padding::CAUSAL},
            {"dn_c1024_w2048_r4_n1", 1, 1024, 2048, 4, 1, 1, Padding::CAUSAL},
            {"dn_c64_w128_r3_small", 8, 64, 128, 3, 1, 1, Padding::CAUSAL},
            {"dn_c1024_w4096_r4_large", 64, 1024, 4096, 4, 1, 1, Padding::CAUSAL},
            {"dg_c1024_cg2_r3", 16, 1024, 2048, 3, 1, 1, Padding::SAME, 2, 2},
            {"dg_c1024_cg4_r3", 16, 1024, 2048, 3, 1, 1, Padding::SAME, 4, 4},
            {"dg_c1024_cg8_r3", 16, 1024, 2048, 3, 1, 1, Padding::SAME, 8, 8},
            {"dg_c1024_cg16_r3", 16, 1024, 2048, 3, 1, 1, Padding::SAME, 16, 16},
            {"dg_c1024_cg32_r3", 16, 1024, 2048, 3, 1, 1, Padding::SAME, 32, 32},
            {"dg_c1024_cg64_r3", 16, 1024, 2048, 3, 1, 1, Padding::SAME, 64, 64},
            {"dg_c1024_cg4_r7", 16, 1024, 2048, 7, 1, 1, Padding::SAME, 4, 4},
            {"dg_c1024_cg16_r7", 16, 1024, 2048, 7, 1, 1, Padding::SAME, 16, 16},
            {"dg_c1024_cg1_m2_r4", 16, 1024, 2048, 4, 1, 1, Padding::CAUSAL, 1, 2},
            {"dg_c256_cg4_m1_r3", 16, 256, 2048, 3, 1, 1, Padding::SAME, 4, 1},
        };
        out.row("path,case,dtype,mode,epilogue,n,c_in,c,cg,m,w,w_out,r,stride,dilation,padding,packet,in_packets,lane_rows,blocks,us,"
                "tbps,tflops,copy_us,copy_tbps,host_us,compile_ms,instances,scratch_mib,neighbors,threads,launches,resident,blocks_per_sm");
        for (const DenseDirectCase& c : dense_direct_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            const ConvolutionSpatial1d spatial = spatialFor(c.padding, c.width, c.r, static_cast<int32_t>(c.stride),
                                                            static_cast<int32_t>(c.dilation));
            const uint64_t w_out = spatial.outputWidth(c.width, c.r);
            const char* padding = c.padding == Padding::CAUSAL ? "causal" : c.padding == Padding::SAME ? "same" : "valid";
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const uint64_t c_in = c.channels / c.m * c.cg;
                Tensor filter = randomTensor(dtype, {c.channels, c.cg, c.r}, stream);
                Tensor bias = randomTensor(dtype, {c.channels}, stream);
                const uint64_t in_bytes = c.batch * c_in * c.width * eb;
                const uint64_t out_bytes = c.batch * c.channels * w_out * eb;
                const uint64_t bytes = in_bytes + out_bytes + c.channels * c.cg * c.r * eb;
                const double flops = 2.0 * static_cast<double>(c.batch * c.channels * w_out) * static_cast<double>(c.cg * c.r);
                struct Pair {
                    Tensor x, y;
                };
                std::vector<Pair> pairs;
                for (size_t i = 0; i < instancesFor(bytes, l2_bytes); ++i) {
                    pairs.push_back(Pair{randomTensor(dtype, {c.batch, c_in, c.width}, stream),
                                         randomTensor(dtype, {c.batch, c.channels, w_out}, stream)});
                }
                stream.synchronize();
                size_t next = 0;
                const auto copy = [&]() {
                    Pair& pair = pairs[next++ % pairs.size()];
                    cudaMemcpyAsync(pair.y.getMemPtr<void>(), pair.x.getMemPtr<void>(), std::min(in_bytes, out_bytes),
                                    cudaMemcpyDeviceToDevice, stream.getStream());
                };
                const double copy_us = medianMicroseconds(copy, stream);
                const double copy_tbps = 2.0 * static_cast<double>(std::min(in_bytes, out_bytes)) / (copy_us * 1e6);

                for (const std::string& epilogue : epilogues) {
                    std::vector<uint32_t> packets_built;
                    for (uint32_t max_packet : max_packets) {
                        DirectConv1d::DenseForwardSpec spec;
                        spec.input_dtype = spec.filter_dtype = spec.output_dtype = dtype;
                        spec.channels = c.channels;
                        spec.channels_per_group = c.cg;
                        spec.outputs_per_group = c.m;
                        spec.input_width = c.width;
                        spec.output_width = w_out;
                        spec.kernel_width = c.r;
                        spec.stride = c.stride;
                        spec.dilation = c.dilation;
                        spec.pre_padding = static_cast<uint32_t>(spatial.pre_padding);
                        spec.epilogue = kernelEpilogue(epilogue, dtype);
                        spec.max_packet_elements = max_packet == 0 ? 8 : max_packet;
                        const uint32_t packet = DirectConv1d::packetElements(spec);
                        if (std::find(packets_built.begin(), packets_built.end(), packet) != packets_built.end()) continue;
                        packets_built.push_back(packet);
                        DenseDirectConv1dForward conv(spec, gpu);
                        const std::vector<Tensor> operands = epilogue != "none" ? std::vector<Tensor>{bias} : std::vector<Tensor>{};
                        for (uint32_t min_lane : min_lanes) {
                            if (!contains(modes, "fwd")) break;
                            for (const Tuning& tuning : tunings) {
                                const double grid_multiple = tuning.grid_multiple;
                                conv.setMinValuesPerLane(min_lane);
                                conv.setResidentGridMultiple(grid_multiple);
                                const auto run = [&]() {
                                    Pair& pair = pairs[next++ % pairs.size()];
                                    conv.run(pair.x, filter, operands, pair.y, c.batch, stream);
                                };
                                if (!applyCap(conv, tuning.sm_cap, run)) continue;
                                const DenseDirectConv1dForward::Launch launch = conv.launchFor(c.batch);
                                const double us = medianMicroseconds(run, stream);
                                const double host_us = hostMicroseconds(run, stream);
                                const double tbps = static_cast<double>(bytes) / (us * 1e6);
                                out.row(format(
                                    "direct_dense,%s,%s,fwd,%s,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%u,%u,%s,%u,%u,%u,%u,%.2f,%.3f,%.1f,%.2f,%.3f,%.1f,"
                                    "%.1f,%zu,0.0,-,256,1,%lu,%u",
                                    c.name.c_str(), dtypeName(dtype), epilogue.c_str(), c.batch, c_in, c.channels, c.cg, c.m, c.width,
                                    w_out, c.r, c.stride, c.dilation, padding, conv.packetElements(), conv.inputPackets(),
                                    launch.values_per_lane, launch.grid_blocks, us, tbps, flops / (us * 1e6), copy_us, copy_tbps, host_us,
                                    conv.compileMilliseconds(), pairs.size(), conv.residentBlocks(), conv.blocksPerSm()));
                                summary.push_back(format(
                                    "direct_dense %-24s %s %-9s p%u: %9.2f us, %6.3f TB/s, %6.1f TFLOP/s (copy %8.2f us, %6.3f TB/s), %u "
                                    "batch items a lane, %u blocks, host %.1f us",
                                    c.name.c_str(), dtypeName(dtype), epilogue.c_str(), conv.packetElements(), us, tbps,
                                    flops / (us * 1e6), copy_us, copy_tbps, launch.values_per_lane, launch.grid_blocks, host_us));
                            }
                        }
                        // Backward: depthwise, and groups of up to 8 channels in and out (the forward runs below the
                        // gate from 8, and a strand's cg * R + 1 partial sums and (cg + m) * R taps outgrow its registers).
                        if (!contains(modes, "bwd") || c.cg > 8 || c.m > 8) continue;
                        const bool grouped = c.cg != 1 || c.m != 1;
                        // dY is the pair's y; dX gets tensors of its own.
                        std::vector<Tensor> dxs;
                        for (size_t i = 0; i < pairs.size(); ++i) dxs.push_back(randomTensor(dtype, {c.batch, c_in, c.width}, stream));
                        Tensor dw = randomTensor(DataType::FP32, {c.channels, c.cg, c.r}, stream);
                        Tensor dbias = randomTensor(DataType::FP32, {c.channels}, stream);
                        struct BackwardMode {
                            const char* name;
                            bool dx, dw;
                        };
                        // The forms asked for: every mode in the rule's form or in RECOMPUTE, and the modes that write dX
                        // in SHARED where that exists.
                        struct Variant {
                            BackwardMode mode;
                            DirectConv1d::Neighbors neighbors;
                        };
                        std::vector<Variant> variants;
                        for (const BackwardMode& mode : {BackwardMode{"bwd", true, true}, BackwardMode{"bwd_nodx", false, true},
                                                         BackwardMode{"bwd_nodw", true, false}}) {
                            DirectConv1d::DenseBackwardSpec probe;
                            probe.forward = spec;
                            probe.input_gradient = mode.dx;
                            probe.filter_gradient = mode.dw;
                            if (!DirectConv1d::denseBackwardExists(probe)) continue;
                            std::vector<DirectConv1d::Neighbors> forms;
                            for (const std::string& form : neighbor_forms) {
                                DirectConv1d::Neighbors neighbors = DirectConv1d::Neighbors::RECOMPUTE;
                                if (form == "rule") {
                                    neighbors = DirectConv1d::preferredNeighbors(probe);
                                } else if (form == "shared") {
                                    if (!DirectConv1d::sharedNeighborsApply(probe)) continue;
                                    neighbors = DirectConv1d::Neighbors::SHARED;
                                } else if (form != "recompute") {
                                    throw std::invalid_argument("unknown neighbors form: " + form);
                                } else if (grouped && mode.dx) {
                                    continue;  // a grouped dX has the shared form only
                                }
                                if (std::find(forms.begin(), forms.end(), neighbors) == forms.end()) forms.push_back(neighbors);
                            }
                            for (DirectConv1d::Neighbors neighbors : forms) variants.push_back(Variant{mode, neighbors});
                        }
                        for (const Variant& variant : variants) {
                            const BackwardMode& mode = variant.mode;
                            const char* form = variant.neighbors == DirectConv1d::Neighbors::SHARED ? "shared" : "recompute";
                            DirectConv1d::DenseBackwardSpec backward_spec;
                            backward_spec.forward = spec;
                            backward_spec.input_gradient = mode.dx;
                            backward_spec.filter_gradient = mode.dw;
                            backward_spec.neighbors = variant.neighbors;
                            DenseDirectConv1dBackward backward(backward_spec, gpu);
                            for (uint32_t sm_cap : sm_caps) {
                                // Scratch for the uncapped launch: a cap gives fewer lanes, never more.
                                backward.setMaxBlocksPerSm(0);
                                Tensor scratch = randomTensor(DataType::FP32, {std::max<uint64_t>(backward.scratchElements(c.batch), 1)}, stream);
                                stream.synchronize();
                                const auto run = [&]() {
                                    const size_t i = next++ % pairs.size();
                                    backward.run(pairs[i].x, pairs[i].y, filter, operands, dxs[i], dw, dbias, scratch, c.batch, stream);
                                };
                                if (!applyCap(backward, sm_cap, run)) continue;
                                const DenseDirectConv1dBackward::Launch launch = backward.launchFor(c.batch);
                                const double scratch_bytes = 4.0 * static_cast<double>(backward.scratchElements(c.batch));
                                const uint64_t backward_bytes = in_bytes + out_bytes + (mode.dx ? in_bytes : 0);
                                const auto report = [&](const char* name, double us, double host_us, double bytes_moved) {
                                    const double tbps = bytes_moved / (us * 1e6);
                                    out.row(format(
                                        "direct_dense,%s,%s,%s,%s,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%u,%u,%s,%u,%u,%u,%u,%.2f,%.3f,%.1f,%.2f,%.3f,%.1f,"
                                        "%.1f,%zu,%.3f,%s,%u,%d,%lu,%u",
                                        c.name.c_str(), dtypeName(dtype), name, epilogue.c_str(), c.batch, c_in, c.channels, c.cg, c.m, c.width,
                                        w_out, c.r, c.stride, c.dilation, padding, backward.packetElements(),
                                        backward.inputPackets() + backward.gradientPackets(), launch.values_per_lane, launch.grid_blocks, us,
                                        tbps, 0.0, copy_us, copy_tbps, host_us, backward.compileMilliseconds(), pairs.size(),
                                        scratch_bytes / (1024.0 * 1024.0), form, backward.threadsPerBlock(),
                                        backward.needsFinish(c.batch) ? 2 : 1, backward.residentBlocks(), backward.blocksPerSm()));
                                    summary.push_back(format(
                                        "direct_dense %-24s %s %-9s %-10s %-9s p%u: %9.2f us, %6.3f TB/s (copy %8.2f us, %6.3f TB/s), %u "
                                        "blocks of %u, %s, scratch %.1f KiB, host %.1f us",
                                        c.name.c_str(), dtypeName(dtype), epilogue.c_str(), name, form, backward.packetElements(), us, tbps,
                                        copy_us, copy_tbps, launch.grid_blocks, backward.threadsPerBlock(),
                                        backward.needsFinish(c.batch) ? "2 launches" : "1 launch", scratch_bytes / 1024.0, host_us));
                                };
                                report(mode.name, medianMicroseconds(run, stream), hostMicroseconds(run, stream),
                                       static_cast<double>(backward_bytes));
                                if (mode.dx && mode.dw && backward.needsFinish(c.batch)) {
                                    // The second launch alone, on the scratch the last run left.
                                    const auto finish = [&]() { backward.finish(scratch, dw, dbias, c.batch, stream); };
                                    report("bwd_finish", medianMicroseconds(finish, stream), hostMicroseconds(finish, stream), scratch_bytes);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (contains(paths, "dense") || contains(paths, "ragged") || contains(paths, "layer") || contains(paths, "ragged_gemm") ||
        contains(paths, "ragged_group_gemm") || contains(paths, "ragged_group_blocks") || contains(paths, "ragged_group_buckets") ||
        contains(paths, "ragged_fold") || contains(paths, "ragged_unfold") || contains(paths, "ragged_filter") ||
        contains(paths, "ragged_mix")) {
        out.row("path,case,dtype,mode,epilogue,lengths,n,c_in,c_out,r,dilation,groups,active,width,us,tbps,tflops,padded_us,"
                "host_us,stamp_ms,instances,stages");
    }

    // layer: the equations the Convolution1d layer builds for the cases rule T sends to the direct kernels (depthwise).
    for (const std::string& path : {std::string("dense"), std::string("layer")}) {
        const bool layer = path == "layer";
        if (!contains(paths, path)) continue;
        const char* row_path = layer ? "layer_dense" : "dense";
        for (const DenseCase& c : dense_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            // The layer's rule (DirectConv1d::directKernelsPreferred): depthwise, and small groups of few taps.
            const uint64_t cg = c.c_in / c.groups, m = c.c_out / c.groups;
            const bool direct = (cg == 1 && m == 1) || (cg <= DirectConv1d::kPreferredGroupChannels && m <= DirectConv1d::kPreferredGroupChannels &&
                                                        std::max(cg, m) * c.r <= DirectConv1d::kPreferredGroupFilterTaps);
            if (layer && !direct) continue;
            const ConvolutionSpatial1d spatial = spatialFor(c.padding, c.w, c.r, c.stride, c.dilation);
            const uint64_t w_out = spatial.outputWidth(c.w, c.r);
            const std::vector<uint64_t> input_dims = {c.n, c.c_in, c.w};
            const std::vector<uint64_t> filter_dims = {c.c_out, c.c_in / c.groups, c.r};
            const std::vector<uint64_t> output_dims = {c.n, c.c_out, w_out};
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const uint64_t x_bytes = c.n * c.c_in * c.w * eb;
                const uint64_t w_bytes = c.c_out * (c.c_in / c.groups) * c.r * eb;
                const uint64_t y_bytes = c.n * c.c_out * w_out * eb;
                const uint64_t fmas = c.n * w_out * c.c_out * (c.c_in / c.groups) * c.r;
                for (const std::string& epilogue : epilogues) {
                    const FusedEquation forward = compileDense(dtype, spatial, c.groups, c.r, epilogue, layer, gpu);
                    for (const std::string& mode : modes) {
                        const bool backward = mode == "bwd";
                        std::vector<std::string> wrt = {"input", "filter"};
                        if (epilogue != "none") wrt.push_back("bias");
                        const std::optional<FusedEquation> backward_equation =
                            backward ? std::optional<FusedEquation>(forward.compileBackward(wrt, std::string("doutput")))
                                     : std::nullopt;
                        const FusedEquation& equation = backward ? *backward_equation : forward;
                        const uint64_t bytes = backward ? 2 * x_bytes + 2 * w_bytes + y_bytes : x_bytes + w_bytes + y_bytes;
                        std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                        for (size_t i = 0; i < instancesFor(bytes, l2_bytes); ++i) {
                            std::unordered_map<std::string, Tensor> set = {{"input", randomTensor(dtype, input_dims, stream)},
                                                                           {"filter", randomTensor(dtype, filter_dims, stream)}};
                            if (epilogue != "none") set.emplace("bias", randomTensor(dtype, {c.c_out}, stream));
                            if (backward) set.emplace("doutput", randomTensor(dtype, output_dims, stream));
                            input_sets.push_back(std::move(set));
                        }
                        stream.synchronize();
                        const Timed timed = timeInstances(equation, backward, input_sets, stream, true);
                        const double passes = backward ? 2.0 : 1.0;
                        const double tbps = static_cast<double>(bytes) / (timed.us * 1e6);
                        const double tflops = 2.0 * passes * static_cast<double>(fmas) / (timed.us * 1e6);
                        out.row(format("%s,%s,%s,%s,%s,-,%lu,%lu,%lu,%lu,%d,%lu,%lu,%lu,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s",
                                       row_path, c.name.c_str(), dtypeName(dtype), mode.c_str(), epilogue.c_str(),
                                       c.n, c.c_in, c.c_out, c.r, c.dilation, c.groups, c.n * w_out, w_out,
                                       timed.us, tbps, tflops, timed.host_us, timed.stamp_ms, timed.instances,
                                       timed.stages.c_str()));
                        summary.push_back(format("%-12s %-24s %s %s %-9s: %9.2f us, %6.3f TB/s, %7.2f TFLOP/s, stamp %.0f ms",
                                                 row_path, c.name.c_str(), dtypeName(dtype), mode.c_str(), epilogue.c_str(),
                                                 timed.us, tbps, tflops, timed.stamp_ms));
                    }
                }
            }
        }
    }

    for (const std::string& path : {std::string("ragged"), std::string("layer")}) {
        const bool layer = path == "layer";
        if (!contains(paths, path)) continue;
        const char* row_path = layer ? "layer_ragged" : "ragged";
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (layer && !(c.groups == c.c_in && c.c_out == c.c_in)) continue;
            const uint64_t capacity = c.batch * c.max_row;
            const std::vector<uint64_t> filter_dims = {c.c_out, c.c_in / c.groups, c.r};
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const uint64_t w_bytes = c.c_out * (c.c_in / c.groups) * c.r * eb;
                for (const std::string& epilogue : epilogues) {
                    const FusedEquation forward = compileRagged(dtype, c, epilogue, layer, gpu);
                    for (const std::string& mode : modes) {
                        const bool backward = mode == "bwd";
                        std::vector<std::string> wrt = {"tokens.values", "filter"};
                        if (epilogue != "none") wrt.push_back("bias");
                        const std::optional<FusedEquation> backward_equation =
                            backward ? std::optional<FusedEquation>(forward.compileBackward(wrt, std::string("doutput")))
                                     : std::nullopt;
                        const FusedEquation& equation = backward ? *backward_equation : forward;
                        for (const std::string& mix : length_mixes) {
                            const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1813);
                            std::vector<uint64_t> host_offsets(c.batch + 1, 0);
                            for (uint64_t b = 0; b < c.batch; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                            const uint64_t active = host_offsets.back();
                            const uint64_t longest = *std::max_element(lengths.begin(), lengths.end());

                            const uint64_t x_bytes = active * c.c_in * eb;
                            const uint64_t y_bytes = active * c.c_out * eb;
                            const uint64_t bytes = backward ? 2 * x_bytes + 2 * w_bytes + y_bytes : x_bytes + w_bytes + y_bytes;
                            // Rotation covers the padded storage each instance owns, not only its logical bytes.
                            const uint64_t instance_bytes = capacity * (c.c_in + c.c_out) * eb * (backward ? 2 : 1);
                            std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                            for (size_t i = 0; i < instancesFor(instance_bytes, l2_bytes); ++i) {
                                std::unordered_map<std::string, Tensor> set = {
                                    {"tokens.values", randomTensor(dtype, {capacity, c.c_in}, stream)},
                                    {"tokens.offsets", raggedOffsets(host_offsets, c.max_row, stream)},
                                    {"filter", randomTensor(dtype, filter_dims, stream)}};
                                if (epilogue != "none") set.emplace("bias", randomTensor(dtype, {c.c_out}, stream));
                                if (backward) set.emplace("doutput", randomTensor(dtype, {capacity, c.c_out}, stream));
                                input_sets.push_back(std::move(set));
                            }
                            stream.synchronize();
                            const Timed timed = timeInstances(equation, backward, input_sets, stream, mix == length_mixes.front());

                            uint64_t width = 0;
                            for (const RaggedConv1dStageDiagnostic& diagnostic : timed.ragged_diagnostics) {
                                width = std::max<uint64_t>(width, diagnostic.selected_width_capacity);
                            }

                            // The cuDNN part alone: the same convolution, dense, on [B, C, W] at the selected width.
                            double padded_us = 0.0;
                            if (width != 0) {
                                const ConvolutionSpatial1d spatial = ConvolutionSpatial1d::causal(c.r, 1, c.dilation);
                                const FusedEquation dense_forward = compileDense(dtype, spatial, c.groups, c.r, "none", false, gpu);
                                const std::optional<FusedEquation> dense_backward =
                                    backward ? std::optional<FusedEquation>(
                                                   dense_forward.compileBackward({"input", "filter"}, std::string("doutput")))
                                             : std::nullopt;
                                const FusedEquation& dense_equation = backward ? *dense_backward : dense_forward;
                                std::vector<std::unordered_map<std::string, Tensor>> dense_sets;
                                for (size_t i = 0; i < input_sets.size(); ++i) {
                                    std::unordered_map<std::string, Tensor> set = {
                                        {"input", randomTensor(dtype, {c.batch, c.c_in, width}, stream)},
                                        {"filter", randomTensor(dtype, filter_dims, stream)}};
                                    if (backward) set.emplace("doutput", randomTensor(dtype, {c.batch, c.c_out, width}, stream));
                                    dense_sets.push_back(std::move(set));
                                }
                                stream.synchronize();
                                padded_us = timeInstances(dense_equation, backward, dense_sets, stream, false).us;
                            }

                            const double passes = backward ? 2.0 : 1.0;
                            const uint64_t fmas = active * c.c_out * (c.c_in / c.groups) * c.r;
                            const double tbps = static_cast<double>(bytes) / (timed.us * 1e6);
                            const double tflops = 2.0 * passes * static_cast<double>(fmas) / (timed.us * 1e6);
                            out.row(format("%s,%s,%s,%s,%s,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,%lu,%.2f,%.3f,%.2f,%.2f,%.1f,%.1f,%zu,%s",
                                           row_path, c.name.c_str(), dtypeName(dtype), mode.c_str(), epilogue.c_str(), mix.c_str(),
                                           c.batch, c.c_in, c.c_out, c.r, c.dilation, c.groups, active, width, timed.us,
                                           tbps, tflops, padded_us, timed.host_us, timed.stamp_ms, timed.instances,
                                           timed.stages.c_str()));
                            summary.push_back(format(
                                "%-12s %-16s %s %s %-9s %-7s: %9.2f us (padded cuDNN %9.2f us, other %8.2f us), "
                                "%6.3f TB/s, %7.2f TFLOP/s, W %lu of max row %lu, longest %lu, stamp %.0f ms",
                                row_path, c.name.c_str(), dtypeName(dtype), mode.c_str(), epilogue.c_str(), mix.c_str(), timed.us,
                                padded_us, timed.us - padded_us, tbps, tflops, width, c.max_row, longest, timed.stamp_ms));
                        }
                    }
                }
            }
        }
    }

    // ragged_gemm: the library part of channel mixing done as one GEMM on the packed values (the plan's engine B1).
    // The taps commute with the channel mixing, so the convolution is P = X [A, C_in] x W [C_in, R * C_out] (every tap's
    // products at every value, tap k in columns k * C_out ...) followed by a fold, Y[t] = act(bias + sum over k of
    // P[t - pre + k * dilation, tap k]) with taps outside the row reading zero; backward, dP is the unfold of dY * act'
    // and the gradients are dX = dP x W^T and dW = X^T x dP. The fold and the unfold are memory-bound kernels moving
    // (R + 1) * |Y| bytes that are not written yet; these rows time the GEMMs: fwd is P, bwd is dX and dW from dP.
    if (contains(paths, "ragged_gemm")) {
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups != 1) continue;
            const uint64_t capacity = c.batch * c.max_row;
            const uint64_t tap_columns = c.r * c.c_out;
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const uint64_t w_bytes = c.c_in * tap_columns * eb;
                // Two compute types a storage dtype, named in the path column (ragged_gemm_<compute>). The storage dtype
                // itself is matmul's default: tensor cores for FP16 and BF16, strict FP32 arithmetic for FP32. The other
                // is what a convolution is allowed: FP32 compute on FP16 and BF16 storage (the only compute type the
                // layer takes for them; cuDNN's plans may use tensor cores under it), and TF32 tensor cores on FP32
                // storage (which the cuDNN path's FP32 compute may use too, so it is the like-for-like row).
                //
                // The convolution's compute type is timed a second time from the layer's filter, [C_out, C_in, R], with
                // the planes' layout made in the equation: the filter as a [C_out, C_in * R] matrix, transposed, then
                // viewed as [C_in, R * C_out] (path ragged_gemm_<compute>_native). Against the row above it, that is
                // what turning the filter into the GEMM's operand costs a pass, forward and (for dW) backward.
                const DataType other_compute = dtype == DataType::FP32 ? DataType::TF32 : DataType::FP32;
                struct Variant {
                    DataType compute;
                    bool native_filter;
                };
                for (const Variant& variant : {Variant{dtype, false}, Variant{other_compute, false}, Variant{other_compute, true}}) {
                    const DataType compute = variant.compute;
                    const std::string path = std::string("ragged_gemm_") + (compute == DataType::TF32 ? "tf32" : dtypeName(compute)) +
                                             (variant.native_filter ? "_native" : "");
                    const std::vector<uint64_t> weight_dims =
                        variant.native_filter ? std::vector<uint64_t>{c.c_out, c.c_in, c.r} : std::vector<uint64_t>{c.c_in, tap_columns};
                    try {
                        const RaggedTensorDescriptor descriptor(dtype, {c.c_in}, c.batch, capacity, c.max_row, DataType::UINT32);
                        const RaggedExpression tokens = RaggedExpression::input("tokens", descriptor);
                        Expression weights = Expression::input("weights", dtype, dtype);
                        if (variant.native_filter) {
                            weights = weights.reshape({c.c_out, c.c_in * c.r}).transpose().reshape({c.c_in, tap_columns});
                        }
                        const Expression products = Expression::matmul(tokens.getValues(), weights, false, false, compute, dtype, capacity);
                        const FusedEquation forward =
                            FusedEquation::compile(Expression::outputs({{"output", products}}).physicalOutputs(), gpu);
                        struct Row {
                            std::string csv, line;
                        };
                        std::vector<Row> rows;
                        for (const std::string& mode : modes) {
                            if (mode != "fwd" && mode != "bwd") continue;
                            const bool backward = mode == "bwd";
                            const std::optional<FusedEquation> backward_equation =
                                backward ? std::optional<FusedEquation>(
                                               forward.compileBackward({"tokens.values", "weights"}, std::string("doutput")))
                                         : std::nullopt;
                            const FusedEquation& equation = backward ? *backward_equation : forward;
                            for (const std::string& mix : length_mixes) {
                                const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1813);
                                std::vector<uint64_t> host_offsets(c.batch + 1, 0);
                                for (uint64_t b = 0; b < c.batch; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                                const uint64_t active = host_offsets.back();
                                const uint64_t x_bytes = active * c.c_in * eb;
                                const uint64_t p_bytes = active * tap_columns * eb;
                                const uint64_t bytes = backward ? 2 * x_bytes + 2 * w_bytes + p_bytes : x_bytes + w_bytes + p_bytes;
                                const uint64_t instance_bytes = capacity * (c.c_in + tap_columns) * eb * (backward ? 2 : 1);
                                std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                                for (size_t i = 0; i < instancesFor(instance_bytes, l2_bytes); ++i) {
                                    std::unordered_map<std::string, Tensor> set = {
                                        {"tokens.values", randomTensor(dtype, {capacity, c.c_in}, stream)},
                                        {"tokens.offsets", raggedOffsets(host_offsets, c.max_row, stream)},
                                        {"weights", randomTensor(dtype, weight_dims, stream)}};
                                    if (backward) set.emplace("doutput", randomTensor(dtype, {capacity, tap_columns}, stream));
                                    input_sets.push_back(std::move(set));
                                }
                                stream.synchronize();
                                const Timed timed = timeInstances(equation, backward, input_sets, stream, false);
                                const double passes = backward ? 2.0 : 1.0;
                                const uint64_t fmas = active * c.c_out * c.c_in * c.r;
                                const double tbps = static_cast<double>(bytes) / (timed.us * 1e6);
                                const double tflops = 2.0 * passes * static_cast<double>(fmas) / (timed.us * 1e6);
                                // The fold (or unfold) this path still needs, at the direct kernels' 1.4 TB/s.
                                const double fold_us = static_cast<double>((c.r + 1) * active * c.c_out * eb) / 1.4e6;
                                rows.push_back(Row{
                                    format("%s,%s,%s,%s,none,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s",
                                           path.c_str(), c.name.c_str(), dtypeName(dtype), mode.c_str(), mix.c_str(), c.batch, c.c_in, c.c_out, c.r,
                                           c.dilation, c.groups, active, timed.us, tbps, tflops, timed.host_us, timed.stamp_ms,
                                           timed.instances, timed.stages.c_str()),
                                    format("%-16s  %-16s %s %s %-7s: %9.2f us, %7.2f TFLOP/s, host %.1f us, stamp %.0f ms, %s; with a "
                                           "fold at 1.4 TB/s %9.2f us",
                                           path.c_str(), c.name.c_str(), dtypeName(dtype), mode.c_str(), mix.c_str(), timed.us, tflops, timed.host_us,
                                           timed.stamp_ms, timed.stages.c_str(), timed.us + fold_us)});
                            }
                        }
                        for (const Row& row : rows) {
                            out.row(row.csv);
                            summary.push_back(row.line);
                        }
                    } catch (const std::exception& e) {
                        std::printf("# %s %s %s: %s\n", path.c_str(), c.name.c_str(), dtypeName(dtype), e.what());
                        // The reason goes into the CSV too (mode "error", the reason in the stages column).
                        std::string reason = e.what();
                        for (char& ch : reason) {
                            if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                        }
                        out.row(format("%s,%s,%s,error,none,,%lu,%lu,%lu,%lu,%d,%lu,0,0,,,,,,,,%s", path.c_str(), c.name.c_str(), dtypeName(dtype),
                                       c.batch, c.c_in, c.c_out, c.r, c.dilation, c.groups, reason.c_str()));
                    }
                }
            }
        }
    }

    // ragged_mix: a channel-mixing convolution as one equation each way, the GEMM into tap planes then the fold
    // (RaggedExpression::mixConv1d), with the filter as the layer holds it, [C_in, R * C_out / groups]; backward the
    // unfold, then dX and dW from the GEMM. With groups (every grouped case but depthwise) the GEMMs are by column group
    // and the fold reads the planes by group, as the layer runs a grouped ragged convolution. Stamped as a layer stamps,
    // so the planes and their gradient are plan temporaries in the stream's arena. tbps counts x, the filter and y (and
    // dX and dW backward), as the ragged path's rows do.
    if (contains(paths, "ragged_mix")) {
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups != 1 && c.groups == c.c_in && c.c_out == c.c_in) continue;
            const uint64_t capacity = c.batch * c.max_row;
            const uint64_t tap_columns = c.r * c.c_out;
            const uint64_t filter_columns = tap_columns / c.groups;
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const uint64_t w_bytes = c.c_in * filter_columns * eb;
                const std::optional<DataType> compute = dtype == DataType::FP32 ? std::optional<DataType>(DataType::TF32) : std::nullopt;
                for (const std::string& epilogue : epilogues) {
                    try {
                        const RaggedTensorDescriptor descriptor(dtype, {c.c_in}, c.batch, capacity, c.max_row, DataType::UINT32);
                        const RaggedExpression tokens = RaggedExpression::input("tokens", descriptor);
                        std::optional<Expression> bias;
                        if (epilogue != "none") bias = Expression::input("bias", dtype, dtype);
                        const RaggedExpression output = tokens.mixConv1d(
                            Expression::input("filter", dtype, dtype), bias, c.c_out, c.r, static_cast<uint32_t>(c.dilation),
                            static_cast<uint32_t>(c.dilation * (c.r - 1)), directEpilogue(epilogue), compute, dtype, c.groups);
                        const FusedEquation forward =
                            FusedEquation::compile(Expression::outputs({{"output", output.getValues()}}).physicalOutputs(), gpu);
                        // Where the result does not give the epilogue's derivative (bias_gelu), the training forward's
                        // fold also stores its pre-activation: that forward is timed too, as mode fwd_keep.
                        const DirectConv1d::Epilogue kernel_epilogue = kernelEpilogue(epilogue, dtype);
                        const bool keeps_preactivation = !kernel_epilogue.derivative.empty() && kernel_epilogue.result_derivative.empty();
                        for (const std::string& mode : modes) {
                            const bool backward = mode == "bwd";
                            std::vector<std::string> wrt = {"tokens.values", "filter"};
                            if (epilogue != "none") wrt.push_back("bias");
                            const std::optional<FusedEquation> backward_equation =
                                backward ? std::optional<FusedEquation>(forward.compileBackward(wrt, std::string("doutput"))) : std::nullopt;
                            const FusedEquation& equation = backward ? *backward_equation : forward;
                            for (const std::string& mix : length_mixes) {
                                const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1813);
                                std::vector<uint64_t> host_offsets(c.batch + 1, 0);
                                for (uint64_t b = 0; b < c.batch; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                                const uint64_t active = host_offsets.back();
                                const uint64_t x_bytes = active * c.c_in * eb;
                                const uint64_t y_bytes = active * c.c_out * eb;
                                const uint64_t bytes = backward ? 2 * x_bytes + 2 * w_bytes + y_bytes : x_bytes + w_bytes + y_bytes;
                                // Rotation covers the storage each instance owns, its tap planes included.
                                const uint64_t instance_bytes = capacity * (c.c_in + c.c_out + tap_columns) * eb * (backward ? 2 : 1);
                                std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                                for (size_t i = 0; i < instancesFor(instance_bytes, l2_bytes); ++i) {
                                    std::unordered_map<std::string, Tensor> set = {
                                        {"tokens.values", randomTensor(dtype, {capacity, c.c_in}, stream)},
                                        {"tokens.offsets", raggedOffsets(host_offsets, c.max_row, stream)},
                                        {"filter", randomTensor(dtype, {c.c_in, filter_columns}, stream)}};
                                    if (epilogue != "none") set.emplace("bias", randomTensor(dtype, {c.c_out}, stream));
                                    if (backward) set.emplace("doutput", randomTensor(dtype, {capacity, c.c_out}, stream));
                                    input_sets.push_back(std::move(set));
                                }
                                stream.synchronize();
                                // One row: the plans of `equation` in rotation, or the forwards they are paired with.
                                const auto timeRow = [&](const std::string& row_mode, bool paired_forward, uint64_t row_bytes, uint64_t fmas) {
                                    Timed timed;
                                    uint64_t temporary_bytes = 0;
                                    {
                                        std::optional<ScopedPlanTemporaries> temporaries;
                                        if (!no_arena) temporaries.emplace();
                                        timed = timeInstances(equation, backward, input_sets, stream, false, paired_forward);
                                        temporary_bytes = temporaries.has_value() ? temporaries->packedBytes() : 0;
                                    }
                                    const double tbps = static_cast<double>(row_bytes) / (timed.us * 1e6);
                                    const double tflops = 2.0 * static_cast<double>(fmas) / (timed.us * 1e6);
                                    out.row(format("ragged_mix,%s,%s,%s,%s,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s",
                                                   c.name.c_str(), dtypeName(dtype), row_mode.c_str(), epilogue.c_str(), mix.c_str(), c.batch,
                                                   c.c_in, c.c_out, c.r, c.dilation, c.groups, active, timed.us, tbps, tflops, timed.host_us,
                                                   timed.stamp_ms, timed.instances, timed.stages.c_str()));
                                    summary.push_back(format(
                                        "ragged_mix   %-16s %s %-8s %-9s %-7s: %9.2f us, %6.3f TB/s, %7.2f TFLOP/s, host %.1f us, stamp %.0f ms, "
                                        "%.1f MB of plan temporaries over %zu instances, %s",
                                        c.name.c_str(), dtypeName(dtype), row_mode.c_str(), epilogue.c_str(), mix.c_str(), timed.us, tbps, tflops,
                                        timed.host_us, timed.stamp_ms, static_cast<double>(temporary_bytes) / 1e6, timed.instances,
                                        timed.stages.c_str()));
                                };
                                const uint64_t forward_fmas = active * c.c_out * (c.c_in / c.groups) * c.r;
                                timeRow(mode, false, bytes, backward ? 2 * forward_fmas : forward_fmas);
                                // The training forward of the same pairs: x, the filter, y, and the stored pre-activation.
                                if (backward && keeps_preactivation) {
                                    timeRow("fwd_keep", true, x_bytes + w_bytes + 2 * y_bytes, forward_fmas);
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        std::printf("# ragged_mix %s %s %s: %s\n", c.name.c_str(), dtypeName(dtype), epilogue.c_str(), e.what());
                        std::string reason = e.what() + contestNote();
                        for (char& ch : reason) {
                            if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                        }
                        out.row(format("ragged_mix,%s,%s,error,%s,,%lu,%lu,%lu,%lu,%d,%lu,0,0,,,,,,,,%s", c.name.c_str(), dtypeName(dtype),
                                       epilogue.c_str(), c.batch, c.c_in, c.c_out, c.r, c.dilation, c.groups, reason.c_str()));
                    }
                }
            }
        }
    }

    // ragged_filter: the filter copied to the GEMM's layout and back (DirectConv1dFilterPlanes), what a pass pays when the
    // layer keeps its filter as [C_out, C_in, R]. Rows filter_to_planes (fwd) and filter_from_planes (bwd: dW back in
    // the filter's layout); tbps counts the filter read and written. The lengths do not enter.
    if (contains(paths, "ragged_filter")) {
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups != 1) continue;
            for (DataType dtype : dtypes) {
                const uint64_t bytes = 2 * c.c_out * c.c_in * c.r * elementBytes(dtype);
                struct Pair {
                    Tensor filter, planes;
                };
                std::vector<Pair> pairs;
                for (size_t i = 0; i < instancesFor(bytes, l2_bytes); ++i) {
                    pairs.push_back(Pair{randomTensor(dtype, {c.c_out, c.c_in, c.r}, stream), randomTensor(dtype, {c.c_in, c.r * c.c_out}, stream)});
                }
                stream.synchronize();
                for (const bool to_planes : {true, false}) {
                    DirectConv1d::FilterPlanesSpec spec;
                    spec.input_dtype = spec.output_dtype = dtype;
                    spec.input_channels = c.c_in;
                    spec.output_channels = c.c_out;
                    spec.kernel_width = static_cast<uint32_t>(c.r);
                    spec.to_planes = to_planes;
                    DirectConv1dFilterPlanes copy(spec, gpu);
                    size_t next = 0;
                    const auto run = [&]() {
                        Pair& pair = pairs[next++ % pairs.size()];
                        if (to_planes) {
                            copy.run(pair.filter, pair.planes, stream);
                        } else {
                            copy.run(pair.planes, pair.filter, stream);
                        }
                    };
                    const double us = medianMicroseconds(run, stream);
                    const double host_us = hostMicroseconds(run, stream);
                    const double tbps = static_cast<double>(bytes) / (us * 1e6);
                    const char* path = to_planes ? "filter_to_planes" : "filter_from_planes";
                    out.row(format("%s,%s,%s,%s,none,,%lu,%lu,%lu,%lu,%d,%lu,0,0,%.2f,%.3f,,,%.1f,%.1f,%zu,FilterPlanes(%lu elements)", path,
                                   c.name.c_str(), dtypeName(dtype), to_planes ? "fwd" : "bwd", c.batch, c.c_in, c.c_out, c.r, c.dilation,
                                   c.groups, us, tbps, host_us, copy.compileMilliseconds(), pairs.size(), copy.elements()));
                    summary.push_back(format("%-18s %-16s %s: %8.2f us, %6.3f TB/s, host %.1f us, %lu elements", path, c.name.c_str(),
                                             dtypeName(dtype), us, tbps, host_us, copy.elements()));
                }
            }
        }
    }

    // ragged_group_gemm: the library part of a grouped ragged convolution (groups other than 1 and not depthwise) done
    // as a GEMM by group on the packed values, the grouped form of ragged_gemm. Group j mixes its own cg = C_in / groups
    // input channels into its own m = C_out / groups outputs at every tap:
    //   P_j [A, R * m] = X[:, j * cg ...] [A, cg] x W_j [cg, R * m]
    // X's column blocks are read in place, as a batch of `groups` matrices cg elements apart with X's row stride (a
    // strided view; no copy), the filter is [groups, cg, R * m], and the products are [groups, A, R * m]. The fold and
    // the unfold these would need read and write that layout; they are not written, and move the bytes the ungrouped
    // ones do. Rows (mode):
    //   fwd       P, one batched GEMM
    //   bwd       dX and dW from dP as the equation's own gradients give them: dW a batched GEMM, dX a batched GEMM
    //             into [groups, A, cg] and then the pass that puts it back in X's layout
    //   dx_gemm   dP x W^T alone, into [groups, A, cg] (bwd less this and dw_gemm is what X's layout costs)
    //   dw_gemm   X^T x dP alone
    //   fwd_loop  P as one GEMM a group over rank-2 column blocks (up to 32 groups), against the batched form
    //   bwd_loop  dX and dW the same way, two GEMMs a group, each gradient block a tensor of its own (no pass back
    //             into X's layout)
    // The rows are dense GEMMs over A rows, with A the active values of the lengths mix: what a packed-row form would
    // multiply. FP32 values compute on TF32 tensor cores and BF16 on its own, as the mixing layer does. tflops counts
    // the grouped convolution's own multiply-adds. A variant that does not lower writes a row with mode "error".
    if (contains(paths, "ragged_group_gemm")) {
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups == 1 || c.groups == c.c_in) continue;
            const uint64_t groups = c.groups, cg = c.c_in / groups, m = c.c_out / groups, n = c.r * m;
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const std::optional<DataType> compute = dtype == DataType::FP32 ? std::optional<DataType>(DataType::TF32) : std::nullopt;
                for (const std::string& mix : length_mixes) {
                    const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1813);
                    uint64_t active = 0;
                    for (uint64_t length : lengths) active += length;
                    const uint64_t x_bytes = active * c.c_in * eb, w_bytes = groups * cg * n * eb, p_bytes = active * groups * n * eb;
                    const uint64_t fmas = active * c.c_out * cg * c.r;
                    for (const std::string& variant : {"fwd", "bwd", "dx_gemm", "dw_gemm", "fwd_loop", "bwd_loop"}) {
                        const std::string name = variant;
                        const bool loop = name == "fwd_loop" || name == "bwd_loop";
                        if (!contains(modes, name == "fwd" || name == "fwd_loop" ? std::string("fwd") : std::string("bwd"))) continue;
                        if (loop && groups > 32) continue;
                        try {
                            const Expression x = Expression::input("x", dtype, dtype);
                            const Expression w = Expression::input("w", dtype, dtype);
                            const Expression dp = Expression::input("dp", dtype, dtype);
                            // X [A, C_in] as [groups][A, cg]: a group's matrix keeps X's row stride.
                            const Expression x_groups = x.stridedView({groups, active, cg}, {cg, c.c_in, 1});
                            const bool backward = name == "bwd";
                            const FusedEquation forward = FusedEquation::compile(
                                Expression::outputs({{"p", Expression::matmul(x_groups, w, false, false, compute, dtype)}}).physicalOutputs(), gpu);
                            std::optional<FusedEquation> other;
                            double passes = 1.0;
                            uint64_t bytes = x_bytes + w_bytes + p_bytes;
                            bool needs_x = true, needs_w = true, needs_dp = false;
                            if (name == "bwd") {
                                other.emplace(forward.compileBackward({"x", "w"}, std::string("dp")));
                                passes = 2.0;
                                bytes = 2 * x_bytes + 2 * w_bytes + p_bytes;
                                needs_dp = true;
                            } else if (name == "dx_gemm") {
                                other.emplace(FusedEquation::compile(
                                    Expression::outputs({{"dx", Expression::matmul(dp, w, false, true, compute, dtype)}}).physicalOutputs(), gpu));
                                needs_x = false;
                                needs_dp = true;
                            } else if (name == "dw_gemm") {
                                other.emplace(FusedEquation::compile(
                                    Expression::outputs({{"dw", Expression::matmul(x_groups, dp, true, false, compute, dtype)}}).physicalOutputs(), gpu));
                                needs_w = false;
                                needs_dp = true;
                            } else if (name == "fwd_loop") {
                                // One rank-2 GEMM a group: X's and W's blocks of the group, each product a tensor.
                                std::vector<std::pair<std::string, Expression>> products;
                                for (uint64_t j = 0; j < groups; ++j) {
                                    products.push_back({"p" + std::to_string(j),
                                                        Expression::matmul(x.stridedView({active, cg}, {c.c_in, 1}, j * cg),
                                                                           w.stridedView({cg, n}, {n, 1}, j * cg * n), false, false, compute, dtype)});
                                }
                                other.emplace(FusedEquation::compile(Expression::outputs(products).physicalOutputs(), gpu));
                            } else if (name == "bwd_loop") {
                                std::vector<std::pair<std::string, Expression>> gradients;
                                for (uint64_t j = 0; j < groups; ++j) {
                                    const Expression x_j = x.stridedView({active, cg}, {c.c_in, 1}, j * cg);
                                    const Expression w_j = w.stridedView({cg, n}, {n, 1}, j * cg * n);
                                    const Expression dp_j = dp.stridedView({active, n}, {n, 1}, j * active * n);
                                    gradients.push_back({"dx" + std::to_string(j), Expression::matmul(dp_j, w_j, false, true, compute, dtype)});
                                    gradients.push_back({"dw" + std::to_string(j), Expression::matmul(x_j, dp_j, true, false, compute, dtype)});
                                }
                                other.emplace(FusedEquation::compile(Expression::outputs(gradients).physicalOutputs(), gpu));
                                passes = 2.0;
                                bytes = 2 * x_bytes + 2 * w_bytes + p_bytes;
                                needs_dp = true;
                            }
                            const FusedEquation& equation = other.has_value() ? *other : forward;
                            const uint64_t instance_bytes = (needs_x ? x_bytes : 0) + (needs_dp ? p_bytes : 0) + (name == "fwd" || name == "fwd_loop" ? p_bytes : x_bytes);
                            std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                            for (size_t i = 0; i < instancesFor(instance_bytes, l2_bytes); ++i) {
                                std::unordered_map<std::string, Tensor> set;
                                if (needs_x) set.emplace("x", randomTensor(dtype, {active, c.c_in}, stream));
                                if (needs_w) set.emplace("w", randomTensor(dtype, {groups, cg, n}, stream));
                                if (needs_dp) set.emplace("dp", randomTensor(dtype, {groups, active, n}, stream));
                                input_sets.push_back(std::move(set));
                            }
                            stream.synchronize();
                            const Timed timed = timeInstances(equation, backward, input_sets, stream, false);
                            const double tbps = static_cast<double>(bytes) / (timed.us * 1e6);
                            const double tflops = 2.0 * passes * static_cast<double>(fmas) / (timed.us * 1e6);
                            out.row(format("ragged_group_gemm,%s,%s,%s,none,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s",
                                           c.name.c_str(), dtypeName(dtype), name.c_str(), mix.c_str(), c.batch, c.c_in, c.c_out, c.r, c.dilation,
                                           c.groups, active, timed.us, tbps, tflops, timed.host_us, timed.stamp_ms, timed.instances,
                                           timed.stages.c_str()));
                            summary.push_back(format(
                                "ragged_group_gemm %-16s %s %-8s %-7s: %9.2f us, %7.2f TFLOP/s, host %.1f us, stamp %.0f ms, %zu instances, %s",
                                c.name.c_str(), dtypeName(dtype), name.c_str(), mix.c_str(), timed.us, tflops, timed.host_us, timed.stamp_ms,
                                timed.instances, timed.stages.c_str()));
                        } catch (const std::exception& e) {
                            std::printf("# ragged_group_gemm %s %s %s %s: %s\n", c.name.c_str(), dtypeName(dtype), name.c_str(), mix.c_str(), e.what());
                            std::string reason = std::string(name) + ": " + e.what();
                            for (char& ch : reason) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            out.row(format("ragged_group_gemm,%s,%s,error,none,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,,,,,,,,%s", c.name.c_str(),
                                           dtypeName(dtype), mix.c_str(), c.batch, c.c_in, c.c_out, c.r, c.dilation, c.groups, active,
                                           reason.c_str()));
                        }
                    }
                }
            }
        }
    }

    // ragged_group_blocks: the grouped GEMMs as the layer would run them, straight on cuBLASLt (the calls the MATMUL stage
    // makes: a selection contest, then the selected kernel), every operand of the packed values a column block of its
    // rows. The tensors have the case's capacity (batch x max row) of rows and the GEMMs multiply the lengths mix's
    // active rows, with the strides the capacity gives. With cg = C_in / groups, m = C_out / groups and n = R * m:
    //   fwd_blocks  P [capacity, groups * n] from X [capacity, C_in] and W [groups, cg, n]: group j reads columns
    //               j * cg ... of X and writes columns j * n ... of P (the planes of a row together)
    //   fwd_dense   the same into P [groups, capacity, n], what the MATMUL stage's own output is today
    //   dx_blocks   dX [capacity, C_in] from dP [capacity, groups * n] and W^T: read and written as column blocks, so dX
    //               needs no pass back into X's layout
    //   dx_dense    dX [groups, capacity, cg] from dP [groups, capacity, n]
    //   dw_blocks   dW [groups, cg, n] = X_j^T x dP_j, dP as column blocks
    //   dw_dense    the same with dP [groups, capacity, n]
    //   dwt_blocks  dW^T [groups, n, cg] = dP_j^T x X_j
    // An output written as column blocks is new to cuBLASLt here (CublasMatrixMultiply allowed only batches a whole matrix
    // apart): a form cuBLASLt has no algorithm for, or fails, writes a row with mode "error". For the first lengths mix
    // of a case and dtype every form's result is checked on the host at sampled entries, and a wrong one is an error row.
    // stamp_ms is the selection (the contest) and stages the selected algorithm.
    if (contains(paths, "ragged_group_blocks")) {
        struct Operand {
            uint64_t elements;
            int rows, cols, ld;
            int64_t stride;
        };
        struct Form {
            const char* mode;
            Operand a, b;
            bool transpose_a, transpose_b;
            uint64_t d_elements;
            int ld_d;
            int64_t stride_d;
        };
        CublasMatrixMultiply& mm = CublasMatrixMultiply::instance();
        const float one = 1.0f, zero = 0.0f;
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups == 1 || c.groups == c.c_in) continue;
            const uint64_t capacity = c.batch * c.max_row;
            const int groups = static_cast<int>(c.groups), cg = static_cast<int>(c.c_in / c.groups), m = static_cast<int>(c.c_out / c.groups);
            const int n = static_cast<int>(c.r) * m, c_in = static_cast<int>(c.c_in);
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const CublasMatrixMultiply::MatmulDataTypes types =
                    dtype == DataType::FP32 ? CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype, DataType::TF32)
                                            : CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype);
                bool checked = false;
                for (const std::string& mix : length_mixes) {
                    const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1813);
                    uint64_t active = 0;
                    for (uint64_t length : lengths) active += length;
                    const int rows = static_cast<int>(active);
                    // The operands: X's and dP's column blocks, their dense forms, and the filter.
                    const Operand x_blocks{capacity * c.c_in, rows, cg, c_in, cg};
                    const Operand p_blocks{capacity * groups * n, rows, n, groups * n, n};
                    const Operand p_dense{capacity * groups * n, rows, n, n, static_cast<int64_t>(capacity) * n};
                    const Operand w{static_cast<uint64_t>(groups) * cg * n, cg, n, n, static_cast<int64_t>(cg) * n};
                    const std::vector<Form> forms = {
                        {"fwd_blocks", x_blocks, w, false, false, capacity * groups * n, groups * n, n},
                        {"fwd_dense", x_blocks, w, false, false, capacity * groups * n, n, static_cast<int64_t>(capacity) * n},
                        {"dx_blocks", p_blocks, w, false, true, capacity * c.c_in, c_in, cg},
                        {"dx_dense", p_dense, w, false, true, capacity * c.c_in, cg, static_cast<int64_t>(capacity) * cg},
                        {"dw_blocks", x_blocks, p_blocks, true, false, static_cast<uint64_t>(groups) * cg * n, n, static_cast<int64_t>(cg) * n},
                        {"dw_dense", x_blocks, p_dense, true, false, static_cast<uint64_t>(groups) * cg * n, n, static_cast<int64_t>(cg) * n},
                        {"dwt_blocks", p_blocks, x_blocks, true, false, static_cast<uint64_t>(groups) * cg * n, cg, static_cast<int64_t>(cg) * n},
                    };
                    for (const Form& f : forms) {
                        const std::string mode = f.mode;
                        if (!contains(modes, mode.rfind("fwd", 0) == 0 ? std::string("fwd") : std::string("bwd"))) continue;
                        const int d_rows = f.transpose_a ? f.a.cols : f.a.rows;
                        const int inner = f.transpose_a ? f.a.rows : f.a.cols;
                        const int d_cols = f.transpose_b ? f.b.rows : f.b.cols;
                        try {
                            const CublasStridedBatchConfig batch = CublasStridedBatchConfig::strided(groups, f.a.stride, f.b.stride, f.stride_d, f.stride_d);
                            stream.synchronize();
                            const auto select_start = std::chrono::steady_clock::now();
                            mm.chooseOptimalStridedBatchedGemmKernel(gpu, f.a.rows, f.a.cols, f.b.rows, f.b.cols, f.a.ld, f.b.ld, f.ld_d, f.ld_d,
                                                                     f.transpose_a, f.transpose_b, false, types, batch);
                            CublasKernel kernel = mm.materializeSelectedGemmKernel(gpu, f.a.rows, f.a.cols, f.b.rows, f.b.cols, f.a.ld, f.b.ld,
                                                                                   f.ld_d, f.ld_d, f.transpose_a, f.transpose_b, false, types, true,
                                                                                   batch);
                            const double select_ms =
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - select_start).count();
                            std::optional<Tensor> workspace;
                            const uint64_t workspace_bytes = kernel.getWorkspaceSizeInBytes(gpu);
                            if (workspace_bytes > 0) {
                                workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu),
                                                   TensorDescriptor(DataType::UINT8, {workspace_bytes}));
                            }
                            // The bytes a run reads and writes: every group's matrices.
                            const uint64_t touched = static_cast<uint64_t>(groups) * eb *
                                                     (static_cast<uint64_t>(f.a.rows) * f.a.cols + static_cast<uint64_t>(f.b.rows) * f.b.cols +
                                                      static_cast<uint64_t>(d_rows) * d_cols);
                            std::vector<Tensor> as, bs, ds;
                            for (size_t i = 0; i < instancesFor(touched, l2_bytes); ++i) {
                                as.push_back(randomTensor(dtype, {f.a.elements}, stream));
                                bs.push_back(randomTensor(dtype, {f.b.elements}, stream));
                                ds.push_back(randomTensor(dtype, {f.d_elements}, stream));
                            }
                            stream.synchronize();
                            size_t next = 0;
                            const auto run = [&]() {
                                const size_t i = next++ % as.size();
                                if (kernel.runWithoutChecks(as[i], bs[i], ds[i], ds[i], workspace, &one, &zero, stream) != CUBLAS_STATUS_SUCCESS) {
                                    throw std::runtime_error("cuBLASLt failed");
                                }
                            };
                            if (!checked) {
                                // Sampled entries against a host sum, on the first instance.
                                next = 0;
                                run();
                                const std::vector<float> ha = hostValues(as[0], stream), hb = hostValues(bs[0], stream), hd = hostValues(ds[0], stream);
                                std::mt19937_64 rng(1871);
                                for (int sample = 0; sample < 48; ++sample) {
                                    const uint64_t j = rng() % groups, i = rng() % d_rows, q = rng() % d_cols;
                                    double sum = 0.0, magnitude = 0.0;
                                    for (int k = 0; k < inner; ++k) {
                                        const double av = ha[j * f.a.stride + (f.transpose_a ? static_cast<uint64_t>(k) * f.a.ld + i : i * f.a.ld + k)];
                                        const double bv = hb[j * f.b.stride + (f.transpose_b ? q * f.b.ld + k : static_cast<uint64_t>(k) * f.b.ld + q)];
                                        sum += av * bv;
                                        magnitude += std::abs(av * bv);
                                    }
                                    const double got = hd[j * f.stride_d + i * f.ld_d + q];
                                    if (!(std::abs(got - sum) <= 2e-2 * magnitude + 1e-3)) {
                                        throw std::runtime_error(format("wrong result at group %lu row %lu column %lu: %g for %g",
                                                                        static_cast<unsigned long>(j), static_cast<unsigned long>(i),
                                                                        static_cast<unsigned long>(q), got, sum));
                                    }
                                }
                            }
                            const double us = medianMicroseconds(run, stream);
                            const double host_us = hostMicroseconds(run, stream);
                            const double tbps = static_cast<double>(touched) / (us * 1e6);
                            const double tflops = 2.0 * groups * static_cast<double>(d_rows) * inner * d_cols / (us * 1e6);
                            std::string algorithm = kernel.toString(gpu);
                            const size_t measured = algorithm.find(" kernelTime:");
                            if (measured != std::string::npos) algorithm.erase(measured);
                            for (char& ch : algorithm) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            out.row(format("ragged_group_blocks,%s,%s,%s,none,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s",
                                           c.name.c_str(), dtypeName(dtype), f.mode, mix.c_str(), c.batch, c.c_in, c.c_out, c.r, c.dilation,
                                           c.groups, active, us, tbps, tflops, host_us, select_ms, as.size(), algorithm.c_str()));
                            summary.push_back(format("ragged_group_blocks %-16s %s %-10s %-7s: %9.2f us, %6.3f TB/s, %7.2f TFLOP/s, host %.1f us, selection %.0f ms",
                                                     c.name.c_str(), dtypeName(dtype), f.mode, mix.c_str(), us, tbps, tflops, host_us, select_ms));
                        } catch (const std::exception& e) {
                            std::printf("# ragged_group_blocks %s %s %s %s: %s\n", c.name.c_str(), dtypeName(dtype), f.mode, mix.c_str(), e.what());
                            std::string reason = std::string(f.mode) + ": " + e.what();
                            for (char& ch : reason) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            out.row(format("ragged_group_blocks,%s,%s,error,none,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,,,,,,,,%s", c.name.c_str(),
                                           dtypeName(dtype), mix.c_str(), c.batch, c.c_in, c.c_out, c.r, c.dilation, c.groups, active,
                                           reason.c_str()));
                        }
                    }
                    checked = true;
                }
            }
        }
    }

    // ragged_group_trigger: one GEMM by group at --rows rows, in the layout --trial names, a process a trial (a fault in
    // cuBLASLt ends the process; --csv-append collects the trials in one file). It tells which operand's layout a fault
    // at a small row count comes from. With g groups, cg = C_in / g and n = R * C_out / g, "blocks" is column blocks of
    // the rows of one matrix (batches that interleave) and "dense" the groups' matrices one after another:
    //   blocks_blocks  P from X: X blocks, P blocks (what the layer runs)
    //   blocks_dense   X blocks, P dense          dense_blocks  X dense, P blocks          dense_dense  neither
    //   loop           one rank-2 GEMM a group over column blocks (no batch), the kernel selected once
    //   dx_blocks      dX from dP and W^T: dP blocks, dX blocks      dx_dense  dP blocks, dX dense
    //   dw_blocks      dW = X^T dP: X blocks, dP blocks, dW dense
    // Rows: path,case,dtype,trial,rows,stage,text with stage start, contest (the selection ran; text the algorithm),
    // run (the selected kernel ran on tensors of exactly the layout's size), ok (sampled entries match host sums) or
    // error. The last stage written is how far the trial got.
    if (contains(paths, "ragged_group_trigger")) {
        CublasMatrixMultiply& mm = CublasMatrixMultiply::instance();
        const float one = 1.0f, zero = 0.0f;
        // Every row says which diagnostics the run had.
        std::string run_label;
        if (!contest_slack.empty()) {
            run_label += " [slack " + std::to_string(contest_slack[0]) + " " + std::to_string(contest_slack[1]) + " " +
                         std::to_string(contest_slack[2]) + " " + std::to_string(contest_slack[3]) + "]";
        }
        if (contest_sync) run_label += " [sync]";
        struct Layout {
            uint64_t elements;
            int rows, cols, ld;
            int64_t stride;
        };
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups == 1 || (c.groups == c.c_in && c.c_out == c.c_in)) continue;
            const int groups = static_cast<int>(c.groups), cg = static_cast<int>(c.c_in / c.groups), c_in = static_cast<int>(c.c_in);
            const int n = static_cast<int>(c.r * (c.c_out / c.groups)), rows = static_cast<int>(trial_rows);
            const uint64_t urows = trial_rows, ug = c.groups;
            const Layout x_blocks{urows * c.c_in, rows, cg, c_in, cg}, x_dense{ug * urows * cg, rows, cg, cg, static_cast<int64_t>(urows) * cg};
            const Layout p_blocks{urows * ug * n, rows, n, groups * n, n}, p_dense{ug * urows * n, rows, n, n, static_cast<int64_t>(urows) * n};
            const Layout w{ug * cg * n, cg, n, n, static_cast<int64_t>(cg) * n};
            Layout a = x_blocks, b = w, d = p_blocks;
            bool transpose_a = false, transpose_b = false;
            if (trial == "blocks_blocks" || trial == "loop") {
            } else if (trial == "blocks_dense") {
                d = p_dense;
            } else if (trial == "dense_blocks") {
                a = x_dense;
            } else if (trial == "dense_dense") {
                a = x_dense;
                d = p_dense;
            } else if (trial == "dx_blocks" || trial == "dx_dense") {
                a = p_blocks;
                transpose_b = true;
                d = trial == "dx_blocks" ? x_blocks : x_dense;
            } else if (trial == "dw_blocks") {
                b = p_blocks;
                transpose_a = true;
                d = w;
            } else {
                std::fprintf(stderr, "unknown trial %s\n", trial.c_str());
                return 2;
            }
            const int d_rows = transpose_a ? a.cols : a.rows, inner = transpose_a ? a.rows : a.cols, d_cols = transpose_b ? b.rows : b.cols;
            for (DataType dtype : dtypes) {
                const auto row = [&](const char* stage, const std::string& text) {
                    const std::string note = std::string(stage) == "error" ? contestNote() : std::string();
                    out.row(format("ragged_group_trigger,%s,%s,%s,%lu,%s,%s%s%s", c.name.c_str(), dtypeName(dtype), trial.c_str(),
                                   static_cast<unsigned long>(urows), stage, text.c_str(), run_label.c_str(), note.c_str()));
                };
                const auto clean = [](std::string text) {
                    const size_t measured = text.find(" kernelTime:");
                    if (measured != std::string::npos) text.erase(measured);
                    for (char& ch : text) {
                        if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                    }
                    return text;
                };
                row("start", "");
                try {
                    const CublasMatrixMultiply::MatmulDataTypes types =
                        dtype == DataType::FP32 ? CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype, DataType::TF32)
                                                : CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype);
                    Tensor ta = randomTensor(dtype, {a.elements}, stream), tb = randomTensor(dtype, {b.elements}, stream);
                    Tensor td = randomTensor(dtype, {d.elements}, stream);
                    stream.synchronize();
                    const bool loop = trial == "loop";
                    // A group's operands: the whole batch's storage, or (loop) one group's span.
                    const auto span = [&](const Tensor& tensor, const Layout& layout, int group) {
                        if (!loop) return TensorSpan(tensor);
                        return TensorSpan(tensor, static_cast<uint64_t>(group) * layout.stride,
                                          static_cast<uint64_t>(layout.rows - 1) * layout.ld + layout.cols);
                    };
                    const CublasStridedBatchConfig batch =
                        loop ? CublasStridedBatchConfig::single() : CublasStridedBatchConfig::strided(groups, a.stride, b.stride, d.stride, d.stride);
                    // A group's blocks start inside the tensors: the least aligned group's pointers (the second's).
                    const CublasOperandAlignment alignment =
                        loop ? CublasKernel::operandAlignmentOf(span(ta, a, 1), span(tb, b, 1), span(td, d, 1), span(td, d, 1))
                             : CublasOperandAlignment{};
                    if (loop) {
                        mm.chooseOptimalMatrixMultiplyKernel(gpu, a.rows, a.cols, b.rows, b.cols, a.ld, b.ld, d.ld, transpose_a, transpose_b, types,
                                                             false, alignment);
                    } else {
                        mm.chooseOptimalStridedBatchedGemmKernel(gpu, a.rows, a.cols, b.rows, b.cols, a.ld, b.ld, d.ld, d.ld, transpose_a,
                                                                 transpose_b, false, types, batch);
                    }
                    CublasKernel kernel = mm.materializeSelectedGemmKernel(gpu, a.rows, a.cols, b.rows, b.cols, a.ld, b.ld, d.ld, d.ld, transpose_a,
                                                                           transpose_b, false, types, true, batch, alignment);
                    stream.synchronize();
                    row("contest", clean(kernel.toString(gpu)));
                    std::optional<Tensor> workspace;
                    const uint64_t workspace_bytes = kernel.getWorkspaceSizeInBytes(gpu);
                    if (workspace_bytes > 0) {
                        workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::UINT8, {workspace_bytes}));
                    }
                    for (int group = 0; group < (loop ? groups : 1); ++group) {
                        if (kernel.runWithoutChecks(span(ta, a, group), span(tb, b, group), span(td, d, group), span(td, d, group), workspace, &one,
                                                    &zero, stream) != CUBLAS_STATUS_SUCCESS) {
                            throw std::runtime_error("cuBLASLt returned a failure");
                        }
                    }
                    stream.synchronize();
                    row("run", "");
                    const std::vector<float> ha = hostValues(ta, stream), hb = hostValues(tb, stream), hd = hostValues(td, stream);
                    std::mt19937_64 rng(1880);
                    for (int sample = 0; sample < 64; ++sample) {
                        const uint64_t j = rng() % ug, i = rng() % d_rows, q = rng() % d_cols;
                        double sum = 0.0, magnitude = 0.0;
                        for (int k = 0; k < inner; ++k) {
                            const double av = ha[j * a.stride + (transpose_a ? static_cast<uint64_t>(k) * a.ld + i : i * a.ld + k)];
                            const double bv = hb[j * b.stride + (transpose_b ? q * b.ld + k : static_cast<uint64_t>(k) * b.ld + q)];
                            sum += av * bv;
                            magnitude += std::abs(av * bv);
                        }
                        const double got = hd[j * d.stride + i * d.ld + q];
                        if (!(std::abs(got - sum) <= 2e-2 * magnitude + 1e-3)) {
                            throw std::runtime_error(format("wrong result at group %lu row %lu column %lu: %g for %g", static_cast<unsigned long>(j),
                                                            static_cast<unsigned long>(i), static_cast<unsigned long>(q), got, sum));
                        }
                    }
                    row("ok", "");
                } catch (const std::exception& e) {
                    row("error", clean(e.what()));
                }
            }
        }
    }

    // ragged_group_guard: whether cuBLASLt stays inside the operands of the GEMMs by column group. Every candidate
    // algorithm of every row bucket's selection contest is launched once on operands that end --guard-bytes bytes
    // before unmapped address space (a tensor on whole pages whose shared tail page is unmapped for the probe), so a
    // read or a write further past an operand's end than that is a device fault, whatever the process's memory layout.
    // A Thor tensor has 128 readable bytes behind it; --guard-bytes=0 (the default) allows none.
    //   --trial=family   the form BucketedCublasGemm runs: the strided batch at every bucket from kMinStridedBatchRows
    //                    rows (smaller buckets multiply that many rows of padded copies, so they add nothing)
    //   --trial=batched  the strided batch at every bucket of --rows rows or more (--rows=8 is the positive control:
    //                    the batch under kMinStridedBatchRows rows is what faults)
    //   --trial=dense    the strided batch with the groups' matrices one after another instead of as column blocks
    //                    (what a gather of the input by group would give), at every bucket of --rows rows or more.
    //                    An ungrouped case runs too: its one GEMM (the channel-mixing GEMMs of an ungrouped layer)
    //   --trial=dense_in the inputs as in dense, the output as column blocks (planes and the input's gradient written
    //                    where the fold and the layer read them)
    //   --trial=heads    not the cases: attention-shaped batches, a [S, H*D] tensor's heads read as column blocks (the
    //                    layout a MATMUL over heads reads without a copy), S from 512 rows down to 8, H x D of 8 x 64,
    //                    16 x 64 and 16 x 128. Forms (--form): qk scores_h = Q_h K_h^T; pv out_h = P_h V_h, written as
    //                    column blocks; dv dV_h = P_h^T dO_h. Not bucketed: these are the plain MATMUL's strided batches.
    // The contests themselves do not run (ContestDiagnostics::stopAfterCandidates).
    // --form=fwd|dx|dw runs one of the three GEMMs (a fault ends the process, so a process a form). Buckets run largest
    // first. Rows: path,case,dtype,form,trial,rows,stage,text with stage start, ok (text: how many candidates ran) or
    // error (text: the guarded launch that faulted, or that the contest itself did after them).
    if (contains(paths, "ragged_group_guard")) {
        CublasMatrixMultiply& mm = CublasMatrixMultiply::instance();
        const float one = 1.0f, zero = 0.0f;
        if (!GuardedDeviceTensor::supported(gpu)) {
            std::fprintf(stderr, "ragged_group_guard needs CUDA virtual memory support\n");
            return 2;
        }
        const uint64_t quantum = CublasOperandAlignment::of(guard_bytes);
        if (trial == "heads") {
            for (DataType dtype : dtypes) {
                const CublasMatrixMultiply::MatmulDataTypes types =
                    dtype == DataType::FP32 ? CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype, DataType::TF32)
                                            : CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype);
                for (const std::pair<int, int> heads : {std::pair<int, int>{8, 64}, std::pair<int, int>{16, 64}, std::pair<int, int>{16, 128}}) {
                    const int h = heads.first, d = heads.second;
                    const std::string case_name = "heads_h" + std::to_string(h) + "_d" + std::to_string(d);
                    const uint64_t most = static_cast<uint64_t>(h) * 512 * 512 + static_cast<uint64_t>(512) * h * d;
                    GuardedDeviceTensor ga(dtype, most, gpu), gb(dtype, most, gpu), gd(dtype, most, gpu);
                    std::optional<Tensor> workspace;
                    std::string launch;
                    uint64_t ran = 0, skipped = 0;
                    bool in_guarded_launch = false;
                    CublasMatrixMultiply::contestDiagnosticsForTests().stopAfterCandidates = true;
                    CublasMatrixMultiply::contestDiagnosticsForTests().eachCandidate = [&](CublasKernel& kernel) {
                        const KernelRequirement r = kernel.getCublasKernelRequirement().kernelRequirement;
                        const uint64_t count = static_cast<uint64_t>(r.batchConfig.batchCount);
                        const auto storage = [&](int rows, int cols, int ld, int64_t stride) {
                            return (count - 1) * static_cast<uint64_t>(stride) + static_cast<uint64_t>(rows - 1) * static_cast<uint64_t>(ld) +
                                   static_cast<uint64_t>(cols);
                        };
                        const int d_rows = r.transposeA ? r.colsA : r.rowsA, d_cols = r.transposeB ? r.rowsB : r.colsB;
                        const TensorSpan a = ga.endingBefore(storage(r.rowsA, r.colsA, r.ldA, r.batchConfig.strideA), guard_bytes, quantum);
                        const TensorSpan b = gb.endingBefore(storage(r.rowsB, r.colsB, r.ldB, r.batchConfig.strideB), guard_bytes, quantum);
                        const TensorSpan o = gd.endingBefore(storage(d_rows, d_cols, r.ldD, r.batchConfig.strideD), guard_bytes, quantum);
                        if (!kernel.getAlgorithmAlignment().satisfiedBy(CublasKernel::operandAlignmentOf(a, b, o, o))) {
                            ++skipped;
                            return;
                        }
                        const uint64_t workspace_bytes = kernel.getWorkspaceSizeInBytes(gpu);
                        if (workspace_bytes > 0 && (!workspace.has_value() || workspace->getArraySizeInBytes() < workspace_bytes)) {
                            workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::UINT8, {workspace_bytes}));
                        }
                        launch = kernel.toString(gpu);
                        in_guarded_launch = true;
                        if (kernel.runWithoutChecks(a, b, o, o, workspace, &one, &zero, stream) != CUBLAS_STATUS_SUCCESS) {
                            in_guarded_launch = false;
                            ++skipped;
                            return;
                        }
                        stream.synchronize();
                        in_guarded_launch = false;
                        ++ran;
                    };
                    for (const char* form : {"qk", "pv", "dv"}) {
                        if (!guard_form.empty() && guard_form != form) continue;
                        for (const int rows : {512, 256, 128, 64, 32, 16, 8}) {
                            const auto row = [&](const char* stage, const std::string& text) {
                                out.row(format("ragged_group_guard,%s,%s,%s,heads,%d,%s,%s [guard %lu]", case_name.c_str(), dtypeName(dtype), form, rows,
                                               stage, text.c_str(), static_cast<unsigned long>(guard_bytes)));
                            };
                            row("start", "");
                            ran = skipped = 0;
                            launch.clear();
                            const int s_rows = rows, hd = h * d;
                            const int64_t ss = static_cast<int64_t>(s_rows) * s_rows;
                            try {
                                if (std::string(form) == "qk") {
                                    mm.chooseOptimalStridedBatchedGemmKernel(gpu, s_rows, d, s_rows, d, hd, hd, s_rows, s_rows, false, true, false, types,
                                                                             CublasStridedBatchConfig::strided(h, d, d, ss, ss));
                                } else if (std::string(form) == "pv") {
                                    mm.chooseOptimalStridedBatchedGemmKernel(gpu, s_rows, s_rows, s_rows, d, s_rows, hd, hd, hd, false, false, false, types,
                                                                             CublasStridedBatchConfig::strided(h, ss, d, d, d));
                                } else {
                                    mm.chooseOptimalStridedBatchedGemmKernel(gpu, s_rows, s_rows, s_rows, d, s_rows, hd, hd, hd, true, false, false, types,
                                                                             CublasStridedBatchConfig::strided(h, ss, d, d, d));
                                }
                                throw std::runtime_error("the contest ran: it was to stop after its candidates");
                            } catch (const CublasMatrixMultiply::ContestStopped&) {
                                stream.synchronize();
                                row("ok", format("%lu candidates ran; %lu not run", static_cast<unsigned long>(ran), static_cast<unsigned long>(skipped)));
                            } catch (const std::exception& e) {
                                std::string text = std::string(e.what()) +
                                                   (in_guarded_launch ? " | guarded launch of candidate " + std::to_string(ran + skipped + 1) + ": " + launch
                                                                      : " | not in a guarded launch: " + std::to_string(ran) + " guarded candidates had run");
                                const size_t measured = text.find(" kernelTime:");
                                if (measured != std::string::npos) text.erase(measured);
                                for (char& ch : text) {
                                    if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                                }
                                row("error", text);
                                std::fflush(nullptr);
                                std::_Exit(3);
                            }
                        }
                    }
                    CublasMatrixMultiply::contestDiagnosticsForTests().eachCandidate = nullptr;
                    CublasMatrixMultiply::contestDiagnosticsForTests().stopAfterCandidates = false;
                }
            }
        }
        const bool dense_output = trial == "dense";
        const bool dense_batches = dense_output || trial == "dense_in";
        const bool batched_everywhere = trial == "batched" || dense_batches;
        for (const RaggedCase& c : ragged_cases) {
            if (trial == "heads") break;
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups != 1 && c.groups == c.c_in && c.c_out == c.c_in) continue;
            // An ungrouped case has one GEMM and nothing to interleave: only the dense trial runs it.
            if (c.groups == 1 && !dense_output) continue;
            const uint64_t capacity = c.batch * c.max_row, groups = c.groups, cg = c.c_in / groups, n = c.r * (c.c_out / groups);
            const std::vector<uint64_t> buckets = makeRaggedMatmulCapacityBuckets(capacity);
            struct Form {
                const char* name;
                BucketedCublasGemmRowBinding binding;
                uint32_t cols_a, other;
                bool transpose_b;
            };
            const std::vector<Form> forms = {
                {"fwd", BucketedCublasGemmRowBinding::RowsA, static_cast<uint32_t>(cg), static_cast<uint32_t>(n), false},
                {"dx", BucketedCublasGemmRowBinding::RowsA, static_cast<uint32_t>(n), static_cast<uint32_t>(cg), true},
                {"dw", BucketedCublasGemmRowBinding::RowsAAndRowsB, static_cast<uint32_t>(cg), static_cast<uint32_t>(n), false},
            };
            for (DataType dtype : dtypes) {
                const CublasMatrixMultiply::MatmulDataTypes types =
                    dtype == DataType::FP32 ? CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype, DataType::TF32)
                                            : CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype);
                // Room for the widest operand at full capacity.
                const uint64_t most = capacity * groups * std::max(cg, n) + c.c_in * n;
                GuardedDeviceTensor ga(dtype, most, gpu), gb(dtype, most, gpu), gd(dtype, most, gpu);
                std::optional<Tensor> workspace;
                std::string launch;
                uint64_t ran = 0, skipped = 0;
                bool in_guarded_launch = false;
                CublasMatrixMultiply::contestDiagnosticsForTests().stopAfterCandidates = true;
                CublasMatrixMultiply::contestDiagnosticsForTests().eachCandidate = [&](CublasKernel& kernel) {
                    const KernelRequirement r = kernel.getCublasKernelRequirement().kernelRequirement;
                    const uint64_t count = static_cast<uint64_t>(r.batchConfig.batchCount);
                    const auto storage = [&](int rows, int cols, int ld, int64_t stride) {
                        return (count - 1) * static_cast<uint64_t>(stride) + static_cast<uint64_t>(rows - 1) * static_cast<uint64_t>(ld) + static_cast<uint64_t>(cols);
                    };
                    const int d_rows = r.transposeA ? r.colsA : r.rowsA, d_cols = r.transposeB ? r.rowsB : r.colsB;
                    const TensorSpan a = ga.endingBefore(storage(r.rowsA, r.colsA, r.ldA, r.batchConfig.strideA), guard_bytes, quantum);
                    const TensorSpan b = gb.endingBefore(storage(r.rowsB, r.colsB, r.ldB, r.batchConfig.strideB), guard_bytes, quantum);
                    const TensorSpan d = gd.endingBefore(storage(d_rows, d_cols, r.ldD, r.batchConfig.strideD), guard_bytes, quantum);
                    if (!kernel.getAlgorithmAlignment().satisfiedBy(CublasKernel::operandAlignmentOf(a, b, d, d))) {
                        ++skipped;
                        return;
                    }
                    const uint64_t workspace_bytes = kernel.getWorkspaceSizeInBytes(gpu);
                    if (workspace_bytes > 0 && (!workspace.has_value() || workspace->getArraySizeInBytes() < workspace_bytes)) {
                        workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::UINT8, {workspace_bytes}));
                    }
                    launch = kernel.toString(gpu);
                    in_guarded_launch = true;
                    if (kernel.runWithoutChecks(a, b, d, d, workspace, &one, &zero, stream) != CUBLAS_STATUS_SUCCESS) {
                        in_guarded_launch = false;
                        ++skipped;
                        return;
                    }
                    stream.synchronize();
                    in_guarded_launch = false;
                    ++ran;
                };
                for (const Form& f : forms) {
                    if (!guard_form.empty() && guard_form != f.name) continue;
                    const bool rows_of_both = f.binding == BucketedCublasGemmRowBinding::RowsAAndRowsB;
                    // Two groups give the shape of one group's matrices when the case has one group.
                    const BucketedCublasGemm::ColumnGroupGemm full = BucketedCublasGemm::columnGroupGemm(
                        capacity, f.binding, static_cast<uint32_t>(std::max<uint64_t>(groups, 2)), f.cols_a, f.other, f.transpose_b);
                    for (auto bucket_it = buckets.rbegin(); bucket_it != buckets.rend(); ++bucket_it) {
                        const uint64_t bucket = *bucket_it;
                        const bool single = groups == 1;
                        // The family runs the strided batch from kMinStridedBatchRows rows (and padded copies at a
                        // capacity under it, which read nothing of the operands' own).
                        if (!batched_everywhere && bucket < BucketedCublasGemm::kMinStridedBatchRows) continue;
                        if (batched_everywhere && bucket < trial_rows) continue;
                        const auto row = [&](const char* stage, const std::string& text) {
                            out.row(format("ragged_group_guard,%s,%s,%s,%s,%lu,%s,%s [guard %lu]", c.name.c_str(), dtypeName(dtype), f.name,
                                           groups == 1 ? "one_dense_gemm" : single ? "one_gemm_a_group" : dense_batches ? trial.c_str() : "batched", static_cast<unsigned long>(bucket), stage, text.c_str(),
                                           static_cast<unsigned long>(guard_bytes)));
                        };
                        row("start", "");
                        ran = skipped = 0;
                        launch.clear();
                        try {
                            BucketedCublasGemmShape shape = full.shape;
                            shape.rowsA = static_cast<int>(bucket);
                            if (rows_of_both) shape.rowsB = static_cast<int>(bucket);
                            CublasStridedBatchConfig batch = full.batchConfig;
                            if (dense_batches) {
                                // Every matrix is as wide as its leading dimension, and the next starts where it ends.
                                const int64_t rows = static_cast<int64_t>(bucket), cols_a = f.cols_a, other = f.other;
                                // dense_in keeps a packed-row output as column blocks (the filter gradient is dense anyway).
                                const bool blocks_out = !dense_output && !rows_of_both;
                                shape.ldA = shape.colsA;
                                shape.ldB = shape.colsB;
                                if (!blocks_out) shape.ldC = shape.ldD = static_cast<int>(other);
                                const int64_t stride_d = rows_of_both ? cols_a * other : blocks_out ? other : rows * other;
                                if (groups > 1) {
                                    batch = CublasStridedBatchConfig::strided(static_cast<int32_t>(groups), rows * cols_a,
                                                                              static_cast<int64_t>(shape.rowsB) * shape.colsB, stride_d, stride_d);
                                }
                            }
                            if (single) {
                                // The second group's pointers are the least aligned of the batch's.
                                const uint64_t element_bytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
                                const auto item = [&](int64_t stride) {
                                    return stride == 0 ? CublasOperandAlignment::MAX_BYTES
                                                       : CublasOperandAlignment::of(static_cast<uint64_t>(stride) * element_bytes);
                                };
                                const CublasOperandAlignment alignment =
                                    groups == 1 ? CublasOperandAlignment{}
                                                : CublasOperandAlignment{item(full.batchConfig.strideA), item(full.batchConfig.strideB),
                                                                         item(full.batchConfig.strideD), item(full.batchConfig.strideD)};
                                mm.chooseOptimalGemmKernel(gpu, shape.rowsA, shape.colsA, shape.rowsB, shape.colsB, shape.ldA, shape.ldB, shape.ldC,
                                                           shape.ldD, shape.transposeA, shape.transposeB, shape.transposeC, types, false, alignment);
                            } else {
                                mm.chooseOptimalStridedBatchedGemmKernel(gpu, shape.rowsA, shape.colsA, shape.rowsB, shape.colsB, shape.ldA,
                                                                         shape.ldB, shape.ldC, shape.ldD, shape.transposeA, shape.transposeB,
                                                                         shape.transposeC, types, batch);
                            }
                            throw std::runtime_error("the contest ran: it was to stop after its candidates");
                        } catch (const CublasMatrixMultiply::ContestStopped&) {
                            stream.synchronize();
                            row("ok", format("%lu candidates ran; %lu not run", static_cast<unsigned long>(ran), static_cast<unsigned long>(skipped)));
                        } catch (const std::exception& e) {
                            std::string text = std::string(e.what()) +
                                               (in_guarded_launch ? " | guarded launch of candidate " + std::to_string(ran + skipped + 1) + ": " + launch
                                                                  : " | not in a guarded launch: the contest itself; " + std::to_string(ran) +
                                                                        " guarded candidates had run");
                            const size_t measured = text.find(" kernelTime:");
                            if (measured != std::string::npos) text.erase(measured);
                            for (char& ch : text) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            row("error", text);
                            // The device context is gone: nothing more can run, and nothing can be freed.
                            std::fflush(nullptr);
                            std::_Exit(3);
                        }
                    }
                }
                CublasMatrixMultiply::contestDiagnosticsForTests().eachCandidate = nullptr;
                CublasMatrixMultiply::contestDiagnosticsForTests().stopAfterCandidates = false;
            }
        }
    }

    // ragged_group_buckets: a probe of the GEMMs by column group at every row bucket a layer builds
    // (BucketedCublasGemm's family for the case's capacity), largest first: the products (fwd), the input's gradient (dx)
    // and the filter's gradient (dw). For each bucket a row with mode "start" is written before anything runs, then the
    // selection contest, the selected kernel once on capacity-sized tensors, and a host check: sampled entries against
    // host sums and, for fwd and dx, every row past the bucket untouched. Then a row with the form as its mode and the
    // algorithm in stages, or an "error" row. A fault in cuBLASLt ends the process: the last "start" row names the
    // bucket. us is the contest's time in milliseconds here.
    if (contains(paths, "ragged_group_buckets")) {
        CublasMatrixMultiply& mm = CublasMatrixMultiply::instance();
        const float one = 1.0f, zero = 0.0f;
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups == 1 || (c.groups == c.c_in && c.c_out == c.c_in)) continue;
            const uint64_t capacity = c.batch * c.max_row, groups = c.groups, cg = c.c_in / groups, n = c.r * (c.c_out / groups);
            const std::vector<uint64_t> buckets = makeRaggedMatmulCapacityBuckets(capacity);
            for (DataType dtype : dtypes) {
                const CublasMatrixMultiply::MatmulDataTypes types =
                    dtype == DataType::FP32 ? CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype, DataType::TF32)
                                            : CublasMatrixMultiply::MatmulDataTypes(dtype, dtype, dtype, dtype);
                Tensor x = randomTensor(dtype, {capacity, c.c_in}, stream);
                Tensor w = randomTensor(dtype, {c.c_in, n}, stream);
                Tensor p = randomTensor(dtype, {capacity, groups * n}, stream);
                stream.synchronize();
                const std::vector<float> hx = hostValues(x, stream), hw = hostValues(w, stream), hp = hostValues(p, stream);
                struct Form {
                    const char* mode;
                    BucketedCublasGemmRowBinding binding;
                    uint32_t cols_a, other;
                    bool transpose_b;
                    const Tensor* a;
                    const Tensor* b;
                    std::vector<uint64_t> d_dims;
                };
                const std::vector<Form> forms = {
                    {"fwd", BucketedCublasGemmRowBinding::RowsA, static_cast<uint32_t>(cg), static_cast<uint32_t>(n), false, &x, &w, {capacity, groups * n}},
                    {"dx", BucketedCublasGemmRowBinding::RowsA, static_cast<uint32_t>(n), static_cast<uint32_t>(cg), true, &p, &w, {capacity, c.c_in}},
                    {"dw", BucketedCublasGemmRowBinding::RowsAAndRowsB, static_cast<uint32_t>(cg), static_cast<uint32_t>(n), false, &x, &p, {c.c_in, n}},
                };
                for (const Form& f : forms) {
                    if (!contains(modes, std::string(f.mode) == "fwd" ? std::string("fwd") : std::string("bwd"))) continue;
                    const bool rows_of_both = f.binding == BucketedCublasGemmRowBinding::RowsAAndRowsB;
                    const BucketedCublasGemm::ColumnGroupGemm full = BucketedCublasGemm::columnGroupGemm(
                        capacity, f.binding, static_cast<uint32_t>(groups), f.cols_a, f.other, f.transpose_b);
                    // What the output holds before each run, to see what a run leaves alone.
                    Tensor d0 = randomTensor(dtype, f.d_dims, stream);
                    Tensor d = randomTensor(dtype, f.d_dims, stream);
                    stream.synchronize();
                    const std::vector<float> hd0 = hostValues(d0, stream);
                    const uint64_t d_columns = f.d_dims[1];
                    for (auto bucket_it = buckets.rbegin(); bucket_it != buckets.rend(); ++bucket_it) {
                        const uint64_t bucket = *bucket_it;
                        const auto row = [&](const char* mode, double ms, const std::string& text) {
                            out.row(format("ragged_group_buckets,%s,%s,%s,none,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,%.2f,,,,,,,%s", c.name.c_str(),
                                           dtypeName(dtype), mode, f.mode, c.batch, c.c_in, c.c_out, c.r, c.dilation, c.groups, bucket, ms,
                                           text.c_str()));
                        };
                        row("start", 0.0, "");
                        try {
                            BucketedCublasGemmShape shape = full.shape;
                            shape.rowsA = static_cast<int>(bucket);
                            if (rows_of_both) shape.rowsB = static_cast<int>(bucket);
                            stream.synchronize();
                            const auto select_start = std::chrono::steady_clock::now();
                            mm.chooseOptimalStridedBatchedGemmKernel(gpu, shape.rowsA, shape.colsA, shape.rowsB, shape.colsB, shape.ldA, shape.ldB,
                                                                     shape.ldC, shape.ldD, shape.transposeA, shape.transposeB, false, types,
                                                                     full.batchConfig);
                            CublasKernel kernel = mm.materializeSelectedGemmKernel(gpu, shape.rowsA, shape.colsA, shape.rowsB, shape.colsB,
                                                                                   shape.ldA, shape.ldB, shape.ldC, shape.ldD, shape.transposeA,
                                                                                   shape.transposeB, false, types, true, full.batchConfig);
                            stream.synchronize();
                            const double select_ms =
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - select_start).count();
                            std::optional<Tensor> workspace;
                            const uint64_t workspace_bytes = kernel.getWorkspaceSizeInBytes(gpu);
                            if (workspace_bytes > 0) {
                                workspace = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu),
                                                   TensorDescriptor(DataType::UINT8, {workspace_bytes}));
                            }
                            d.copyFromAsync(d0, stream);
                            stream.synchronize();
                            if (kernel.runWithoutChecks(*f.a, *f.b, d, d, workspace, &one, &zero, stream) != CUBLAS_STATUS_SUCCESS) {
                                throw std::runtime_error("cuBLASLt returned a failure");
                            }
                            stream.synchronize();
                            const std::vector<float> hd = hostValues(d, stream);
                            // Rows past the bucket are untouched (the packed-row outputs).
                            if (!rows_of_both) {
                                for (uint64_t i = bucket * d_columns; i < hd.size(); ++i) {
                                    if (std::memcmp(&hd[i], &hd0[i], sizeof(float)) != 0) {
                                        throw std::runtime_error(format("row %lu column %lu, past the bucket, was written",
                                                                        static_cast<unsigned long>(i / d_columns),
                                                                        static_cast<unsigned long>(i % d_columns)));
                                    }
                                }
                            }
                            std::mt19937_64 rng(1879 + bucket);
                            for (int sample = 0; sample < 32; ++sample) {
                                const uint64_t j = rng() % groups;
                                double sum = 0.0, magnitude = 0.0, got = 0.0;
                                if (std::string(f.mode) == "fwd") {
                                    const uint64_t r = rng() % bucket, q = rng() % n;
                                    for (uint64_t k = 0; k < cg; ++k) {
                                        const double term = static_cast<double>(hx[r * c.c_in + j * cg + k]) * hw[(j * cg + k) * n + q];
                                        sum += term;
                                        magnitude += std::abs(term);
                                    }
                                    got = hd[r * groups * n + j * n + q];
                                } else if (std::string(f.mode) == "dx") {
                                    const uint64_t r = rng() % bucket, k = rng() % cg;
                                    for (uint64_t q = 0; q < n; ++q) {
                                        const double term = static_cast<double>(hp[r * groups * n + j * n + q]) * hw[(j * cg + k) * n + q];
                                        sum += term;
                                        magnitude += std::abs(term);
                                    }
                                    got = hd[r * c.c_in + j * cg + k];
                                } else {
                                    const uint64_t k = rng() % cg, q = rng() % n;
                                    for (uint64_t r = 0; r < bucket; ++r) {
                                        const double term = static_cast<double>(hx[r * c.c_in + j * cg + k]) * hp[r * groups * n + j * n + q];
                                        sum += term;
                                        magnitude += std::abs(term);
                                    }
                                    got = hd[(j * cg + k) * n + q];
                                }
                                if (!(std::abs(got - sum) <= 2e-2 * magnitude + 1e-3)) {
                                    throw std::runtime_error(format("wrong result in group %lu: %g for %g", static_cast<unsigned long>(j), got, sum));
                                }
                            }
                            std::string algorithm = kernel.toString(gpu);
                            const size_t measured = algorithm.find(" kernelTime:");
                            if (measured != std::string::npos) algorithm.erase(measured);
                            for (char& ch : algorithm) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            row(f.mode, select_ms, algorithm);
                        } catch (const std::exception& e) {
                            std::string reason = e.what();
                            for (char& ch : reason) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            row("error", 0.0, reason);
                        }
                    }
                }
            }
        }
    }

    // ragged_fold and ragged_unfold: the memory-bound halves of B1, the kernels around the GEMMs. Their rows have the
    // ragged columns; tbps counts the bytes a kernel reads and writes, and stages names the packet and the launch.
    //   ragged_fold        the GEMM's R tap planes summed into the output with the epilogue (RaggedForwardSpec::fold)
    //   ragged_fold_keep   the same, also storing the sums before the epilogue (training with an activation whose
    //                      derivative the output does not give)
    //   ragged_unfold_z    dP and dBias from dY, the derivative taken at that kept pre-activation
    //   ragged_unfold_y    the same with the derivative taken at the output, for epilogues that allow it
    //   ragged_unfold      for an epilogue without an activation
    // A convolution's forward on this path is a ragged_gemm fwd row plus a fold row; its backward a ragged_gemm bwd row
    // plus an unfold row (same case, dtype and lengths). The kernels depend on C_out and R alone, so a grouped case's
    // rows here are its own fold and unfold, reading and writing the planes by group.
    if (contains(paths, "ragged_fold") || contains(paths, "ragged_unfold")) {
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups != 1 && c.groups == c.c_in) continue;
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                Tensor bias = randomTensor(dtype, {c.c_out}, stream);
                Tensor dbias = randomTensor(DataType::FP32, {c.c_out}, stream);
                for (const std::string& epilogue : epilogues) {
                    const std::vector<Tensor> operands = epilogue != "none" ? std::vector<Tensor>{bias} : std::vector<Tensor>{};
                    std::vector<uint32_t> built;
                    for (uint32_t max_packet : max_packets) {
                        DirectConv1d::RaggedForwardSpec spec;
                        spec.input_dtype = spec.output_dtype = dtype;
                        spec.channels = c.c_out;
                        spec.kernel_width = static_cast<uint32_t>(c.r);
                        spec.dilation = static_cast<uint32_t>(c.dilation);
                        spec.pre_padding = static_cast<uint32_t>(c.dilation * (c.r - 1));
                        spec.epilogue = kernelEpilogue(epilogue, dtype);
                        spec.max_packet_elements = max_packet == 0 ? 8 : max_packet;
                        spec.fold = true;
                        // A grouped case's planes are laid by group, as its GEMM by column group writes them.
                        if (c.groups > 1) spec.fold_group_channels = c.c_out / c.groups;
                        const uint32_t packet = DirectConv1d::packetElements(spec);
                        if (std::find(built.begin(), built.end(), packet) != built.end()) continue;
                        built.push_back(packet);
                        const bool activation = !spec.epilogue.derivative.empty();

                        // The kernels asked for: the fold, the fold keeping its pre-activation, the unfold from each
                        // place its derivative can be taken at.
                        std::unique_ptr<RaggedDirectConv1dForward> fold, fold_keeping;
                        struct Unfold {
                            std::string path;
                            bool from_result;
                            std::unique_ptr<RaggedDirectConv1dUnfold> kernel;
                        };
                        std::vector<Unfold> unfolds;
                        if (contains(paths, "ragged_fold") && contains(modes, "fwd")) {
                            fold = std::make_unique<RaggedDirectConv1dForward>(spec, gpu);
                            if (activation) {
                                DirectConv1d::RaggedForwardSpec keeping = spec;
                                keeping.keep_preactivation = true;
                                fold_keeping = std::make_unique<RaggedDirectConv1dForward>(keeping, gpu);
                            }
                        }
                        if (contains(paths, "ragged_unfold") && contains(modes, "bwd")) {
                            DirectConv1d::RaggedUnfoldSpec unfold_spec;
                            unfold_spec.fold = spec;
                            unfolds.push_back(Unfold{activation ? "ragged_unfold_z" : "ragged_unfold", false,
                                                     std::make_unique<RaggedDirectConv1dUnfold>(unfold_spec, gpu)});
                            if (activation && !spec.epilogue.result_derivative.empty()) {
                                unfold_spec.derivative_from = DirectConv1d::DerivativeFrom::RESULT;
                                unfolds.push_back(Unfold{"ragged_unfold_y", true, std::make_unique<RaggedDirectConv1dUnfold>(unfold_spec, gpu)});
                            }
                        }

                        for (const std::string& mix : length_mixes) {
                            const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1813);
                            std::vector<uint64_t> host_offsets(c.batch + 1, 0);
                            for (uint64_t b = 0; b < c.batch; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                            const uint64_t active = host_offsets.back();
                            Tensor offsets = raggedOffsets(host_offsets, c.max_row, stream);
                            // The tensors hold exactly the active values: the kernels never touch more. A set is the
                            // planes (P or dP) and three value tensors: y, z and dY.
                            const uint64_t value_bytes = active * c.c_out * eb;
                            struct Set {
                                Tensor planes, y, z, dy;
                            };
                            std::vector<Set> sets;
                            for (size_t i = 0; i < instancesFor((c.r + 2) * value_bytes, l2_bytes); ++i) {
                                sets.push_back(Set{randomTensor(dtype, {active, c.r * c.c_out}, stream), randomTensor(dtype, {active, c.c_out}, stream),
                                                   randomTensor(dtype, {active, c.c_out}, stream), randomTensor(dtype, {active, c.c_out}, stream)});
                            }
                            stream.synchronize();
                            size_t next = 0;

                            // One kernel's rows, a row per tuning. describe() names the launch for the stages column.
                            const auto timeKernel = [&](auto& kernel, const std::string& path, const char* mode, uint64_t bytes,
                                                        const std::function<void()>& run, const std::function<std::string()>& describe) {
                                for (const Tuning& tuning : tunings) {
                                    kernel.setResidentGridMultiple(tuning.grid_multiple);
                                    if (!applyCap(kernel, tuning.sm_cap, run)) continue;
                                    const double us = medianMicroseconds(run, stream);
                                    const double host_us = hostMicroseconds(run, stream);
                                    const double tbps = static_cast<double>(bytes) / (us * 1e6);
                                    const std::string stages = describe();
                                    out.row(format("%s,%s,%s,%s,%s,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,%.2f,%.3f,,,%.1f,%.1f,%zu,%s", path.c_str(),
                                                   c.name.c_str(), dtypeName(dtype), mode, epilogue.c_str(), mix.c_str(), c.batch, c.c_in, c.c_out,
                                                   c.r, c.dilation, c.groups, active, us, tbps, host_us, kernel.compileMilliseconds(), sets.size(),
                                                   stages.c_str()));
                                    summary.push_back(format("%-17s %-16s %s %-9s %-7s: %9.2f us, %6.3f TB/s, host %.1f us, %s", path.c_str(),
                                                             c.name.c_str(), dtypeName(dtype), epilogue.c_str(), mix.c_str(), us, tbps, host_us,
                                                             stages.c_str()));
                                }
                            };
                            const auto describeLaunch = [&](const char* name, const auto& kernel, const std::string& more) {
                                const DirectConv1dLaunch launch = kernel.launchFor(active);
                                return format("%s(packet %u; %u registers; %u of %u blocks per SM; lanes of %u; %u blocks%s)", name, packet,
                                              kernel.registersPerThread(), kernel.blocksPerSm(), kernel.naturalBlocksPerSm(),
                                              launch.values_per_lane, launch.grid_blocks, more.c_str());
                            };

                            if (fold) {
                                timeKernel(
                                    *fold, "ragged_fold", "fwd", (c.r + 1) * value_bytes,
                                    [&]() {
                                        Set& set = sets[next++ % sets.size()];
                                        fold->run(set.planes, offsets, Tensor(), operands, set.y, active, c.batch, stream);
                                    },
                                    [&]() { return describeLaunch("Fold", *fold, ""); });
                            }
                            if (fold_keeping) {
                                timeKernel(
                                    *fold_keeping, "ragged_fold_keep", "fwd", (c.r + 2) * value_bytes,
                                    [&]() {
                                        Set& set = sets[next++ % sets.size()];
                                        fold_keeping->runKeeping(set.planes, offsets, operands, set.y, set.z, active, c.batch, stream);
                                    },
                                    [&]() { return describeLaunch("Fold", *fold_keeping, "; keeps z"); });
                            }
                            for (Unfold& unfold : unfolds) {
                                RaggedDirectConv1dUnfold& kernel = *unfold.kernel;
                                // Scratch for the largest launch the tunings make of it.
                                uint64_t scratch_elements = 0;
                                for (const Tuning& tuning : tunings) {
                                    kernel.setResidentGridMultiple(tuning.grid_multiple);
                                    scratch_elements = std::max(scratch_elements, kernel.maxScratchElements());
                                }
                                Tensor scratch;
                                if (scratch_elements > 0) scratch = randomTensor(DataType::FP32, {scratch_elements}, stream);
                                const uint64_t bytes = (c.r + 1 + (kernel.takesDerivative() ? 1 : 0)) * value_bytes;
                                timeKernel(
                                    kernel, unfold.path, "bwd", bytes,
                                    [&]() {
                                        Set& set = sets[next++ % sets.size()];
                                        kernel.run(unfold.from_result ? set.y : set.z, set.dy, offsets, operands, set.planes, dbias, scratch, active,
                                                   c.batch, stream);
                                    },
                                    [&]() {
                                        return describeLaunch("Unfold", kernel,
                                                              format("; %lu sets of sums, %.2f MiB of scratch", kernel.sumSets(active),
                                                                     static_cast<double>(kernel.scratchElements(active)) * 4.0 / 1048576.0));
                                    });
                            }
                        }
                    }
                }
            }
        }
    }

    std::printf("\n# summary\n");
    for (const std::string& line : summary) std::printf("%s\n", line.c_str());
    if (out.csv != nullptr) std::fclose(out.csv);
    return 0;
}

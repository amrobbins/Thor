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
//                       form DirectConv1d::preferredTaps picks; --taps=gather,window,walk times each. Gather past
//                       DirectConv1d::kMaxKernelWidth taps is the wide form (DirectConv1d::isWide), named by_tap.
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
// --layer-gradients=all,nodx,nodw adds, on the ragged cases of --paths=layer, the layer's backward with some of its
// gradients: rows of mode bwd_nodx (dW and dBias) and bwd_nodw (dX), which show what a backward's launches cost apart.
// --paths=layer times the equations the Convolution1d layer builds for the cases its rule sends to the direct kernels
// (rule T: depthwise, and dense groups of up to 8 channels in and out with at most 28 taps, channels times kernel width;
// through Expression::directConv1d / RaggedExpression::directConv1d, bias and activation fused), with the dense and
// ragged columns below; rows layer_dense and layer_ragged. They should equal the direct paths' rows; stamp_ms is the
// layer's cold stamp. --epilogues takes bias_gelu too.
// --paths=ragged_gemm times the GEMMs of channel mixing on packed ragged values done as X x W for every tap at once
// (the redo plan's engine B1, described where it is timed), with the ragged columns; the mixing cases of the ragged cases.
// Its rows name the compute type in the path column: ragged_gemm_bf16, ragged_gemm_fp32 and ragged_gemm_tf32; a
// _native suffix marks the rows that start from the layer's [C_out, C_in, R] filter.
// --paths=ragged_group_gemm times the same for the grouped cases of the ragged cases (groups other than 1, not depthwise)
// as a GEMM by group over column blocks of the packed values, described where it is timed.
// --paths=ragged_mix_chunked [--plane-cap-mib=rule[,N...]] [--chunk-taps=N[,N...]] times that convolution with its taps
// in chunks, so that the tap planes stay under a cap (RaggedMixConv1d.h; described where it is timed).
// --gemm-compute=storage[,fp32] is the compute dtype of the mixing GEMMs of ragged_mix and ragged_mix_chunked on 16-bit
// values: storage is the values' own (what an expression resolves and the layer runs: cuBLASLt's 32F_FAST_16BF for
// BF16, 32F_FAST_16F for FP16), fp32 is cuBLASLt's 32F on the same operands. The last column names it (gemm ...).
// FP32 values compute on TF32 either way and are timed once.
// --contests=N (ragged_mix_chunked) builds each convolution N times, forgetting the GEMM selections before each build so
// that every build holds its contests anew, and times each: how the selected kernels and the time they give vary from
// contest to contest. Every ragged_mix_chunked row names the kernels its GEMMs run (after "picks").
// --gemm-contest=reuse[,cold] (ragged_mix_chunked): reuse tells the GEMMs' contests which operands are the same memory
// on every launch (CublasOperandReuse; what the classes do), cold holds them on cold operands
// (RaggedMixConv1dSpec::cold_gemm_contests). The last column names it (operands reused / operands cold).
// --paths=ragged_group_blocks times those GEMMs straight on cuBLASLt with every packed operand, the outputs too, as
// column blocks of its rows and only the active rows multiplied, described where it is timed.
// --paths=ragged_fold times the kernel that finishes that forward: the GEMM's tap planes summed into the output, with
// the epilogue (RaggedForwardSpec::fold), and the same keeping its pre-activation. --paths=ragged_unfold times the
// kernel that starts the backward: the tap planes' gradient and the bias gradient from dY. --max-packet,
// --grid-multiple and --blocks-per-sm apply to both. --paths=ragged_filter times the filter's copy to the GEMM's layout
// and back.
// --paths=ragged_mix times those two as the layer runs them: one equation, RaggedExpression::mixConv1d (the GEMM
// into tap planes, then the fold with the bias and the activation), which the plan joins into one stage that runs the
// taps in chunks by the rule (RaggedMixConv1d.h); the stages column shows it (DirectConv1d, no Matmul). The
// mixing and grouped cases of the ragged cases with the same columns, so a row compares with the ragged row of its case, dtype,
// mode, epilogue and lengths, and with the ragged_mix_chunked row at --plane-cap-mib=rule, the same classes without
// the plan. The backward is the unfold and the GEMM's own two gradients, joined the same way. Where the result does not
// give the epilogue's derivative (bias_gelu), the forward stamped with a backward also stores the fold's
// pre-activation: its bwd rows are followed by fwd_keep rows, that training forward, to set against the fwd rows
// (the forward alone, which stores none). FP32 values compute on TF32 tensor cores, as a convolution may.
// The library path is timed only when asked for (--paths=dense): cuDNN's contests make it slow to stamp.
//   dense   Expression::conv1d on [N, C, W] (NCW): a reshape to [N, C, 1, W] and one cuDNN convolution.
//   Modes: fwd; bwd (the data and the filter gradient). Its columns: active is N x W_out; width is W_out; tflops is
//   useful multiply-adds x 2 / us; stamp_ms is the first stamp with an empty convolution-selection cache; stages is
//   the plan's stage kinds.
// --cudnn-graph=auto[,off,always] stamps the dense rows with cuDNN's CUDA graph replay as the library chooses it (rows
// dense: a graph for plans that queue 20 us or more), off (rows dense_nograph) or for every plan (rows dense_graph):
// THOR_CONVOLUTION_CUDA_GRAPH unset, 0 or 1 at stamp (ConvolutionStage.h). The _n1 and _n2 grouped cases are the
// grouped mixing cases at batch 1 and 2, where cuDNN's per-group host time is the floor.
// --paths=dense_fused measures cuDNN's fused convolution + bias + activation (CudnnFusedConv1dProbe.h) on the dense
// cases: rows dense_fused, one per case, dtype, epilogue (not none), layout (nchw, Thor's; nhwc, channels-last, for
// what that layout would get) and variant (infer: y only; train: z = conv + bias kept too). conv_us is the convolution
// alone and fused_us the fused graph, both the winner of Thor's plan contest on rotating (cold) operands, as a stamped
// convolution's contest times them; host_us is the fused winner's host time to queue one run. thor_us is the forward the
// Convolution1d layer runs today, timed as the dense rows are (cold operands): the direct kernels where the layer's rule
// takes the case (thor_engine direct: depthwise, small groups), else cuDNN's convolution then Thor's bias + activation
// kernel (thor_engine cudnn). The nhwc rows run on NWC copies of the operands (Expression::transpose); xt_us and yt_us are those
// transposes' times (x in, y out), what transposing around a channels-last convolution would add. max_abs_err compares
// the fused result with Thor's, transposed back for nhwc; max_abs_y is Thor's largest |y|. plans and candidates are what
// cuDNN listed and what built; a graph no engine takes is a row with supported 0 and the reason.
// --paths=dense_fused_bwd measures cuDNN's gradients on the same cases and layouts (CudnnFusedConv1dProbe.h): rows
// dense_fused_bwd, op dgrad (dx from dy) and wgrad (dw from x and dy), whose thor_us is Thor's backward without an
// epilogue (both gradients, on the engine the layer's rule picks: thor_engine), and op dgrad_relu / dgrad_gelu (the activation's
// backward fused into the data gradient, dz = dy * act'(z) written too for the filter and bias gradients), whose thor_us
// is Thor's whole backward with that epilogue (dZ kernel, both gradients, the bias reduction). max_abs_err compares each
// gradient with Thor's (transposed back for nhwc); max_abs_ref is Thor's largest |value|; host_us as for dense_fused.
// --paths=dense_layout puts one training step of each dense case in three forms side by side (one row per case, dtype
// and epilogue), all on cold operands:
//   ncw    what the layer runs today on [N, C, W]: the direct kernels or cuDNN (ncw_engine, the layer's rule) and Thor's
//          epilogue kernels. fwd (inference), train_fwd (the forward paired with a backward, with what it keeps), bwd
//          (dX, dW, dBias).
//   nhwc   cuDNN on [N, W, C]: the fused conv + bias + activation where an engine takes it (nhwc_fused_infer / _train),
//          else the convolution then Thor's epilogue on [N * W, C] (nwc_epilogue_fwd_us); the backward is Thor's
//          epilogue backward on [N * W, C] (dZ and dBias, nwc_epilogue_bwd_us; cuDNN fuses no activation backward,
//          log 14), cuDNN's dgrad of dZ and its wgrad. A ReLU forward for training keeps only y (the derivative reads
//          it); a GELU one keeps z. nhwc_host_us adds the three cuDNN winners' host times per step (a convolution that
//          queues 20 us or more replays as a CUDA graph, so it is not the step's floor).
//   nwc    Thor's own kernels on [N * W, C] with every row full: the ragged layer's path (nwc_engine: direct for
//          depthwise, gemm_fold otherwise), what a dense [N, W, C] layer would run. Stride 1 with causal or same
//          padding only (the ragged kernels keep each row's length); other cases leave these columns empty.
//   step = train_fwd + bwd in each form; fwd_tbps_* = (x + w + y bytes) / fwd; best_fwd and best_step name the fastest.
// --paths=dense_gemm times the GEMMs of a dense mixing convolution done as the ragged one is (W x X[n] into tap planes,
// a fold to finish), the dense cases the layer does not send to the direct kernels, beside the dense rows; described
// where it is timed. Rows dense_gemm_<compute>; the summary line adds the fold at 1.4 TB/s.
// The ragged rows' width and padded_us columns are 0.
//
// Usage: thor_conv1d_benchmark [--paths=direct,direct_dense[,layer,dense,dense_gemm,ragged,ragged_gemm,ragged_group_gemm,ragged_group_blocks,ragged_fold,ragged_unfold,ragged_filter,ragged_mix,dense_fused,dense_fused_bwd,dense_layout]] [--dtypes=bf16,fp32] [--epilogues=bias_relu[,none,bias_gelu]]
//            [--lengths=full,uniform,skewed,short[,tiny]] [--case=NAME[,NAME...]] [--taps=rule[,gather,window,walk]]
//            [--neighbors=rule[,recompute,shared]]
//            [--max-packet=rule[,N...]] [--steps=rule[,N...]] [--min-lane=0[,N...]] [--grid-multiple=1[,X...]]
//            [--blocks-per-sm=0[,N...|,tune]] [--plane-cap-mib=rule[,whole,N...]] [--chunk-taps=N[,N...]]
//            [--gemm-compute=storage[,fp32]] [--contests=N] [--gemm-contest=reuse[,cold]] [--modes=fwd,bwd] [--cudnn-graph=auto[,off,always]]
//            [--csv=FILE]

#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "DeepLearning/Implementation/Tensor/RaggedTensorDescriptor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/PlanTemporaryArena.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/CudnnFusedConv1dProbe.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/RaggedExpression.h"
#include "Utilities/Expression/RaggedMixConv1d.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernel.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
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

// A storage dtype with the compute dtype of its mixing GEMMs (--gemm-compute). FP32 values: TF32, once.
struct DTypeCompute {
    DataType dtype;
    std::optional<DataType> expression_compute;  // RaggedExpression::mixConv1d's compute_dtype (std::nullopt: resolved, the storage dtype)
    DataType gemm_compute;                       // RaggedMixConv1dSpec::gemm_compute_dtype
    std::string name;
};

std::vector<DTypeCompute> dtypeComputes(const std::vector<DataType>& dtypes, const std::vector<std::string>& gemm_computes) {
    std::vector<DTypeCompute> out;
    for (const DataType dtype : dtypes) {
        if (dtype == DataType::FP32) {
            out.push_back(DTypeCompute{dtype, DataType::TF32, DataType::TF32, "tf32"});
            continue;
        }
        for (const std::string& compute : gemm_computes) {
            if (compute == "storage") {
                out.push_back(DTypeCompute{dtype, std::nullopt, dtype, dtypeName(dtype)});
            } else if (compute == "fp32") {
                out.push_back(DTypeCompute{dtype, DataType::FP32, DataType::FP32, "fp32"});
            } else {
                throw std::invalid_argument("--gemm-compute takes storage and fp32.");
            }
        }
    }
    return out;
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

// A GPU tensor's values on the host (FP32, BF16 or FP16).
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
    } else if (gpu.getDataType() == DataType::FP16) {
        const uint16_t* raw = static_cast<const uint16_t*>(cpu.getMemPtr());
        for (size_t i = 0; i < values.size(); ++i) {
            // IEEE binary16: 1 sign, 5 exponent, 10 mantissa bits.
            const uint32_t sign = (raw[i] >> 15) & 1U, exponent = (raw[i] >> 10) & 0x1FU, mantissa = raw[i] & 0x3FFU;
            const float magnitude = exponent == 0    ? std::ldexp(static_cast<float>(mantissa), -24)
                                    : exponent == 31 ? (mantissa == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN())
                                                     : std::ldexp(static_cast<float>(mantissa | 0x400U), static_cast<int>(exponent) - 25);
            values[i] = sign != 0 ? -magnitude : magnitude;
        }
    } else {
        throw std::invalid_argument("hostValues: FP32, BF16 or FP16.");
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
    return timed;
}

// The activation of an epilogue name: none, bias_relu (bias then ReLU), bias_gelu (bias then GELU).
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

// Whether the Convolution1d layer runs a dense case on Thor's direct kernels (rule T, DirectConv1d::directKernelsPreferred):
// depthwise to kMaxKernelWidth taps, and groups of few channels and taps. Otherwise cuDNN.
bool layerTakesDirect(const DenseCase& c) {
    const uint64_t cg = c.c_in / c.groups, m = c.c_out / c.groups;
    if (cg == 1 && m == 1) return c.r <= DirectConv1d::kMaxKernelWidth;
    return cg <= DirectConv1d::kPreferredGroupChannels && m <= DirectConv1d::kPreferredGroupChannels &&
           std::max(cg, m) * c.r <= DirectConv1d::kPreferredGroupFilterTaps;
}

// Ragged causal conv1d: values [B*M, C_in], offsets [B+1], filter [C_out, C_in / groups, R], bias [C_out]. direct:
// RaggedExpression::directConv1d, as the layer builds a depthwise convolution (the only form there is).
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
        throw std::invalid_argument("the padded cuDNN path of ragged convolutions is gone: --paths=layer, ragged_mix");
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
            // A few values a row: a batch of a few dozen packed rows (not in the default mixes).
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
    std::vector<std::string> layer_gradients = {"all"};  // --layer-gradients: all, nodx, nodw
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::vector<std::string> epilogues = {"bias_relu"};
    std::vector<std::string> length_mixes = {"full", "uniform", "skewed", "short"};
    std::vector<std::string> only_cases;
    std::vector<std::string> tap_forms = {"rule"};
    std::vector<std::string> neighbor_forms = {"rule"};
    // 0: the rule (the ragged backward's DirectConv1d::preferredMaxPacketElements; 8 elsewhere).
    std::vector<uint32_t> max_packets = {0};
    // ragged_mix_chunked: the most the tap planes of one chunk may take at a row bucket's rows, in MiB. Negative: the
    // rule (half of the device's L2); 0: one chunk.
    std::vector<double> plane_caps_mib = {-1.0};
    // ragged_mix_chunked: when given, chunks of exactly these many taps at every bucket, in place of the caps.
    std::vector<uint32_t> chunk_taps_list;
    // ragged_mix, ragged_mix_chunked: the compute dtypes of the mixing GEMMs on 16-bit values (dtypeComputes).
    std::vector<std::string> gemm_computes = {"storage"};
    // ragged_mix_chunked: builds of each convolution, each after the GEMM selections are forgotten (1: built once, with
    // whatever selections the process already holds).
    uint32_t contests = 1;
    // ragged_mix_chunked: the operands of the GEMMs' contests: reuse (as the classes ask) or cold.
    std::vector<std::string> gemm_contests = {"reuse"};
    // 0: the rule (DirectConv1d::preferredValuesPerStep).
    std::vector<uint32_t> steps = {0};
    std::vector<uint32_t> min_lanes = {0};
    std::vector<double> grid_multiples = {1.0};
    // --blocks-per-sm=tune: the cap DirectConv1d's tuneBlocksPerSm picks by timing (a row only where it picks one).
    constexpr uint32_t kTuneCap = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> sm_caps = {0};
    std::string csv_path;
    std::vector<std::string> cudnn_graphs = {"auto"};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--paths=", 0) == 0) {
            paths = splitList(arg.substr(8));
        } else if (arg.rfind("--modes=", 0) == 0) {
            modes = splitList(arg.substr(8));
        } else if (arg.rfind("--layer-gradients=", 0) == 0) {
            layer_gradients = splitList(arg.substr(18));
            for (const std::string& gradients : layer_gradients) {
                if (gradients != "all" && gradients != "nodx" && gradients != "nodw") {
                    std::fprintf(stderr, "unknown --layer-gradients %s (all, nodx, nodw)\n", gradients.c_str());
                    return 2;
                }
            }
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
        } else if (arg.rfind("--plane-cap-mib=", 0) == 0) {
            plane_caps_mib.clear();
            for (const std::string& item : splitList(arg.substr(16)))
                plane_caps_mib.push_back(item == "rule" ? -1.0 : item == "whole" ? 0.0 : std::stod(item));
        } else if (arg.rfind("--chunk-taps=", 0) == 0) {
            chunk_taps_list.clear();
            for (const std::string& item : splitList(arg.substr(13))) chunk_taps_list.push_back(static_cast<uint32_t>(std::stoul(item)));
        } else if (arg.rfind("--gemm-compute=", 0) == 0) {
            gemm_computes = splitList(arg.substr(15));
        } else if (arg.rfind("--contests=", 0) == 0) {
            contests = std::max<uint32_t>(1, static_cast<uint32_t>(std::stoul(arg.substr(11))));
        } else if (arg.rfind("--gemm-contest=", 0) == 0) {
            gemm_contests = splitList(arg.substr(15));
            for (const std::string& item : gemm_contests) {
                if (item != "reuse" && item != "cold") {
                    std::fprintf(stderr, "--gemm-contest takes reuse and cold\n");
                    return 2;
                }
            }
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
        } else if (arg.rfind("--cudnn-graph=", 0) == 0) {
            cudnn_graphs = splitList(arg.substr(14));
            for (const std::string& setting : cudnn_graphs) {
                if (setting != "auto" && setting != "off" && setting != "always") {
                    std::fprintf(stderr, "--cudnn-graph takes auto, off and always.\n");
                    return 2;
                }
            }
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = arg.substr(6);
        } else {
            std::fprintf(stderr,
                         "usage: %s [--paths=direct,direct_dense[,layer,dense,dense_gemm,ragged,ragged_gemm,ragged_group_gemm,ragged_group_blocks,ragged_fold,ragged_unfold,ragged_filter,ragged_mix,dense_fused,dense_fused_bwd,dense_layout]] [--dtypes=bf16,fp16,fp32] [--epilogues=bias_relu[,none,bias_gelu]] "
                         "[--lengths=full,uniform,skewed,short[,tiny]] [--case=NAME[,NAME...]] [--taps=rule[,gather,window,walk]] "
                         "[--neighbors=rule[,recompute,shared]] "
                         "[--max-packet=rule[,N...]] [--steps=rule[,N...]] [--min-lane=0[,N...]] [--grid-multiple=1[,X...]] "
                         "[--blocks-per-sm=0[,N...|,tune]] [--plane-cap-mib=rule[,whole,N...]] [--chunk-taps=N[,N...]] "
                         "[--gemm-compute=storage[,fp32]] [--contests=N] [--gemm-contest=reuse[,cold]] [--modes=fwd,bwd] "
                         "[--cudnn-graph=auto[,off,always]] [--csv=FILE]\n",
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
    if (contains(paths, "ragged")) {
        std::fprintf(stderr, "--paths=ragged timed the padded cuDNN path of ragged convolutions, which is gone: use layer or ragged_mix\n");
        return 2;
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
        if (form != "rule" && form != "gather" && form != "window" && form != "walk") {
            std::fprintf(stderr, "unknown tap form %s\n", form.c_str());
            return 2;
        }
    }

    Output out;
    if (!csv_path.empty()) {
        out.csv = std::fopen(csv_path.c_str(), "w");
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
        // The grouped cases cuDNN keeps at batch 1 and 2: GPU time shrinks with N, cuDNN's per-group host time does not.
        {"grp_c512_g8_r3_causal_n1", 1, 512, 1024, 512, 3, 1, 1, 8, Padding::CAUSAL},
        {"grp_c512_g8_r3_causal_n2", 2, 512, 1024, 512, 3, 1, 1, 8, Padding::CAUSAL},
        {"grp_c1024_g64_r3_same_n1", 1, 1024, 2048, 1024, 3, 1, 1, 64, Padding::SAME},
        {"grp_c1024_g64_r3_same_n2", 2, 1024, 2048, 1024, 3, 1, 1, 64, Padding::SAME},
        {"grp_c1024_g32_r3_same_n1", 1, 1024, 2048, 1024, 3, 1, 1, 32, Padding::SAME},
        {"grp_c1024_g32_r3_same_n2", 2, 1024, 2048, 1024, 3, 1, 1, 32, Padding::SAME},
    };
    // Ragged: B rows of up to M values. The same convolutions as the dense causal cases.
    const std::vector<RaggedCase> ragged_cases = {
        {"dw_c1024_r4", 16, 2048, 1024, 1024, 4, 1, 1024},
        {"dw_c4096_r4", 8, 2048, 4096, 4096, 4, 1, 4096},
        // Depthwise past the 64 taps a strand holds: the wide kernels (--paths=layer), which read the filter by tap and
        // are bound by arithmetic. 768 channels at 128 and 65 taps on the wide mixing cases' batch, 63 taps beside them
        // on the kernels that hold their taps, and a larger batch.
        {"wide_dw_c768_r128", 4, 512, 768, 768, 128, 1, 768},
        {"wide_dw_c768_r65", 4, 512, 768, 768, 65, 1, 768},
        {"dw_c768_r63", 4, 512, 768, 768, 63, 1, 768},
        // The same batch at 16 to 56 taps, for the one-kernel backward against its two gradients as two launches
        // (--layer-gradients): at 63 taps the one kernel took 350 us in BF16 where dW alone and dX alone took 55 and 46.
        {"dw_c768_r16", 4, 512, 768, 768, 16, 1, 768},
        {"dw_c768_r24", 4, 512, 768, 768, 24, 1, 768},
        {"dw_c768_r32", 4, 512, 768, 768, 32, 1, 768},
        {"dw_c768_r40", 4, 512, 768, 768, 40, 1, 768},
        {"dw_c768_r48", 4, 512, 768, 768, 48, 1, 768},
        {"dw_c768_r56", 4, 512, 768, 768, 56, 1, 768},
        {"wide_dw_c512_r128_large", 16, 1024, 512, 512, 128, 1, 512},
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
        // Wider matrices and more taps.
        {"grp_c1024_g2_r3", 4, 1024, 1024, 1024, 3, 1, 2},
        {"grp_c2048_g8_r3", 4, 1024, 2048, 2048, 3, 1, 8},
        {"grp_c512_g8_r7", 16, 1024, 512, 512, 7, 1, 8},
        // Filters wider than the direct kernels' 64 taps, where the fold's and the unfold's taps are loops: a channel-mixing
        // one, and a wav2vec 2.0-style positional convolution (768 channels in 16 groups of 48, 128 taps). Their tap
        // planes are 128 times the output, so the batches are small.
        {"wide_c256_r128", 8, 512, 256, 256, 128, 1, 1},
        {"wide_c768_g16_r128", 4, 512, 768, 768, 128, 1, 16},
        // The same two convolutions at 7 to 63 taps: where, as the filter widens, the tap planes' traffic (written and
        // read once a tap) overtakes what the padded path pays to pack and unpack.
        {"width_c256_r7", 8, 512, 256, 256, 7, 1, 1},
        {"width_c256_r15", 8, 512, 256, 256, 15, 1, 1},
        {"width_c256_r31", 8, 512, 256, 256, 31, 1, 1},
        {"width_c256_r63", 8, 512, 256, 256, 63, 1, 1},
        {"width_c768_g16_r7", 4, 512, 768, 768, 7, 1, 16},
        {"width_c768_g16_r15", 4, 512, 768, 768, 15, 1, 16},
        {"width_c768_g16_r31", 4, 512, 768, 768, 31, 1, 16},
        {"width_c768_g16_r63", 4, 512, 768, 768, 63, 1, 16},
        // The same 768 channels in fewer, wider groups (96, 128 and 192 channels a group): where between 48 channels a
        // group, whose time is its tap planes', and ungrouped C 256, whose time is its GEMMs' arithmetic, chunking the
        // taps stops paying, forward and backward.
        {"width_c768_g8_r63", 4, 512, 768, 768, 63, 1, 8},
        {"width_c768_g6_r63", 4, 512, 768, 768, 63, 1, 6},
        {"width_c768_g4_r63", 4, 512, 768, 768, 63, 1, 4},
        {"wide_c768_g8_r128", 4, 512, 768, 768, 128, 1, 8},
        {"wide_c768_g6_r128", 4, 512, 768, 768, 128, 1, 6},
        {"wide_c768_g4_r128", 4, 512, 768, 768, 128, 1, 4},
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
            // QuartzNet's and Citrinet's widths, at the size their dense rows are timed at.
            {"dw_c512_r33_same", 32, 800, 512, 33, 1, true},   {"dw_c512_r51_same", 32, 800, 512, 51, 1, true},
            {"dw_c512_r63_same", 32, 800, 512, 63, 1, true},   {"dw_c512_r75_same", 32, 800, 512, 75, 1, true},
            {"dw_c512_r87_d2_same", 32, 800, 512, 87, 2, true}, {"dw_c512_r15_d2_same", 32, 800, 512, 15, 2, true},
            // Fewer taps, for walk taps' rule.
            {"dw_c512_r7_same", 32, 800, 512, 7, 1, true},     {"dw_c512_r15_same", 32, 800, 512, 15, 1, true},
            {"dw_c512_r23_same", 32, 800, 512, 23, 1, true},   {"dw_c512_r3_d2_same", 32, 800, 512, 3, 2, true},
            {"dw_c512_r3_d64_same", 32, 800, 512, 3, 64, true}, {"dw_c512_r7_d4_same", 32, 800, 512, 7, 4, true},
            {"dw_c512_r7_d16_same", 32, 800, 512, 7, 16, true},
            {"dw_c512_r39_same", 32, 800, 512, 39, 1, true},   {"dw_c512_r47_same", 32, 800, 512, 47, 1, true},
        };
        // A tap form on a spec: false where it does not cover the spec. "rule" is the caller's.
        const auto takeForm = [](DirectConv1d::RaggedForwardSpec& spec, const std::string& form) {
            spec.taps = form == "window" ? DirectConv1d::Taps::WINDOW : form == "walk" ? DirectConv1d::Taps::WALK : DirectConv1d::Taps::GATHER;
            if (form == "window") return DirectConv1d::windowTapsApply(spec);
            if (form == "walk") return DirectConv1d::walkTapsApply(spec);
            return true;
        };
        const auto formName = [](const DirectConv1d::RaggedForwardSpec& spec) -> std::string {
            if (DirectConv1d::isWide(spec)) return "by_tap";
            return spec.taps == DirectConv1d::Taps::WINDOW ? "window" : spec.taps == DirectConv1d::Taps::WALK ? "walk" : "gather";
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
                            if (form == "rule") {
                                spec.taps = DirectConv1d::preferredTaps(spec);
                            } else if (!takeForm(spec, form)) {
                                continue;
                            }
                            // Gather taps take one value per pass, but the wide form's at dilation 1.
                            const bool several = spec.taps != DirectConv1d::Taps::GATHER || (DirectConv1d::isWide(spec) && spec.dilation == 1);
                            spec.values_per_step = !several ? 1 : step == 0 ? DirectConv1d::preferredValuesPerStep(spec) : step;
                            const std::string taps = formName(spec);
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
                            // The filter by tap, which the wide form's run copies first.
                            Tensor by_tap = randomTensor(DataType::FP32, {std::max<uint64_t>(conv.scratchBytes() / sizeof(float), 1)}, stream);
                            stream.synchronize();
                            for (uint32_t min_lane : min_lanes) {
                                for (const Tuning& tuning : tunings) {
                                    const double grid_multiple = tuning.grid_multiple;
                                    conv.setMinValuesPerLane(min_lane);
                                    conv.setResidentGridMultiple(grid_multiple);
                                    const auto run = [&]() {
                                        Pair& pair = pairs[next++ % pairs.size()];
                                        conv.run(pair.x, offsets, filter, operands, pair.y, active, c.batch, stream, &by_tap);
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

                        // Backward: dY is the pair's y; dX gets tensors of its own. "rule" is the form the layer's
                        // backward takes.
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
                        std::vector<DirectConv1d::RaggedForwardSpec> backward_forms;
                        for (const std::string& form : tap_forms) {
                            DirectConv1d::RaggedBackwardSpec probe;
                            probe.forward = forward_spec;
                            if (form == "rule") {
                                probe.forward.taps = DirectConv1d::preferredTaps(probe);
                            } else if (!takeForm(probe.forward, form)) {
                                continue;
                            }
                            const auto same = [&](const DirectConv1d::RaggedForwardSpec& other) { return formName(other) == formName(probe.forward); };
                            if (std::none_of(backward_forms.begin(), backward_forms.end(), same)) backward_forms.push_back(probe.forward);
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
                        for (const DirectConv1d::RaggedForwardSpec& backward_form : backward_forms) {
                            const DirectConv1d::Taps taps = backward_form.taps;
                            const std::string taps_name = formName(backward_form);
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
                                    probe.forward = backward_form;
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
                                backward_spec.forward = backward_form;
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
                                            c.dilation, c.same_padding ? "same" : "causal", taps_name.c_str(), active, backward.packetElements(),
                                            variant.step, launch.values_per_lane, launch.grid_blocks, us, tbps, copy_us, copy_tbps, host_us,
                                            backward.compileMilliseconds(), pairs.size(), backward.residentBlocks(), backward.blocksPerSm(),
                                            backward.registersPerThread(), scratch_bytes / (1024.0 * 1024.0), launches));
                                        summary.push_back(format(
                                            "direct %-18s %s %-9s %-7s %-9s %-6s p%u s%u r%u: %9.2f us, %6.3f TB/s (copy %8.2f us, %6.3f TB/s), lanes of "
                                            "%u, %u blocks, %d launch%s, scratch %.1f KiB, host %.1f us",
                                            c.name.c_str(), dtypeName(dtype), epilogue.c_str(), mix.c_str(), name, taps_name.c_str(),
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

    if (contains(paths, "dense") || contains(paths, "dense_gemm") || contains(paths, "layer") || contains(paths, "ragged_gemm") ||
        contains(paths, "ragged_group_gemm") || contains(paths, "ragged_group_blocks") || contains(paths, "ragged_fold") || contains(paths, "ragged_unfold") || contains(paths, "ragged_filter") ||
        contains(paths, "ragged_mix") || contains(paths, "ragged_mix_chunked")) {
        out.row("path,case,dtype,mode,epilogue,lengths,n,c_in,c_out,r,dilation,groups,active,width,us,tbps,tflops,padded_us,"
                "host_us,stamp_ms,instances,stages");
    }

    // layer: the equations the Convolution1d layer builds for the cases rule T sends to the direct kernels (depthwise).
    for (const std::string& path : {std::string("dense"), std::string("layer")}) {
        const bool layer = path == "layer";
        if (!contains(paths, path)) continue;
        // The layer's rows are the direct kernels': no cuDNN, so no graph setting.
        const std::vector<std::string> graph_settings = layer ? std::vector<std::string>{"auto"} : cudnn_graphs;
        for (const DenseCase& c : dense_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            // The layer's rule (DirectConv1d::directKernelsPreferred): depthwise, and small groups of few taps.
            if (layer && !layerTakesDirect(c)) continue;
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
                        for (const std::string& graph_setting : graph_settings) {
                            const char* row_path = layer                       ? "layer_dense"
                                                   : graph_setting == "auto"   ? "dense"
                                                   : graph_setting == "off"    ? "dense_nograph"
                                                                               : "dense_graph";
                            // Read when the convolutions are stamped (timeInstances).
                            if (graph_setting == "auto") {
                                unsetenv("THOR_CONVOLUTION_CUDA_GRAPH");
                            } else {
                                setenv("THOR_CONVOLUTION_CUDA_GRAPH", graph_setting == "off" ? "0" : "1", 1);
                            }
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
                            summary.push_back(format("%-13s %-24s %s %s %-9s: %9.2f us, %6.3f TB/s, %7.2f TFLOP/s, host %.1f us, stamp %.0f ms",
                                                     row_path, c.name.c_str(), dtypeName(dtype), mode.c_str(), epilogue.c_str(),
                                                     timed.us, tbps, tflops, timed.host_us, timed.stamp_ms));
                        }
                        unsetenv("THOR_CONVOLUTION_CUDA_GRAPH");
                    }
                }
            }
        }
    }

    // dense_fused: cuDNN's conv + bias + activation graph against the convolution alone and Thor's two stages.
    if (contains(paths, "dense_fused")) {
        out.row("path,case,dtype,epilogue,layout,variant,supported,plans,candidates,conv_us,fused_us,fused_over_conv,thor_us,"
                "xt_us,yt_us,max_abs_err,max_abs_y,thor_engine,host_us,winner");
        for (const DenseCase& c : dense_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            const ConvolutionSpatial1d spatial = spatialFor(c.padding, c.w, c.r, c.stride, c.dilation);
            const uint64_t w_out = spatial.outputWidth(c.w, c.r);
            const uint64_t cg = c.c_in / c.groups;
            for (DataType dtype : dtypes) {
                try {
                    // Thor's NCW operands, and their NWC copies for the channels-last rows (Expression::transpose swaps the
                    // last two dims: [N, C, W] to [N, W, C], the filter's [C_out, C_g, R] to [C_out, R, C_g]).
                    const FusedEquation transpose =
                        FusedEquation::compile(Expression::outputs({{"out", Expression::input("in", dtype, dtype).transpose()}}).physicalOutputs(), gpu);
                    std::vector<StampedExecutionPlan> transpose_plans;
                    const auto transposed = [&](const Tensor& t) {
                        transpose_plans.push_back(transpose.stamp({{"in", t}}, stream));
                        transpose_plans.back().run();
                        stream.synchronize();
                        return transpose_plans.back().output("out");
                    };
                    const Tensor x = randomTensor(dtype, {c.n, c.c_in, c.w}, stream);
                    const Tensor w = randomTensor(dtype, {c.c_out, cg, c.r}, stream);
                    const Tensor b = randomTensor(dtype, {c.c_out}, stream);
                    Tensor y = randomTensor(dtype, {c.n, c.c_out, w_out}, stream);
                    Tensor z = randomTensor(dtype, {c.n, c.c_out, w_out}, stream);
                    const Tensor x_nwc = transposed(x);
                    const Tensor w_nwc = transposed(w);
                    Tensor y_nwc = randomTensor(dtype, {c.n, w_out, c.c_out}, stream);
                    Tensor z_nwc = randomTensor(dtype, {c.n, w_out, c.c_out}, stream);
                    // What transposing around a channels-last convolution would cost: x in, y out.
                    const size_t x_plan = transpose_plans.size() - 2;
                    const double xt_us = medianMicroseconds([&]() { transpose_plans[x_plan].runOn(stream); }, stream);
                    StampedExecutionPlan y_back = transpose.stamp({{"in", y_nwc}}, stream);
                    const double yt_us = medianMicroseconds([&]() { y_back.runOn(stream); }, stream);

                    CudnnFusedConv1dProbeSpec spec;
                    spec.n = c.n;
                    spec.c_in = c.c_in;
                    spec.width = c.w;
                    spec.c_out = c.c_out;
                    spec.kernel_width = c.r;
                    spec.groups = c.groups;
                    spec.spatial = spatial;
                    spec.dtype = dtype;
                    // The convolution alone in each layout, timed the way the fused graph is.
                    CudnnFusedConv1dProbeResult conv_alone[2];
                    for (const bool channels_last : {false, true}) {
                        spec.channels_last = channels_last;
                        spec.bias = false;
                        spec.activation = CudnnFusedConv1dActivation::NONE;
                        spec.keep_preactivation = false;
                        conv_alone[channels_last ? 1 : 0] = channels_last
                                                                ? probeCudnnFusedConv1d(spec, x_nwc, w_nwc, nullptr, y_nwc, nullptr, stream)
                                                                : probeCudnnFusedConv1d(spec, x, w, nullptr, y, nullptr, stream);
                    }
                    for (const std::string& epilogue : epilogues) {
                        if (epilogue == "none") continue;
                        // Thor's forward today: its time as the dense rows take it, and its result on these operands.
                        const FusedEquation thor = compileDense(dtype, spatial, c.groups, c.r, epilogue, layerTakesDirect(c), gpu);
                        const uint64_t eb = elementBytes(dtype);
                        const uint64_t bytes = (c.n * c.c_in * c.w + c.c_out * cg * c.r + c.n * c.c_out * w_out) * eb;
                        std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                        for (size_t i = 0; i < instancesFor(bytes, l2_bytes); ++i) {
                            input_sets.push_back({{"input", randomTensor(dtype, {c.n, c.c_in, c.w}, stream)},
                                                  {"filter", randomTensor(dtype, {c.c_out, cg, c.r}, stream)},
                                                  {"bias", randomTensor(dtype, {c.c_out}, stream)}});
                        }
                        stream.synchronize();
                        const double thor_us = timeInstances(thor, false, input_sets, stream, false).us;
                        StampedExecutionPlan thor_plan = thor.stamp({{"input", x}, {"filter", w}, {"bias", b}}, stream);
                        thor_plan.run();
                        const std::vector<float> thor_y = hostValues(thor_plan.output("output"), stream);
                        double max_abs_y = 0.0;
                        for (float v : thor_y) max_abs_y = std::max(max_abs_y, static_cast<double>(std::fabs(v)));

                        for (const bool channels_last : {false, true}) {
                            const char* layout = channels_last ? "nhwc" : "nchw";
                            spec.channels_last = channels_last;
                            const CudnnFusedConv1dProbeResult& conv = conv_alone[channels_last ? 1 : 0];
                            for (const bool train : {false, true}) {
                                spec.bias = true;
                                spec.activation =
                                    epilogue == "bias_gelu" ? CudnnFusedConv1dActivation::GELU : CudnnFusedConv1dActivation::RELU;
                                spec.keep_preactivation = train;
                                const CudnnFusedConv1dProbeResult fused =
                                    channels_last ? probeCudnnFusedConv1d(spec, x_nwc, w_nwc, &b, y_nwc, train ? &z_nwc : nullptr, stream)
                                                  : probeCudnnFusedConv1d(spec, x, w, &b, y, train ? &z : nullptr, stream);
                                double max_abs_err = -1.0;
                                if (fused.supported) {
                                    // The fused result against Thor's, both NCW.
                                    std::vector<float> fused_y;
                                    if (channels_last) {
                                        y_back.run();
                                        fused_y = hostValues(y_back.output("out"), stream);
                                    } else {
                                        fused_y = hostValues(y, stream);
                                    }
                                    max_abs_err = 0.0;
                                    for (size_t i = 0; i < fused_y.size(); ++i) {
                                        max_abs_err = std::max(max_abs_err, static_cast<double>(std::fabs(fused_y[i] - thor_y[i])));
                                    }
                                }
                                std::string reason = fused.supported ? fused.winner : fused.message;
                                for (char& ch : reason) {
                                    if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                                }
                                const double ratio = conv.supported && fused.supported ? fused.us / conv.us : 0.0;
                                out.row(format("dense_fused,%s,%s,%s,%s,%s,%d,%lld,%zu,%.2f,%.2f,%.3f,%.2f,%.2f,%.2f,%.4g,%.4g,%s,%.1f,%s",
                                               c.name.c_str(), dtypeName(dtype), epilogue.c_str(), layout, train ? "train" : "infer",
                                               fused.supported ? 1 : 0, static_cast<long long>(fused.plans), fused.candidates,
                                               conv.supported ? conv.us : 0.0, fused.supported ? fused.us : 0.0, ratio, thor_us,
                                               channels_last ? xt_us : 0.0, channels_last ? yt_us : 0.0, max_abs_err, max_abs_y,
                                               layerTakesDirect(c) ? "direct" : "cudnn", fused.supported ? fused.host_us : 0.0,
                                               reason.c_str()));
                                summary.push_back(format("%-12s %-26s %s %-9s %s %-5s: conv %9.2f us, fused %9.2f us (%5.3f), Thor %9.2f us, "
                                                         "err %.3g%s",
                                                         "dense_fused", c.name.c_str(), dtypeName(dtype), epilogue.c_str(), layout,
                                                         train ? "train" : "infer", conv.supported ? conv.us : 0.0,
                                                         fused.supported ? fused.us : 0.0, ratio, thor_us, max_abs_err,
                                                         fused.supported ? "" : (" (" + fused.message + ")").c_str()));
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    std::printf("# dense_fused %s %s: %s\n", c.name.c_str(), dtypeName(dtype), e.what());
                }
            }
        }
    }

    // dense_fused_bwd: cuDNN's data and filter gradients in both layouts, and the activation's backward fused into the
    // data gradient, against Thor's backward.
    if (contains(paths, "dense_fused_bwd")) {
        out.row("path,case,dtype,epilogue,layout,op,supported,plans,candidates,us,thor_us,max_abs_err,max_abs_ref,thor_engine,host_us,winner");
        for (const DenseCase& c : dense_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            const ConvolutionSpatial1d spatial = spatialFor(c.padding, c.w, c.r, c.stride, c.dilation);
            const uint64_t w_out = spatial.outputWidth(c.w, c.r);
            const uint64_t cg = c.c_in / c.groups;
            const std::vector<uint64_t> x_dims = {c.n, c.c_in, c.w};
            const std::vector<uint64_t> w_dims = {c.c_out, cg, c.r};
            const std::vector<uint64_t> y_dims = {c.n, c.c_out, w_out};
            for (DataType dtype : dtypes) {
                try {
                    const FusedEquation transpose =
                        FusedEquation::compile(Expression::outputs({{"out", Expression::input("in", dtype, dtype).transpose()}}).physicalOutputs(), gpu);
                    std::vector<StampedExecutionPlan> transpose_plans;
                    // A transposed copy of t (the last two dims swapped), run now.
                    const auto transposed = [&](const Tensor& t) {
                        transpose_plans.push_back(transpose.stamp({{"in", t}}, stream));
                        transpose_plans.back().run();
                        stream.synchronize();
                        return transpose_plans.back().output("out");
                    };
                    const auto swapLast = [](std::vector<uint64_t> dims) {
                        std::swap(dims[1], dims[2]);
                        return dims;
                    };
                    const Tensor x = randomTensor(dtype, x_dims, stream);
                    const Tensor w = randomTensor(dtype, w_dims, stream);
                    const Tensor b = randomTensor(dtype, {c.c_out}, stream);
                    const Tensor dy = randomTensor(dtype, y_dims, stream);
                    const Tensor x_nwc = transposed(x);
                    const Tensor w_nwc = transposed(w);
                    const Tensor dy_nwc = transposed(dy);

                    // Thor's references: the backward without an epilogue (both gradients), and its time.
                    const auto thorBackward = [&](const std::string& epilogue) {
                        const FusedEquation forward = compileDense(dtype, spatial, c.groups, c.r, epilogue, layerTakesDirect(c), gpu);
                        std::vector<std::string> wrt = {"input", "filter"};
                        if (epilogue != "none") wrt.push_back("bias");
                        return forward.compileBackward(wrt, std::string("doutput"));
                    };
                    const auto thorInputs = [&](const std::string& epilogue, const Tensor& xi, const Tensor& wi, const Tensor& dyi) {
                        std::unordered_map<std::string, Tensor> inputs = {{"input", xi}, {"filter", wi}, {"doutput", dyi}};
                        if (epilogue != "none") inputs.emplace("bias", b);
                        return inputs;
                    };
                    const auto thorTime = [&](const FusedEquation& backward, const std::string& epilogue) {
                        const uint64_t eb = elementBytes(dtype);
                        const uint64_t bytes = (2 * c.n * c.c_in * c.w + 2 * c.c_out * cg * c.r + c.n * c.c_out * w_out) * eb;
                        std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                        for (size_t i = 0; i < instancesFor(bytes, l2_bytes); ++i) {
                            input_sets.push_back(thorInputs(epilogue, randomTensor(dtype, x_dims, stream), randomTensor(dtype, w_dims, stream),
                                                            randomTensor(dtype, y_dims, stream)));
                        }
                        stream.synchronize();
                        return timeInstances(backward, true, input_sets, stream, false).us;
                    };
                    const auto maxAbs = [](const std::vector<float>& values) {
                        double m = 0.0;
                        for (float v : values) m = std::max(m, static_cast<double>(std::fabs(v)));
                        return m;
                    };
                    const auto maxAbsDiff = [](const std::vector<float>& a, const std::vector<float>& b2) {
                        double m = 0.0;
                        for (size_t i = 0; i < a.size() && i < b2.size(); ++i) m = std::max(m, static_cast<double>(std::fabs(a[i] - b2[i])));
                        return m;
                    };
                    const auto row = [&](const std::string& epilogue, bool channels_last, const char* op, const CudnnFusedConv1dProbeResult& r,
                                         double thor_us, double err, double ref) {
                        std::string reason = r.supported ? r.winner : r.message;
                        for (char& ch : reason) {
                            if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                        }
                        out.row(format("dense_fused_bwd,%s,%s,%s,%s,%s,%d,%lld,%zu,%.2f,%.2f,%.4g,%.4g,%s,%.1f,%s", c.name.c_str(),
                                       dtypeName(dtype), epilogue.c_str(), channels_last ? "nhwc" : "nchw", op, r.supported ? 1 : 0,
                                       static_cast<long long>(r.plans), r.candidates, r.supported ? r.us : 0.0, thor_us, err, ref,
                                       layerTakesDirect(c) ? "direct" : "cudnn", r.supported ? r.host_us : 0.0, reason.c_str()));
                        summary.push_back(format("%-16s %-26s %s %-9s %s %-10s: %9.2f us, Thor %9.2f us, err %.3g%s", "dense_fused_bwd",
                                                 c.name.c_str(), dtypeName(dtype), epilogue.c_str(), channels_last ? "nhwc" : "nchw", op,
                                                 r.supported ? r.us : 0.0, thor_us, err, r.supported ? "" : (" (" + r.message + ")").c_str()));
                    };

                    const FusedEquation thor_plain = thorBackward("none");
                    const double thor_plain_us = thorTime(thor_plain, "none");
                    Instance thor_plain_run = stampInstance(thor_plain, true, thorInputs("none", x, w, dy), stream);
                    thor_plain_run.plan.run();
                    const std::vector<float> thor_dx = hostValues(thor_plain_run.plan.output("input_grad"), stream);
                    const std::vector<float> thor_dw = hostValues(thor_plain_run.plan.output("filter_grad"), stream);

                    CudnnFusedConv1dProbeSpec spec;
                    spec.n = c.n;
                    spec.c_in = c.c_in;
                    spec.width = c.w;
                    spec.c_out = c.c_out;
                    spec.kernel_width = c.r;
                    spec.groups = c.groups;
                    spec.spatial = spatial;
                    spec.dtype = dtype;
                    for (const bool channels_last : {false, true}) {
                        spec.channels_last = channels_last;
                        spec.bias = false;
                        spec.keep_preactivation = false;
                        spec.activation = CudnnFusedConv1dActivation::NONE;
                        const Tensor& xl = channels_last ? x_nwc : x;
                        const Tensor& wl = channels_last ? w_nwc : w;
                        const Tensor& dyl = channels_last ? dy_nwc : dy;
                        Tensor dx = randomTensor(dtype, channels_last ? swapLast(x_dims) : x_dims, stream);
                        Tensor dw = randomTensor(dtype, channels_last ? swapLast(w_dims) : w_dims, stream);
                        Tensor z = randomTensor(dtype, channels_last ? swapLast(y_dims) : y_dims, stream);
                        Tensor dz = randomTensor(dtype, channels_last ? swapLast(y_dims) : y_dims, stream);
                        // Back to NCW for the comparisons.
                        const auto ncwValues = [&](const Tensor& t) { return hostValues(channels_last ? transposed(t) : t, stream); };

                        const CudnnFusedConv1dProbeResult dgrad = probeCudnnConv1dBackwardData(spec, dyl, nullptr, wl, dx, nullptr, stream);
                        row("none", channels_last, "dgrad", dgrad, thor_plain_us, dgrad.supported ? maxAbsDiff(ncwValues(dx), thor_dx) : -1.0,
                            maxAbs(thor_dx));
                        const CudnnFusedConv1dProbeResult wgrad = probeCudnnConv1dBackwardFilter(spec, xl, dyl, dw, stream);
                        row("none", channels_last, "wgrad", wgrad, thor_plain_us, wgrad.supported ? maxAbsDiff(ncwValues(dw), thor_dw) : -1.0,
                            maxAbs(thor_dw));

                        // z = conv + bias for the activations' backward (the forward probe, no activation).
                        spec.bias = true;
                        const CudnnFusedConv1dProbeResult z_run = probeCudnnFusedConv1d(spec, xl, wl, &b, z, nullptr, stream);
                        spec.bias = false;
                        for (const std::string& epilogue : epilogues) {
                            if (epilogue == "none") continue;
                            const FusedEquation thor = thorBackward(epilogue);
                            const double thor_us = thorTime(thor, epilogue);
                            Instance thor_run = stampInstance(thor, true, thorInputs(epilogue, x, w, dy), stream);
                            thor_run.plan.run();
                            const std::vector<float> thor_act_dx = hostValues(thor_run.plan.output("input_grad"), stream);
                            spec.activation = epilogue == "bias_gelu" ? CudnnFusedConv1dActivation::GELU : CudnnFusedConv1dActivation::RELU;
                            CudnnFusedConv1dProbeResult fused;
                            if (z_run.supported) {
                                fused = probeCudnnConv1dBackwardData(spec, dyl, &z, wl, dx, &dz, stream);
                            } else {
                                fused.message = "no z: " + z_run.message;
                            }
                            row(epilogue, channels_last, epilogue == "bias_gelu" ? "dgrad_gelu" : "dgrad_relu", fused, thor_us,
                                fused.supported ? maxAbsDiff(ncwValues(dx), thor_act_dx) : -1.0, maxAbs(thor_act_dx));
                            spec.activation = CudnnFusedConv1dActivation::NONE;
                        }
                    }
                } catch (const std::exception& e) {
                    std::printf("# dense_fused_bwd %s %s: %s\n", c.name.c_str(), dtypeName(dtype), e.what());
                }
            }
        }
    }

    // dense_layout: one training step of each dense case in three forms (described at the top): what the layer runs on
    // NCW today, cuDNN on NHWC, and Thor's own kernels on NWC (the ragged layer's path on full rows).
    if (contains(paths, "dense_layout")) {
        out.row("path,case,dtype,epilogue,ncw_engine,ncw_fwd_us,ncw_train_fwd_us,ncw_bwd_us,ncw_step_us,nhwc_fused_infer,"
                "nhwc_fused_train,nhwc_conv_us,nhwc_fwd_us,nhwc_train_fwd_us,nhwc_dgrad_us,nhwc_wgrad_us,nwc_epilogue_fwd_us,"
                "nwc_epilogue_bwd_us,nhwc_bwd_us,nhwc_step_us,nhwc_host_us,nwc_engine,nwc_fwd_us,nwc_train_fwd_us,nwc_bwd_us,"
                "nwc_step_us,fwd_tbps_ncw,fwd_tbps_nhwc,fwd_tbps_nwc,best_fwd,best_step");
        struct StepTimes {
            double fwd = 0.0;
            double train_fwd = 0.0;
            double bwd = 0.0;
            double step() const { return train_fwd + bwd; }
        };
        // Times a forward (inference), the forward a backward is paired with (or the inference one where the backward
        // needs none) and the backward, each on its own instances in rotation (cold). inputs() makes one instance's
        // forward inputs; the backward's also take a random doutput of dy_dims.
        const auto timeStep = [&](const FusedEquation& forward,
                                  const std::vector<std::string>& wrt,
                                  const std::function<std::unordered_map<std::string, Tensor>()>& inputs,
                                  const std::vector<uint64_t>& dy_dims,
                                  DataType dtype,
                                  uint64_t instance_bytes) {
            StepTimes times;
            std::vector<std::unordered_map<std::string, Tensor>> forward_sets, backward_sets;
            for (size_t i = 0; i < instancesFor(instance_bytes, l2_bytes); ++i) {
                forward_sets.push_back(inputs());
                std::unordered_map<std::string, Tensor> backward_set = forward_sets.back();
                backward_set.emplace("doutput", randomTensor(dtype, dy_dims, stream));
                backward_sets.push_back(std::move(backward_set));
            }
            stream.synchronize();
            times.fwd = timeInstances(forward, false, forward_sets, stream, false).us;
            const FusedEquation backward = forward.compileBackward(wrt, std::string("doutput"));
            times.bwd = timeInstances(backward, true, backward_sets, stream, false).us;
            times.train_fwd = backward.requiresForwardExecutionForBackward()
                                  ? timeInstances(backward, true, backward_sets, stream, false, /*time_paired_forward=*/true).us
                                  : times.fwd;
            return times;
        };
        const auto fastest = [](const std::vector<std::pair<const char*, double>>& options) {
            const char* name = "-";
            double best = std::numeric_limits<double>::infinity();
            for (const auto& [option, us] : options) {
                if (us > 0.0 && us < best) {
                    best = us;
                    name = option;
                }
            }
            return name;
        };
        for (const DenseCase& c : dense_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            const ConvolutionSpatial1d spatial = spatialFor(c.padding, c.w, c.r, c.stride, c.dilation);
            const uint64_t w_out = spatial.outputWidth(c.w, c.r);
            const uint64_t cg = c.c_in / c.groups, m = c.c_out / c.groups;
            const bool ncw_direct = layerTakesDirect(c);
            const bool depthwise = cg == 1 && m == 1;
            // The ragged kernels keep each row's length: stride 1, causal or same padding.
            const bool nwc_available = c.stride == 1 && c.padding != Padding::VALID && w_out == c.w;
            const uint64_t rows = c.n * w_out;  // NWC positions of y, as rows of [N * W, C]
            for (DataType dtype : dtypes) {
                const uint64_t eb = elementBytes(dtype);
                const uint64_t x_bytes = c.n * c.c_in * c.w * eb, w_bytes = c.c_out * cg * c.r * eb, y_bytes = c.n * c.c_out * w_out * eb;
                const uint64_t fwd_bytes = x_bytes + w_bytes + y_bytes;
                const uint64_t step_bytes = 2 * x_bytes + 2 * w_bytes + 2 * y_bytes;
                try {
                    // cuDNN on NHWC, the parts every epilogue shares: the convolution alone and both gradients.
                    const Tensor x_nwc = randomTensor(dtype, {c.n, c.w, c.c_in}, stream);
                    const Tensor w_nwc = randomTensor(dtype, {c.c_out, c.r, cg}, stream);
                    const Tensor b = randomTensor(dtype, {c.c_out}, stream);
                    const Tensor dy_nwc = randomTensor(dtype, {c.n, w_out, c.c_out}, stream);
                    Tensor y_nwc = randomTensor(dtype, {c.n, w_out, c.c_out}, stream);
                    Tensor z_nwc = randomTensor(dtype, {c.n, w_out, c.c_out}, stream);
                    Tensor dx_nwc = randomTensor(dtype, {c.n, c.w, c.c_in}, stream);
                    Tensor dw_nwc = randomTensor(dtype, {c.c_out, c.r, cg}, stream);
                    CudnnFusedConv1dProbeSpec spec;
                    spec.n = c.n;
                    spec.c_in = c.c_in;
                    spec.width = c.w;
                    spec.c_out = c.c_out;
                    spec.kernel_width = c.r;
                    spec.groups = c.groups;
                    spec.spatial = spatial;
                    spec.dtype = dtype;
                    spec.channels_last = true;
                    spec.bias = false;
                    spec.activation = CudnnFusedConv1dActivation::NONE;
                    spec.keep_preactivation = false;
                    const CudnnFusedConv1dProbeResult conv = probeCudnnFusedConv1d(spec, x_nwc, w_nwc, nullptr, y_nwc, nullptr, stream);
                    const CudnnFusedConv1dProbeResult dgrad = probeCudnnConv1dBackwardData(spec, dy_nwc, nullptr, w_nwc, dx_nwc, nullptr, stream);
                    const CudnnFusedConv1dProbeResult wgrad = probeCudnnConv1dBackwardFilter(spec, x_nwc, dy_nwc, dw_nwc, stream);
                    const bool nhwc_runs = conv.supported && dgrad.supported && wgrad.supported;

                    for (const std::string& epilogue : epilogues) {
                        try {
                            const bool has_epilogue = epilogue != "none";
                            // NCW, what the layer runs today.
                            const FusedEquation ncw_forward = compileDense(dtype, spatial, c.groups, c.r, epilogue, ncw_direct, gpu);
                            std::vector<std::string> ncw_wrt = {"input", "filter"};
                            if (has_epilogue) ncw_wrt.push_back("bias");
                            const StepTimes ncw = timeStep(
                                ncw_forward, ncw_wrt,
                                [&]() {
                                    std::unordered_map<std::string, Tensor> set = {{"input", randomTensor(dtype, {c.n, c.c_in, c.w}, stream)},
                                                                                   {"filter", randomTensor(dtype, {c.c_out, cg, c.r}, stream)}};
                                    if (has_epilogue) set.emplace("bias", randomTensor(dtype, {c.c_out}, stream));
                                    return set;
                                },
                                {c.n, c.c_out, w_out}, dtype, step_bytes);

                            // NHWC: the fused graphs, and Thor's epilogue on [N * W, C] for what cuDNN does not fuse.
                            StepTimes epilogue_nwc;
                            bool fused_infer = false, fused_train = false;
                            double nhwc_fwd = 0.0, nhwc_train_fwd = 0.0, nhwc_bwd = 0.0, nhwc_host = 0.0;
                            if (nhwc_runs) {
                                double train_host = conv.host_us;
                                nhwc_fwd = nhwc_train_fwd = conv.us;
                                if (has_epilogue) {
                                    const Expression z_in = Expression::input("z", dtype, dtype);
                                    const Expression bias_in = Expression::input("bias", dtype, dtype);
                                    const Expression activated_nwc = activated(z_in + bias_in.unsqueeze({0}), epilogue).withOutputDType(dtype);
                                    const FusedEquation epilogue_forward =
                                        FusedEquation::compile(Expression::outputs({{"output", activated_nwc}}).physicalOutputs(), gpu);
                                    epilogue_nwc = timeStep(
                                        epilogue_forward, {"z", "bias"},
                                        [&]() {
                                            return std::unordered_map<std::string, Tensor>{{"z", randomTensor(dtype, {rows, c.c_out}, stream)},
                                                                                           {"bias", randomTensor(dtype, {c.c_out}, stream)}};
                                        },
                                        {rows, c.c_out}, dtype, 3 * y_bytes);
                                    const bool gelu = epilogue == "bias_gelu";
                                    spec.bias = true;
                                    spec.activation = gelu ? CudnnFusedConv1dActivation::GELU : CudnnFusedConv1dActivation::RELU;
                                    spec.keep_preactivation = false;
                                    const CudnnFusedConv1dProbeResult infer = probeCudnnFusedConv1d(spec, x_nwc, w_nwc, &b, y_nwc, nullptr, stream);
                                    fused_infer = infer.supported;
                                    nhwc_fwd = infer.supported ? infer.us : conv.us + epilogue_nwc.fwd;
                                    if (gelu) {
                                        // GELU's derivative reads z: the training forward keeps it.
                                        spec.keep_preactivation = true;
                                        const CudnnFusedConv1dProbeResult train =
                                            probeCudnnFusedConv1d(spec, x_nwc, w_nwc, &b, y_nwc, &z_nwc, stream);
                                        fused_train = train.supported;
                                        nhwc_train_fwd = train.supported ? train.us : conv.us + epilogue_nwc.fwd;
                                        train_host = train.supported ? train.host_us : conv.host_us;
                                    } else {
                                        // ReLU's derivative reads y: the inference forward is the training one.
                                        fused_train = fused_infer;
                                        nhwc_train_fwd = nhwc_fwd;
                                        train_host = infer.supported ? infer.host_us : conv.host_us;
                                    }
                                    spec.bias = false;
                                    spec.activation = CudnnFusedConv1dActivation::NONE;
                                    spec.keep_preactivation = false;
                                }
                                nhwc_bwd = epilogue_nwc.bwd + dgrad.us + wgrad.us;
                                nhwc_host = train_host + dgrad.host_us + wgrad.host_us;
                            }

                            // NWC on Thor's kernels: the ragged layer's path with every row full.
                            const char* nwc_engine = "-";
                            StepTimes nwc;
                            if (nwc_available) {
                                const bool nwc_direct = depthwise && c.r <= DirectConv1d::kMaxFoldKernelWidth;
                                nwc_engine = nwc_direct ? "direct" : "gemm_fold";
                                const RaggedTensorDescriptor descriptor(dtype, {c.c_in}, c.n, rows, c.w, DataType::UINT32);
                                const RaggedExpression tokens = RaggedExpression::input("tokens", descriptor);
                                std::optional<Expression> bias;
                                if (has_epilogue) bias = Expression::input("bias", dtype, dtype);
                                const Expression filter = Expression::input("filter", dtype, dtype);
                                const uint32_t dilation = static_cast<uint32_t>(c.dilation);
                                const uint32_t pre_padding = static_cast<uint32_t>(spatial.pre_padding);
                                // As the layer builds it (buildRaggedConvolution1dExpression): FP32 values on TF32.
                                const std::optional<DataType> gemm_compute =
                                    dtype == DataType::FP32 ? std::optional<DataType>(DataType::TF32) : std::nullopt;
                                const RaggedExpression output =
                                    nwc_direct ? tokens.directConv1d(filter, bias, c.c_out, c.r, dilation, pre_padding, c.groups,
                                                                     directEpilogue(epilogue), dtype)
                                               : tokens.mixConv1d(filter, bias, c.c_out, c.r, dilation, pre_padding, directEpilogue(epilogue),
                                                                  gemm_compute, dtype, c.groups);
                                const FusedEquation nwc_forward =
                                    FusedEquation::compile(Expression::outputs({{"output", output.getValues()}}).physicalOutputs(), gpu);
                                const std::vector<uint64_t> filter_dims =
                                    nwc_direct ? std::vector<uint64_t>{c.c_out, 1, c.r} : std::vector<uint64_t>{c.c_in, c.r * m};
                                std::vector<uint64_t> host_offsets(c.n + 1, 0);
                                for (uint64_t item = 0; item < c.n; ++item) host_offsets[item + 1] = host_offsets[item] + c.w;
                                std::vector<std::string> nwc_wrt = {"tokens.values", "filter"};
                                if (has_epilogue) nwc_wrt.push_back("bias");
                                nwc = timeStep(
                                    nwc_forward, nwc_wrt,
                                    [&]() {
                                        std::unordered_map<std::string, Tensor> set = {
                                            {"tokens.values", randomTensor(dtype, {rows, c.c_in}, stream)},
                                            {"tokens.offsets", raggedOffsets(host_offsets, c.w, stream)},
                                            {"filter", randomTensor(dtype, filter_dims, stream)}};
                                        if (has_epilogue) set.emplace("bias", randomTensor(dtype, {c.c_out}, stream));
                                        return set;
                                    },
                                    {rows, c.c_out}, dtype, step_bytes);
                            }

                            const double nhwc_step = nhwc_runs ? nhwc_train_fwd + nhwc_bwd : 0.0;
                            const auto tbps = [&](double us) { return us > 0.0 ? static_cast<double>(fwd_bytes) / (us * 1e6) : 0.0; };
                            const char* best_fwd = fastest({{"ncw", ncw.fwd}, {"nhwc", nhwc_fwd}, {"nwc", nwc.fwd}});
                            const char* best_step = fastest({{"ncw", ncw.step()}, {"nhwc", nhwc_step}, {"nwc", nwc.step()}});
                            out.row(format("dense_layout,%s,%s,%s,%s,%.2f,%.2f,%.2f,%.2f,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f,%s,"
                                           "%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%s,%s",
                                           c.name.c_str(), dtypeName(dtype), epilogue.c_str(), ncw_direct ? "direct" : "cudnn", ncw.fwd,
                                           ncw.train_fwd, ncw.bwd, ncw.step(), fused_infer ? 1 : 0, fused_train ? 1 : 0,
                                           nhwc_runs ? conv.us : 0.0, nhwc_fwd, nhwc_train_fwd, nhwc_runs ? dgrad.us : 0.0,
                                           nhwc_runs ? wgrad.us : 0.0, epilogue_nwc.fwd, epilogue_nwc.bwd, nhwc_bwd, nhwc_step, nhwc_host,
                                           nwc_engine, nwc.fwd, nwc.train_fwd, nwc.bwd, nwc.step(), tbps(ncw.fwd), tbps(nhwc_fwd),
                                           tbps(nwc.fwd), best_fwd, best_step));
                            summary.push_back(format("dense_layout %-26s %s %-9s: step ncw (%s) %9.2f, nhwc %9.2f, nwc (%s) %9.2f us; "
                                                     "fwd %6.3f / %6.3f / %6.3f TB/s; best fwd %s, step %s",
                                                     c.name.c_str(), dtypeName(dtype), epilogue.c_str(), ncw_direct ? "direct" : "cudnn",
                                                     ncw.step(), nhwc_step, nwc_engine, nwc.step(), tbps(ncw.fwd), tbps(nhwc_fwd),
                                                     tbps(nwc.fwd), best_fwd, best_step));
                        } catch (const std::exception& e) {
                            std::printf("# dense_layout %s %s %s: %s\n", c.name.c_str(), dtypeName(dtype), epilogue.c_str(), e.what());
                        }
                    }
                    if (!nhwc_runs) {
                        std::printf("# dense_layout %s %s: cuDNN NHWC did not run (conv: %s; dgrad: %s; wgrad: %s)\n", c.name.c_str(),
                                    dtypeName(dtype), conv.message.c_str(), dgrad.message.c_str(), wgrad.message.c_str());
                    }
                } catch (const std::exception& e) {
                    std::printf("# dense_layout %s %s: %s\n", c.name.c_str(), dtypeName(dtype), e.what());
                }
            }
        }
    }

    // dense_gemm: the library part of a dense channel-mixing convolution done as the ragged one is, a GEMM into tap planes
    // and a fold (the closing plan's step 1: is it as fast as cuDNN on dense [N, C, W]?). In NCW the planes of batch item
    // n are P[n] = W [R * C_out, C_in] x X[n] [C_in, W]: every tap's products at every input position, tap k in rows
    // k * C_out ...; a fold along W then gives Y[n, c, t] = act(bias + sum over k of P[n, k * C_out + c, t * s - pre +
    // k * d]), and the backward's unfold gives dP, then dX[n] = W^T x dP[n] and dW = sum over n of dP[n] x X[n]^T. Here
    // that is Expression::matmul with W broadcast over the batch (grouped: X viewed as [N, G, cg, W], W as
    // [G, R * m, cg]), forward, and backward through AutoDiff, which is what Thor's plan would run for it (the filter
    // gradient a batched matmul into one partial per item, then a reduction over N). The fold and the unfold are not
    // built for dense yet: each moves (R + 1) * |Y| bytes, estimated at the ragged fold's 1.4 TB/s and added in the summary
    // line ("with a fold"). Cases: those the layer's rule does not send to the direct kernels. The compute dtype is the
    // convolution's (--gemm-compute; FP32 values on TF32). tflops counts the convolution's useful multiply-adds (as the
    // dense rows do); at stride s the planes hold s times the products the outputs use.
    if (contains(paths, "dense_gemm")) {
        for (const DenseCase& c : dense_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            const uint64_t cg = c.c_in / c.groups, m = c.c_out / c.groups;
            if (layerTakesDirect(c)) continue;
            const ConvolutionSpatial1d spatial = spatialFor(c.padding, c.w, c.r, c.stride, c.dilation);
            const uint64_t w_out = spatial.outputWidth(c.w, c.r);
            const uint64_t plane_rows = c.r * m;  // a group's plane rows
            const std::vector<uint64_t> input_dims = {c.n, c.c_in, c.w};
            const std::vector<uint64_t> weight_dims =
                c.groups == 1 ? std::vector<uint64_t>{plane_rows, c.c_in} : std::vector<uint64_t>{c.groups, plane_rows, cg};
            const std::vector<uint64_t> plane_dims =
                c.groups == 1 ? std::vector<uint64_t>{c.n, plane_rows, c.w} : std::vector<uint64_t>{c.n, c.groups, plane_rows, c.w};
            for (const DTypeCompute& dtype_compute : dtypeComputes(dtypes, gemm_computes)) {
                const DataType dtype = dtype_compute.dtype;
                const std::string path = "dense_gemm_" + dtype_compute.name;
                const uint64_t eb = elementBytes(dtype);
                const uint64_t x_bytes = c.n * c.c_in * c.w * eb;
                const uint64_t w_bytes = c.c_out * cg * c.r * eb;
                const uint64_t p_bytes = c.n * c.r * c.c_out * c.w * eb;
                const uint64_t y_bytes = c.n * c.c_out * w_out * eb;
                const uint64_t fmas = c.n * w_out * c.c_out * cg * c.r;
                try {
                    Expression x = Expression::input("input", dtype, dtype);
                    if (c.groups != 1) x = x.reshape({c.n, c.groups, cg, c.w});
                    const Expression weights = Expression::input("weights", dtype, dtype);
                    const Expression planes = Expression::matmul(weights, x, false, false, dtype_compute.expression_compute, dtype);
                    const FusedEquation forward =
                        FusedEquation::compile(Expression::outputs({{"planes", planes}}).physicalOutputs(), gpu);
                    for (const std::string& mode : modes) {
                        if (mode != "fwd" && mode != "bwd") continue;
                        const bool backward = mode == "bwd";
                        const std::optional<FusedEquation> backward_equation =
                            backward ? std::optional<FusedEquation>(forward.compileBackward({"input", "weights"}, std::string("dplanes")))
                                     : std::nullopt;
                        const FusedEquation& equation = backward ? *backward_equation : forward;
                        // GEMM traffic: x, W and the planes forward; dP, x, W, dX and dW backward.
                        const uint64_t bytes = backward ? p_bytes + 2 * x_bytes + 2 * w_bytes : x_bytes + w_bytes + p_bytes;
                        std::vector<std::unordered_map<std::string, Tensor>> input_sets;
                        for (size_t i = 0; i < instancesFor(bytes, l2_bytes); ++i) {
                            std::unordered_map<std::string, Tensor> set = {{"input", randomTensor(dtype, input_dims, stream)},
                                                                           {"weights", randomTensor(dtype, weight_dims, stream)}};
                            if (backward) set.emplace("dplanes", randomTensor(dtype, plane_dims, stream));
                            input_sets.push_back(std::move(set));
                        }
                        stream.synchronize();
                        const Timed timed = timeInstances(equation, backward, input_sets, stream, false);
                        const double passes = backward ? 2.0 : 1.0;
                        const double tbps = static_cast<double>(bytes) / (timed.us * 1e6);
                        const double tflops = 2.0 * passes * static_cast<double>(fmas) / (timed.us * 1e6);
                        // The fold (forward) or the unfold (backward) this form still needs, at the ragged fold's 1.4 TB/s.
                        const double fold_us = static_cast<double>((c.r + 1) * y_bytes) / 1.4e6;
                        out.row(format("%s,%s,%s,%s,none,-,%lu,%lu,%lu,%lu,%d,%lu,%lu,%lu,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s",
                                       path.c_str(), c.name.c_str(), dtypeName(dtype), mode.c_str(), c.n, c.c_in, c.c_out, c.r,
                                       c.dilation, c.groups, c.n * w_out, w_out, timed.us, tbps, tflops, timed.host_us,
                                       timed.stamp_ms, timed.instances, timed.stages.c_str()));
                        summary.push_back(format("%-16s %-24s %s %s: %9.2f us, %7.2f TFLOP/s, host %.1f us, stamp %.0f ms, %s; "
                                                 "with a fold at 1.4 TB/s %9.2f us",
                                                 path.c_str(), c.name.c_str(), dtypeName(dtype), mode.c_str(), timed.us, tflops,
                                                 timed.host_us, timed.stamp_ms, timed.stages.c_str(), timed.us + fold_us));
                    }
                } catch (const std::exception& e) {
                    std::printf("# %s %s %s: %s\n", path.c_str(), c.name.c_str(), dtypeName(dtype), e.what());
                    std::string reason = e.what();
                    for (char& ch : reason) {
                        if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                    }
                    out.row(format("%s,%s,%s,error,none,-,%lu,%lu,%lu,%lu,%d,%lu,0,0,,,,,,,,%s", path.c_str(), c.name.c_str(),
                                   dtypeName(dtype), c.n, c.c_in, c.c_out, c.r, c.dilation, c.groups, reason.c_str()));
                }
            }
        }
    }

    for (const std::string& path : {std::string("layer")}) {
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
                    // --layer-gradients: the layer's backward with some of its gradients, as rows of mode bwd_nodx (dW
                    // and dBias) and bwd_nodw (dX), to see what each of a backward's launches costs.
                    std::vector<std::string> row_modes = modes;
                    for (const std::string& gradients : layer_gradients) {
                        if (layer && contains(modes, "bwd") && gradients != "all") row_modes.push_back("bwd_" + gradients);
                    }
                    for (const std::string& mode : row_modes) {
                        const bool backward = mode.rfind("bwd", 0) == 0;
                        if (mode == "bwd" && layer && !contains(layer_gradients, "all")) continue;
                        std::vector<std::string> wrt;
                        if (mode != "bwd_nodx") wrt.push_back("tokens.values");
                        if (mode != "bwd_nodw") wrt.push_back("filter");
                        if (mode != "bwd_nodw" && epilogue != "none") wrt.push_back("bias");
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

                            // The columns of the padded cuDNN path this row used to stand beside (deleted: log 93).
                            const uint64_t width = 0;
                            const double padded_us = 0.0;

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
            for (const DTypeCompute& dtype_compute : dtypeComputes(dtypes, gemm_computes)) {
                const DataType dtype = dtype_compute.dtype;
                const uint64_t eb = elementBytes(dtype);
                const uint64_t w_bytes = c.c_in * filter_columns * eb;
                const std::optional<DataType> compute = dtype_compute.expression_compute;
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
                                // Rotation covers the storage each instance owns: the values, the filter and their
                                // gradients, as ragged_mix_chunked counts them. The tap planes are no instance's: the
                                // joined stage holds a chunk of them in the stream's scratch.
                                const uint64_t instance_bytes = (backward ? 2 : 1) * (capacity * (c.c_in + c.c_out) * eb + w_bytes);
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
                                        ScopedPlanTemporaries temporaries;
                                        timed = timeInstances(equation, backward, input_sets, stream, false, paired_forward);
                                        temporary_bytes = temporaries.packedBytes();
                                    }
                                    const double tbps = static_cast<double>(row_bytes) / (timed.us * 1e6);
                                    const double tflops = 2.0 * static_cast<double>(fmas) / (timed.us * 1e6);
                                    out.row(format("ragged_mix,%s,%s,%s,%s,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s; gemm %s",
                                                   c.name.c_str(), dtypeName(dtype), row_mode.c_str(), epilogue.c_str(), mix.c_str(), c.batch,
                                                   c.c_in, c.c_out, c.r, c.dilation, c.groups, active, timed.us, tbps, tflops, timed.host_us,
                                                   timed.stamp_ms, timed.instances, timed.stages.c_str(), dtype_compute.name.c_str()));
                                    summary.push_back(format(
                                        "ragged_mix   %-16s %s %-8s %-9s %-7s: %9.2f us, %6.3f TB/s, %7.2f TFLOP/s, host %.1f us, stamp %.0f ms, "
                                        "%.1f MB of plan temporaries over %zu instances, %s; gemm %s",
                                        c.name.c_str(), dtypeName(dtype), row_mode.c_str(), epilogue.c_str(), mix.c_str(), timed.us, tbps, tflops,
                                        timed.host_us, timed.stamp_ms, static_cast<double>(temporary_bytes) / 1e6, timed.instances,
                                        timed.stages.c_str(), dtype_compute.name.c_str()));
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
                        std::printf("# ragged_mix %s %s %s gemm %s: %s\n", c.name.c_str(), dtypeName(dtype), epilogue.c_str(),
                                    dtype_compute.name.c_str(), e.what());
                        std::string reason = e.what();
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

    // ragged_mix_chunked: the channel-mixing convolution of ragged_mix with its taps in chunks, on the library's
    // RaggedMixConv1dForward and RaggedMixConv1dBackward (RaggedMixConv1d.h) directly: no equation, no plan. Per chunk
    // the forward is a GEMM on that chunk's columns of the filter and a fold into a running sum, the backward an unfold
    // and the two gradient GEMMs; every chunk goes through one plane buffer. The chunks are sized for the row bucket a
    // batch selects, so that a chunk's planes at the bucket's rows stay within --plane-cap-mib (rule:
    // mixConv1dPlaneCapBytes, half of L2 forward and, for groups narrower than 128 channels, backward; whole or 0: one
    // chunk; else MiB for both directions). --chunk-taps=N[,N...] instead times chunks of exactly N taps at every
    // bucket, whatever their planes' size: the tuning that shows how the time follows the chunk's width.
    // The GEMMs' compute dtype is --gemm-compute's (default storage, as the layer's plans).
    // Rows as ragged_mix's; width is the taps a chunk for the batch's bucket, stages the layout, stamp_ms what building
    // both directions took (every bucket's GEMM contests and kernels), on the first lengths mix.
    // Every lengths mix checks sampled outputs and gradients against host sums before it is timed.
    if (contains(paths, "ragged_mix_chunked")) {
        const TensorPlacement gpu_placement(TensorPlacement::MemDevices::GPU, gpu);
        for (const RaggedCase& c : ragged_cases) {
            if (!only_cases.empty() && !contains(only_cases, c.name)) continue;
            if (c.groups != 1 && c.groups == c.c_in && c.c_out == c.c_in) continue;
            const uint64_t capacity = c.batch * c.max_row;
            const int cg = static_cast<int>(c.c_in / c.groups), m = static_cast<int>(c.c_out / c.groups);
            const uint64_t R = c.r, D = static_cast<uint64_t>(c.dilation), pre = D * (R - 1);
            const int n = static_cast<int>(R) * m;  // the filter's columns a group
            for (const DTypeCompute& dtype_compute : dtypeComputes(dtypes, gemm_computes)) {
                const DataType dtype = dtype_compute.dtype;
                const uint64_t eb = elementBytes(dtype);
                const uint64_t w_elements = c.c_in * static_cast<uint64_t>(n), w_bytes = w_elements * eb;
                for (const std::string& epilogue : epilogues) {
                    const DirectConv1d::Epilogue kernel_epilogue = kernelEpilogue(epilogue, dtype);
                    const bool derivative = !kernel_epilogue.derivative.empty();
                    // The backward here takes the derivative at the output; an epilogue that needs z has none.
                    const bool backward_exists = !derivative || !kernel_epilogue.result_derivative.empty();
                    // What to time: the caps, or the chunk widths asked for.
                    struct Variant {
                        double cap_mib;
                        uint32_t chunk_taps;
                        uint32_t contest = 0;  // --contests: which build this is, from 1; 0 without it
                        bool cold_contests = false;  // --gemm-contest=cold
                    };
                    std::vector<Variant> variants;
                    for (const uint32_t taps : chunk_taps_list) variants.push_back(Variant{0.0, taps});
                    if (variants.empty()) {
                        for (const double cap_mib : plane_caps_mib) variants.push_back(Variant{cap_mib, 0});
                    }
                    {
                        std::vector<Variant> regimes;
                        for (const Variant& variant : variants) {
                            for (const std::string& regime : gemm_contests) regimes.push_back(Variant{variant.cap_mib, variant.chunk_taps, 0, regime == "cold"});
                        }
                        variants = std::move(regimes);
                    }
                    if (contests > 1) {
                        std::vector<Variant> repeated;
                        for (const Variant& variant : variants) {
                            for (uint32_t contest = 1; contest <= contests; ++contest) {
                                repeated.push_back(Variant{variant.cap_mib, variant.chunk_taps, contest, variant.cold_contests});
                            }
                        }
                        variants = std::move(repeated);
                    }
                    for (const Variant& variant : variants) {
                        const double cap_mib = variant.cap_mib;
                        uint64_t active = 0;
                        std::string mix_name;
                        const std::string cap_name = variant.chunk_taps != 0 ? format("%u taps asked", variant.chunk_taps)
                                                     : cap_mib < 0.0        ? "rule"
                                                     : cap_mib == 0.0       ? "whole"
                                                                            : format("%.0f MiB", cap_mib);
                        try {
                            RaggedMixConv1dSpec spec;
                            spec.dtype = spec.output_dtype = dtype;
                            spec.capacity = capacity;
                            spec.input_channels = c.c_in;
                            spec.output_channels = c.c_out;
                            spec.groups = static_cast<uint32_t>(c.groups);
                            spec.kernel_width = static_cast<uint32_t>(R);
                            spec.dilation = static_cast<uint32_t>(D);
                            spec.pre_padding = static_cast<uint32_t>(pre);
                            spec.epilogue = kernel_epilogue;
                            spec.gemm_compute_dtype = dtype_compute.gemm_compute;
                            spec.cold_gemm_contests = variant.cold_contests;
                            spec.chunk_taps = variant.chunk_taps;
                            // The rule's cap is by direction.
                            const auto capFor = [&](bool backward_direction) {
                                return cap_mib < 0.0 ? mixConv1dPlaneCapBytes(gpu, backward_direction, c.c_in / c.groups)
                                                     : static_cast<uint64_t>(cap_mib * 1048576.0);
                            };

                            const bool run_forward = contains(modes, "fwd") || contains(modes, "bwd");  // the backward's check reads y
                            const bool run_backward = contains(modes, "bwd") && backward_exists;
                            // A build of --contests holds its GEMM contests anew; kernels already built keep theirs.
                            if (variant.contest != 0) CublasMatrixMultiply::instance().clearOptimalKernelSelectionCacheForTests();
                            const auto setup_start = std::chrono::steady_clock::now();
                            std::unique_ptr<RaggedMixConv1dForward> forward_engine;
                            std::unique_ptr<RaggedMixConv1dBackward> backward_engine;
                            if (run_forward) {
                                spec.plane_cap_bytes = capFor(false);
                                forward_engine = std::make_unique<RaggedMixConv1dForward>(spec, false, gpu);
                            }
                            if (run_backward) {
                                spec.plane_cap_bytes = capFor(true);
                                backward_engine = std::make_unique<RaggedMixConv1dBackward>(spec, RaggedMixConv1dBackward::Gradients{}, gpu);
                            }
                            stream.synchronize();
                            double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup_start).count();
                            const size_t kernels = (forward_engine ? forward_engine->kernelCount() : 0) + (backward_engine ? backward_engine->kernelCount() : 0);

                            Tensor bias = randomTensor(dtype, {c.c_out}, stream);
                            Tensor dbias = randomTensor(DataType::FP32, {c.c_out}, stream);
                            const std::vector<Tensor> operands = epilogue != "none" ? std::vector<Tensor>{bias} : std::vector<Tensor>{};
                            const bool bias_gradient = backward_engine && backward_engine->biasGradient();
                            const uint64_t scratch_bytes =
                                std::max<uint64_t>(forward_engine ? forward_engine->scratchBytes() : 0, backward_engine ? backward_engine->scratchBytes() : 0);
                            Tensor scratch(gpu_placement, TensorDescriptor(DataType::UINT8, {std::max<uint64_t>(scratch_bytes, 1)}));
                            struct Set {
                                Tensor x, w, y, dy, dx, dw;
                            };
                            std::vector<Set> sets;
                            const uint64_t set_bytes = (run_backward ? 2 : 1) * (capacity * (c.c_in + c.c_out) * eb + w_bytes);
                            for (size_t i = 0; i < instancesFor(set_bytes, l2_bytes); ++i) {
                                Set set{randomTensor(dtype, {capacity, c.c_in}, stream), randomTensor(dtype, {c.c_in, static_cast<uint64_t>(n)}, stream),
                                        randomTensor(dtype, {capacity, c.c_out}, stream), Tensor(), Tensor(), Tensor()};
                                if (run_backward) {
                                    set.dy = randomTensor(dtype, {capacity, c.c_out}, stream);
                                    set.dx = randomTensor(dtype, {capacity, c.c_in}, stream);
                                    set.dw = randomTensor(dtype, {c.c_in, static_cast<uint64_t>(n)}, stream);
                                }
                                sets.push_back(std::move(set));
                            }
                            stream.synchronize();

                            for (const std::string& mix : length_mixes) {
                                mix_name = mix;
                                const std::vector<uint64_t> lengths = rowLengths(mix, c.batch, c.max_row, 1813);
                                std::vector<uint64_t> host_offsets(c.batch + 1, 0);
                                for (uint64_t b = 0; b < c.batch; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                                active = host_offsets.back();
                                Tensor offsets = raggedOffsets(host_offsets, c.max_row, stream);
                                // The two directions may cut the taps differently (the rule's caps).
                                const auto layoutOf = [&](const RaggedMixConv1dBucket& bucket) {
                                    return format(
                                        "%u chunks of %u taps (last %u) at the bucket of %lu rows; planes %.1f MiB; cap %s; %zu kernels; operands %s; gemm %s",
                                        bucket.chunks.chunks, bucket.chunks.chunk_taps, bucket.chunks.last_taps, bucket.rows,
                                        static_cast<double>(bucket.rows * bucket.chunks.chunk_taps * c.c_out * eb) / 1048576.0, cap_name.c_str(), kernels,
                                        variant.cold_contests ? "cold" : "reused", dtype_compute.name.c_str());
                                };
                                const RaggedMixConv1dBucket forward_bucket = forward_engine ? forward_engine->bucketFor(active) : RaggedMixConv1dBucket{};
                                const RaggedMixConv1dBucket backward_bucket = backward_engine ? backward_engine->bucketFor(active) : RaggedMixConv1dBucket{};
                                const uint64_t chunks = backward_bucket.chunks.chunks;

                                const auto forward = [&](Set& set) {
                                    forward_engine->run(set.x, offsets, set.w, operands, set.y, nullptr, scratch, active, c.batch, stream);
                                };
                                const auto backward = [&](Set& set) {
                                    backward_engine->run(set.y, set.dy, set.x, offsets, set.w, operands, &set.dx, &set.dw, bias_gradient ? &dbias : nullptr,
                                                         scratch, active, c.batch, stream);
                                };

                                if (dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP16) {
                                    // Sampled entries against host sums, on the first set, at every lengths mix: the mixes that
                                    // do not fill their bucket are the ones with zeroed tails.
                                    Set& set = sets[0];
                                    forward(set);
                                    if (run_backward) backward(set);
                                    stream.synchronize();
                                    const std::vector<float> hx = hostValues(set.x, stream), hw = hostValues(set.w, stream), hy = hostValues(set.y, stream);
                                    const std::vector<float> hb = hostValues(bias, stream);
                                    std::vector<uint64_t> row_begin(active), row_end(active);
                                    for (uint64_t b = 0; b < c.batch; ++b) {
                                        for (uint64_t t = host_offsets[b]; t < host_offsets[b + 1]; ++t) {
                                            row_begin[t] = host_offsets[b];
                                            row_end[t] = host_offsets[b + 1];
                                        }
                                    }
                                    const auto inRow = [&](uint64_t t, int64_t position) {
                                        return position >= static_cast<int64_t>(row_begin[t]) && position < static_cast<int64_t>(row_end[t]);
                                    };
                                    const auto require = [&](const char* what, double got, double want, double magnitude, double relative) {
                                        if (!(std::abs(got - want) <= relative * magnitude + 1e-3)) {
                                            throw std::runtime_error(format("wrong %s: %g for %g (terms of %g)", what, got, want, magnitude));
                                        }
                                    };
                                    std::mt19937_64 rng(1895);
                                    for (int sample = 0; sample < 48 && active > 0; ++sample) {
                                        const uint64_t t = rng() % active, co = rng() % c.c_out, group = co / m, column = co % m;
                                        double total = 0.0, magnitude = 0.0;
                                        for (uint64_t k = 0; k < R; ++k) {
                                            const int64_t position = static_cast<int64_t>(t) - static_cast<int64_t>(pre) + static_cast<int64_t>(k * D);
                                            if (!inRow(t, position)) continue;
                                            for (int ci = 0; ci < cg; ++ci) {
                                                const uint64_t channel = group * cg + ci;
                                                const double term = static_cast<double>(hx[static_cast<uint64_t>(position) * c.c_in + channel]) * hw[channel * n + k * m + column];
                                                total += term;
                                                magnitude += std::abs(term);
                                            }
                                        }
                                        if (epilogue != "none") total += hb[co];
                                        if (epilogue == "bias_relu") total = std::max(total, 0.0);
                                        if (epilogue == "none" || epilogue == "bias_relu") require("output", hy[t * c.c_out + co], total, magnitude + 1.0, 2e-2);
                                    }
                                    if (run_backward) {
                                        const std::vector<float> hdy = hostValues(set.dy, stream), hdx = hostValues(set.dx, stream);
                                        const std::vector<float> hdw = hostValues(set.dw, stream), hdb = hostValues(dbias, stream);
                                        const auto dz = [&](uint64_t t, uint64_t co) {
                                            return derivative && !(hy[t * c.c_out + co] > 0.0f) ? 0.0 : static_cast<double>(hdy[t * c.c_out + co]);
                                        };
                                        for (int sample = 0; sample < 48 && active > 0; ++sample) {
                                            // dX[t, channel]: the outputs that read value t, over the group's output channels.
                                            const uint64_t t = rng() % active, channel = rng() % c.c_in, group = channel / cg;
                                            double total = 0.0, magnitude = 0.0;
                                            for (uint64_t k = 0; k < R; ++k) {
                                                const int64_t reader = static_cast<int64_t>(t) + static_cast<int64_t>(pre) - static_cast<int64_t>(k * D);
                                                if (!inRow(t, reader)) continue;
                                                for (int column = 0; column < m; ++column) {
                                                    const double term = dz(static_cast<uint64_t>(reader), group * m + column) * hw[channel * n + k * m + column];
                                                    total += term;
                                                    magnitude += std::abs(term);
                                                }
                                            }
                                            // dX is added to once a chunk in its own dtype.
                                            require("input gradient", hdx[t * c.c_in + channel], total, magnitude + 1.0, 2e-2 + 5e-3 * static_cast<double>(chunks));
                                        }
                                        for (int sample = 0; sample < 24 && active > 0; ++sample) {
                                            // dW[channel, k m + column]: every output whose tap k is in its row.
                                            const uint64_t channel = rng() % c.c_in, k = rng() % R, column = rng() % m, co = (channel / cg) * m + column;
                                            double total = 0.0, magnitude = 0.0;
                                            for (uint64_t t = 0; t < active; ++t) {
                                                const int64_t position = static_cast<int64_t>(t) - static_cast<int64_t>(pre) + static_cast<int64_t>(k * D);
                                                if (!inRow(t, position)) continue;
                                                const double term = dz(t, co) * hx[static_cast<uint64_t>(position) * c.c_in + channel];
                                                total += term;
                                                magnitude += std::abs(term);
                                            }
                                            require("filter gradient", hdw[channel * n + k * m + column], total, magnitude + 1.0, 2e-2);
                                        }
                                        if (bias_gradient) {
                                            for (int sample = 0; sample < 8; ++sample) {
                                                const uint64_t co = rng() % c.c_out;
                                                double total = 0.0, magnitude = 0.0;
                                                for (uint64_t t = 0; t < active; ++t) {
                                                    total += dz(t, co);
                                                    magnitude += std::abs(dz(t, co));
                                                }
                                                require("bias gradient", hdb[co], total, magnitude + 1.0, 1e-3);
                                            }
                                        }
                                    }
                                }

                                size_t next = 0;
                                const uint64_t x_bytes = active * c.c_in * eb, y_bytes = active * c.c_out * eb;
                                const uint64_t fmas = active * c.c_out * (c.c_in / c.groups) * c.r;
                                const auto timeRow = [&](const char* mode, const RaggedMixConv1dBucket& bucket, std::string picks,
                                                         const std::function<void()>& run, uint64_t bytes, uint64_t row_fmas) {
                                    for (char& ch : picks) {
                                        if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                                    }
                                    const std::string layout =
                                        layoutOf(bucket) + (variant.contest != 0 ? format("; contest %u of %u", variant.contest, contests) : std::string()) +
                                        "; picks " + picks;
                                    const double us = medianMicroseconds(run, stream);
                                    const double host_us = hostMicroseconds(run, stream);
                                    const double tbps = static_cast<double>(bytes) / (us * 1e6);
                                    const double tflops = 2.0 * static_cast<double>(row_fmas) / (us * 1e6);
                                    out.row(format("ragged_mix_chunked,%s,%s,%s,%s,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,%u,%.2f,%.3f,%.2f,,%.1f,%.1f,%zu,%s",
                                                   c.name.c_str(), dtypeName(dtype), mode, epilogue.c_str(), mix.c_str(), c.batch, c.c_in, c.c_out, c.r,
                                                   c.dilation, c.groups, active, bucket.chunks.chunk_taps, us, tbps, tflops, host_us, setup_ms, sets.size(),
                                                   layout.c_str()));
                                    summary.push_back(format("ragged_mix_chunked %-18s %s %-3s %-9s %-7s: %9.2f us, %6.3f TB/s, %7.2f TFLOP/s, host %.1f us, %s",
                                                             c.name.c_str(), dtypeName(dtype), mode, epilogue.c_str(), mix.c_str(), us, tbps, tflops, host_us,
                                                             layout.c_str()));
                                };
                                if (contains(modes, "fwd")) {
                                    timeRow("fwd", forward_bucket, forward_engine->gemmDescription(active), [&]() { forward(sets[next++ % sets.size()]); },
                                            x_bytes + w_bytes + y_bytes, fmas);
                                }
                                if (run_backward) {
                                    timeRow("bwd", backward_bucket, backward_engine->gemmDescription(active),
                                            [&]() { backward(sets[next++ % sets.size()]); }, 2 * x_bytes + 2 * w_bytes + y_bytes, 2 * fmas);
                                }
                                setup_ms = 0.0;  // building the convolution is the first mix's
                            }
                        } catch (const std::exception& e) {
                            std::printf("# ragged_mix_chunked %s %s %s %s cap %s: %s\n", c.name.c_str(), dtypeName(dtype), epilogue.c_str(),
                                        mix_name.c_str(), cap_name.c_str(), e.what());
                            std::string reason = format("cap %s: %s", cap_name.c_str(), e.what());
                            for (char& ch : reason) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            out.row(format("ragged_mix_chunked,%s,%s,error,%s,%s,%lu,%lu,%lu,%lu,%d,%lu,%lu,0,,,,,,,,%s", c.name.c_str(), dtypeName(dtype),
                                           epilogue.c_str(), mix_name.c_str(), c.batch, c.c_in, c.c_out, c.r, c.dilation, c.groups, active, reason.c_str()));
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

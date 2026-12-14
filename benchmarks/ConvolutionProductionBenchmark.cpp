// Thor's Convolution1d, Convolution2d and Convolution3d as production runs them: the plans a placed network stamps for
// the public layer, timed cold to well under the event clock's 2 us grid.
//
// What runs. Every row places real networks (input, a gradient rivet so the layer computes dX as it does inside a
// model, the layer, a rivet, the output, SGD at a learning rate of 1e-20 so repeated runs leave the weights as they
// were), runs one pass through the layer's own forward and backward (which stamps its plans), and times the very plans
// the layer stamped (CustomLayer::stampedPlansForDiagnostics). Nothing is rebuilt by hand: the engine, the epilogue,
// the compute dtype and the backward are the layer's. The backward is the plan training executes: dX, dW and dBias, and
// the optimizer update where the layer fuses it into the plan (the stages column shows it).
//
// How it is timed (the method of benchmarks/ColdTiming.h, which the reduction audits share, applied to stamped plans).
// A stamped plan is bound to its tensors, so cold operands come from several placed instances of the same layer, each
// with its own tensors, run round robin: between two runs of one instance the others move at least 3 x L2 bytes
// (instances = 1 + ceil(3 x L2 / footprint), at most --max-instances; rotation_mib says what a row got, and rows under
// 3 x L2 of rotation are partly warm). Each sample times about --interval-us of back-to-back runs and divides by their
// count, so the event clock's ~2 us grid is a fraction of a percent; a hold kernel keeps the GPU busy while the host
// queues the sample (TimingContestHold.h), so the GPU never waits on the host. The median of --samples samples.
// Plans that may run on any stream (Thor's own kernels) all run on the benchmark's stream. Plans that must run on their
// stamping stream (cuDNN convolution, stream plan temporaries) run there, each run waiting on the one before through an
// event; the cost of that hand-over (hop_us, timed the same way with no work between the events) is subtracted.
// warm: one instance's plan back to back on the same operands.
//
// Suites (--suite): production (the cases below, from real networks), sweep (one factor at a time around a base shape
// per rank: channels, odd channel counts, channel ratios, groups from depthwise to dense, filter sizes and shapes,
// stride, dilation, spatial size, batch, padding), random (--random shapes drawn from --seed, for the corners the other
// two miss). The path column names the suite.
//
// Rows (one per layer, layout, case, dtype, activation, lengths):
//   layer         conv1d, conv2d or conv3d
//   layout        dense, or ragged (conv1d only: packed [A, C] values, B rows of up to W)
//   engine        what the layer chose: direct (Thor's direct kernels), gemm_fold (ragged mixing), cudnn
//   lengths       ragged rows: full (every row W), uniform (1 ... W), short (1 ... W / 4); dense: -
//   active        output positions: N x the output's spatial size dense, the active values ragged
//   fwd_us        the inference forward (an inference-only placement), cold; fwd_warm_us warm
//   train_fwd_us  the training forward (what it keeps for the backward included), cold
//   bwd_us        the backward plan, cold; bwd_warm_us warm
//   step_us       train_fwd_us + bwd_us
//   fwd_tbps      (x + w + y bytes) / fwd_us; bwd_tbps (2 x + y + 2 w bytes: x, dX, dY, w, dW) / bwd_us
//   copy_tbps     a device copy moving the forward's bytes, from the copy curve (ColdTiming::copyCurve); fwd_of_copy and
//                 bwd_of_copy are fwd_tbps and bwd_tbps over it
//   instances, rotation_mib, chained, hop_us, launches: how the row was timed
//   fwd_stages, bwd_stages   the plans' stage kinds
//   input_gradient  1 when the layer computes dX (a rivet before it, as inside a model); 0 for a network input's layer
//                 (the stem), whose backward is dW and dBias only
//   gflop         the convolution's forward GFLOP (2 x output positions x C_out x C_in / groups x taps); the backward
//                 does it twice (dX, dW), or once without dX
//   fwd_tflops, bwd_tflops   gflop over the time
//   gemm_tflops   the roof for the dtype: a large cuBLAS GEMM measured at startup (BF16/FP16 with FP32 accumulation,
//                 FP32 storage with TF32 compute, as Thor's FP32 convolutions may use)
//   fwd_roof_us, bwd_roof_us   the larger of flop / gemm_tflops and the copy time of the direction's bytes: the least
//                 time the work could take on this GPU. For direct (CUDA-core) kernels the FLOP side is optimistic
//   fwd_of_roof, bwd_of_roof   roof over measured time (1.0 is at the roof)
//   regime        compute when the forward's FLOP time exceeds its copy time, else memory
//   infer_place_ms, train_place_ms   wall time of the row's first placement and pass through the layer (stamping and
//                 plan selection); later rows of the same convolution reuse the cached selections
//   fwd_stage_us, train_fwd_stage_us, bwd_stage_us   each stage of the plan timed by itself, cold, in the order of the
//                 stages columns (--no-stages skips them). Stages the plan overlaps on helper lanes are timed alone,
//                 so the parts can add up to more than the plan
//
// Usage: thor_conv_production_benchmark [--suite=production[,sweep,random]] [--random=24] [--seed=1]
//            [--layers=conv1d,conv2d,conv3d] [--layouts=dense,ragged] [--dtypes=bf16,fp32]
//            [--activations=gelu,relu[,none]] [--lengths=full,uniform[,short]] [--case=NAME[,NAME...]]
//            [--modes=train,infer] [--samples=9] [--interval-us=1000] [--max-instances=64] [--no-stages] [--csv=FILE]
//            [--depthwise]
// --depthwise keeps the depthwise cases only (groups == C_in == C_out); for conv1d those are the direct kernels' rows.
// The output's header names what the environment set for a dense Conv1d's direct kernels (DirectConv1dStage.h): which
// kernels, and the share of the device's blocks their launches fill (1 where it is not set).

#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution3d.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Common/TimingContestHold.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/StampedEquation.h"
#include "benchmarks/ColdTiming.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace Api = Thor;
namespace Impl = ThorImplementation;
namespace Cold = ThorImplementation::ReductionBenchmarking::ColdTiming;
using DataType = ThorImplementation::DataType;
using ThorImplementation::Tensor;
using ThorImplementation::TensorDescriptor;
using ThorImplementation::TensorPlacement;

enum class Padding { CAUSAL, SAME, VALID };

// One convolution. rank 1: size {W}, filter {R}; rank 2: {H, W}, {R, S}; rank 3: {D, H, W}, {T, R, S}. Batch N (ragged:
// B rows of up to W). One stride and one dilation for every spatial dimension.
struct Shape {
    std::string name;
    uint32_t rank;
    uint32_t n;
    uint64_t c_in;
    std::vector<uint64_t> size;
    uint64_t c_out;
    std::vector<uint32_t> filter;
    uint32_t stride, dilation, groups;
    Padding padding;
    bool input_gradient = true;  // false: the layer reads a network input, and its backward has no dX
};

// conv1d: depthwise across channel counts, tap counts, dilation, stride and small batches (the direct kernels: ragged,
// and dense within DirectConv1d::denseDepthwiseCovers); the grouped and mixing shapes the layer sends to cuDNN (dense)
// or the GEMM and fold (ragged).
// conv2d: ResNet-50 stages (the 7x7 stem, with and without dX, 3x3 at each width, 1x1 projections, the strided 1x1
// downsample), a strided 3x3, MobileNet depthwise and its 1x1 expand and project, ConvNeXt 7x7 depthwise, ResNeXt
// groups, a wide U-Net decoder level, and batch 1. conv3d: video 3x3x3 at two sizes, a 1x1x1 projection and a
// depthwise 3x3x3 at two sizes.
const std::vector<Shape> kShapes = {
    {"dw_c256_r3_causal", 1, 32, 256, {1024}, 256, {3}, 1, 1, 256, Padding::CAUSAL},
    {"dw_c1024_r4_causal", 1, 16, 1024, {2048}, 1024, {4}, 1, 1, 1024, Padding::CAUSAL},
    {"dw_c4096_r4_causal", 1, 8, 4096, {2048}, 4096, {4}, 1, 1, 4096, Padding::CAUSAL},
    {"dw_c1024_r7_same", 1, 16, 1024, {2048}, 1024, {7}, 1, 1, 1024, Padding::SAME},
    {"dw_c1024_r4_d4_causal", 1, 16, 1024, {2048}, 1024, {4}, 1, 4, 1024, Padding::CAUSAL},
    {"dw_c512_r31_same", 1, 32, 512, {1024}, 512, {31}, 1, 1, 512, Padding::SAME},
    {"dw_c768_r63_same", 1, 8, 768, {2048}, 768, {63}, 1, 1, 768, Padding::SAME},
    {"dw_c768_r128_same", 1, 4, 768, {512}, 768, {128}, 1, 1, 768, Padding::SAME},
    {"dw_c1024_r4_s2_valid", 1, 16, 1024, {2048}, 1024, {4}, 2, 1, 1024, Padding::VALID},
    {"dw_c1024_r4_causal_n1", 1, 1, 1024, {2048}, 1024, {4}, 1, 1, 1024, Padding::CAUSAL},
    {"dw_c64_r3_small", 1, 8, 64, {128}, 64, {3}, 1, 1, 64, Padding::CAUSAL},
    {"grp2_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 512, Padding::SAME},
    {"grp4_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 256, Padding::SAME},
    {"grp4_c1024_r7_same", 1, 16, 1024, {2048}, 1024, {7}, 1, 1, 256, Padding::SAME},
    {"grp8_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 128, Padding::SAME},
    {"grp4_c1024_r3_causal_n1", 1, 1, 1024, {2048}, 1024, {3}, 1, 1, 256, Padding::CAUSAL},
    {"grp16_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 64, Padding::SAME},
    {"grp32_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 32, Padding::SAME},
    {"grp64_c512_r3_causal", 1, 16, 512, {1024}, 512, {3}, 1, 1, 8, Padding::CAUSAL},
    {"mix_c256_r3_causal", 1, 32, 256, {1024}, 256, {3}, 1, 1, 1, Padding::CAUSAL},
    {"mix_c1024_r3_causal", 1, 16, 1024, {1024}, 1024, {3}, 1, 1, 1, Padding::CAUSAL},
    {"audio_c80_c512_r3_same", 1, 8, 80, {3000}, 512, {3}, 1, 1, 1, Padding::SAME},
    {"grp32_c1024_r3_same_n1", 1, 1, 1024, {2048}, 1024, {3}, 1, 1, 32, Padding::SAME},

    {"r50_stem_7x7_s2", 2, 32, 3, {224, 224}, 64, {7, 7}, 2, 1, 1, Padding::SAME},
    {"r50_stem_7x7_s2_nodx", 2, 32, 3, {224, 224}, 64, {7, 7}, 2, 1, 1, Padding::SAME, false},
    {"r50_3x3_c64_56", 2, 32, 64, {56, 56}, 64, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_1x1_c256_c64_56", 2, 32, 256, {56, 56}, 64, {1, 1}, 1, 1, 1, Padding::VALID},
    {"r50_1x1_c64_c256_56", 2, 32, 64, {56, 56}, 256, {1, 1}, 1, 1, 1, Padding::VALID},
    {"r50_1x1_c256_c512_s2_56", 2, 32, 256, {56, 56}, 512, {1, 1}, 2, 1, 1, Padding::VALID},
    {"r50_3x3_c128_s2_56", 2, 32, 128, {56, 56}, 128, {3, 3}, 2, 1, 1, Padding::SAME},
    {"r50_3x3_c128_28", 2, 32, 128, {28, 28}, 128, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_3x3_c256_14", 2, 32, 256, {14, 14}, 256, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_3x3_c512_7", 2, 32, 512, {7, 7}, 512, {3, 3}, 1, 1, 1, Padding::SAME},
    {"mbv2_dw3x3_c144_56", 2, 32, 144, {56, 56}, 144, {3, 3}, 1, 1, 144, Padding::SAME},
    {"mbv2_dw3x3_c576_14", 2, 32, 576, {14, 14}, 576, {3, 3}, 1, 1, 576, Padding::SAME},
    {"mbv2_1x1_c24_c144_56", 2, 32, 24, {56, 56}, 144, {1, 1}, 1, 1, 1, Padding::VALID},
    {"mbv2_1x1_c144_c24_56", 2, 32, 144, {56, 56}, 24, {1, 1}, 1, 1, 1, Padding::VALID},
    {"cnx_dw7x7_c96_56", 2, 32, 96, {56, 56}, 96, {7, 7}, 1, 1, 96, Padding::SAME},
    {"cnx_dw7x7_c384_14", 2, 32, 384, {14, 14}, 384, {7, 7}, 1, 1, 384, Padding::SAME},
    {"rnx_3x3_c256_g32_28", 2, 32, 256, {28, 28}, 256, {3, 3}, 1, 1, 32, Padding::SAME},
    {"unet_3x3_c64_256", 2, 8, 64, {256, 256}, 64, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_3x3_c256_14_n1", 2, 1, 256, {14, 14}, 256, {3, 3}, 1, 1, 1, Padding::SAME},

    {"vid_3x3x3_c64_16x56", 3, 4, 64, {16, 56, 56}, 64, {3, 3, 3}, 1, 1, 1, Padding::SAME},
    {"vid_3x3x3_c128_8x28", 3, 8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 1, 1, Padding::SAME},
    {"vid_1x1x1_c256_c64_8x28", 3, 8, 256, {8, 28, 28}, 64, {1, 1, 1}, 1, 1, 1, Padding::VALID},
    {"vid_dw3x3x3_c128_8x28", 3, 8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 1, 128, Padding::SAME},
    {"vid_dw3x3x3_c64_16x56", 3, 4, 64, {16, 56, 56}, 64, {3, 3, 3}, 1, 1, 64, Padding::SAME},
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

uint64_t elementBytes(DataType dtype) { return dtype == DataType::FP32 ? 4 : 2; }

const char* paddingName(Padding padding) {
    switch (padding) {
        case Padding::CAUSAL:
            return "causal";
        case Padding::SAME:
            return "same";
        case Padding::VALID:
            return "valid";
    }
    return "?";
}

std::string joinDims(const std::vector<uint64_t>& dims) {
    std::string out;
    for (uint64_t d : dims) out += (out.empty() ? "" : "x") + std::to_string(d);
    return out;
}

std::string joinDims(const std::vector<uint32_t>& dims) {
    std::string out;
    for (uint32_t d : dims) out += (out.empty() ? "" : "x") + std::to_string(d);
    return out;
}

// One example's input dims: every convolution is channels-last, [spatial..., C].
std::vector<uint64_t> exampleDims(const Shape& shape) {
    std::vector<uint64_t> dims(shape.size.begin(), shape.size.end());
    dims.push_back(shape.c_in);
    return dims;
}

// The output's spatial size: same and causal keep ceil(in / stride), valid drops the filter's dilated reach.
std::vector<uint64_t> outputSize(const Shape& shape) {
    std::vector<uint64_t> out;
    for (size_t i = 0; i < shape.size.size(); ++i) {
        const uint64_t in = shape.size[i];
        if (shape.padding == Padding::VALID) {
            const uint64_t reach = static_cast<uint64_t>(shape.dilation) * (shape.filter[i] - 1) + 1;
            out.push_back(in >= reach ? (in - reach) / shape.stride + 1 : 0);
        } else {
            out.push_back((in + shape.stride - 1) / shape.stride);
        }
    }
    return out;
}

uint64_t product(const std::vector<uint64_t>& v) {
    uint64_t p = 1;
    for (uint64_t x : v) p *= x;
    return p;
}

uint64_t product(const std::vector<uint32_t>& v) {
    uint64_t p = 1;
    for (uint32_t x : v) p *= x;
    return p;
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string item = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) out.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

bool contains(const std::vector<std::string>& list, const std::string& item) {
    return std::find(list.begin(), list.end(), item) != list.end();
}

Tensor randomGpuTensor(DataType dtype, const std::vector<uint64_t>& dims, Stream& stream) {
    Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(dtype, dims));
    tensor.fillRandom(-1.0, 1.0, stream);
    return tensor;
}

std::string joinStages(const Impl::StampedExecutionPlan& plan) {
    std::string out;
    for (const std::string& name : plan.stageKindNames()) {
        if (!out.empty()) out += '|';
        out += name;
    }
    return out;
}

// Row lengths for a ragged mix (seeded, so every case and dtype sees the same rows).
std::vector<uint64_t> rowLengths(const std::string& mix, uint32_t rows, uint64_t max_row) {
    std::mt19937_64 rng(1813);
    const auto uniform = [&](uint64_t hi) { return 1 + rng() % std::max<uint64_t>(hi, 1); };
    std::vector<uint64_t> lengths(rows);
    for (uint32_t b = 0; b < rows; ++b) {
        if (mix == "full") {
            lengths[b] = max_row;
        } else if (mix == "uniform") {
            lengths[b] = uniform(max_row);
        } else if (mix == "short") {
            lengths[b] = uniform(max_row / 4);
        } else {
            throw std::invalid_argument("unknown lengths mix " + mix);
        }
    }
    return lengths;
}

std::string format(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string format(const char* fmt, ...) {
    char buffer[8192];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    return buffer;
}

// A name that says the shape: rank, batch, channels, size, filter, stride, dilation, groups, padding.
std::string shapeName(const char* prefix, const Shape& shape) {
    return format("%s%ud_n%u_c%llu-%llu_%s_k%s_s%u_d%u_g%u_%s", prefix, shape.rank, shape.n,
                  static_cast<unsigned long long>(shape.c_in), static_cast<unsigned long long>(shape.c_out),
                  joinDims(shape.size).c_str(), joinDims(shape.filter).c_str(), shape.stride, shape.dilation, shape.groups,
                  paddingName(shape.padding));
}

// The sweep: one factor at a time around a base shape per rank, so a weak region shows as a trend, not one bad row.
std::vector<Shape> sweepShapes() {
    std::vector<Shape> out;
    const auto add = [&](uint32_t rank, uint32_t n, uint64_t c_in, std::vector<uint64_t> size, uint64_t c_out,
                         std::vector<uint32_t> filter, uint32_t stride, uint32_t dilation, uint32_t groups, Padding padding) {
        Shape shape{"", rank, n, c_in, std::move(size), c_out, std::move(filter), stride, dilation, groups, padding};
        shape.name = shapeName("sw", shape);
        for (const Shape& existing : out) {
            if (existing.name == shape.name) return;
        }
        out.push_back(std::move(shape));
    };
    const Padding same = Padding::SAME;

    // conv2d, base: N 32, 128 -> 128 channels, 28 x 28, 3 x 3.
    const auto add2 = [&](uint32_t n, uint64_t c_in, uint64_t h, uint64_t w, uint64_t c_out, uint32_t r, uint32_t s_, uint32_t stride,
                          uint32_t dilation, uint32_t groups, Padding padding) {
        add(2, n, c_in, {h, w}, c_out, {r, s_}, stride, dilation, groups, padding);
    };
    add2(32, 128, 28, 28, 128, 3, 3, 1, 1, 1, same);
    for (uint64_t c : {8, 16, 32, 64, 256, 512, 1024}) add2(32, c, 28, 28, c, 3, 3, 1, 1, 1, same);  // channels
    for (uint64_t c : {3, 12, 20, 100}) add2(32, c, 28, 28, c, 3, 3, 1, 1, 1, same);                 // not a multiple of 8
    add2(32, 64, 56, 56, 256, 1, 1, 1, 1, 1, Padding::VALID);                                          // expand, project
    add2(32, 256, 56, 56, 64, 1, 1, 1, 1, 1, Padding::VALID);
    add2(32, 512, 7, 7, 2048, 1, 1, 1, 1, 1, Padding::VALID);
    add2(32, 2048, 7, 7, 512, 1, 1, 1, 1, 1, Padding::VALID);
    add2(32, 3, 112, 112, 32, 3, 3, 2, 1, 1, same);                                                    // a 3-channel stem
    for (uint64_t cg : {2, 4, 8, 16, 32, 64, 128}) add2(32, 256, 28, 28, 256, 3, 3, 1, 1, 256 / cg, same);  // groups
    for (uint64_t c : {32, 96, 384, 1024}) {                                                           // depthwise
        for (uint32_t k : {3, 5, 7}) add2(32, c, 28, 28, c, k, k, 1, 1, static_cast<uint32_t>(c), same);
    }
    add2(32, 96, 56, 56, 96, 3, 3, 2, 1, 96, same);
    add2(32, 384, 28, 28, 384, 3, 3, 1, 2, 384, same);
    for (uint32_t k : {1, 5, 7}) add2(32, 128, 28, 28, 128, k, k, 1, 1, 1, same);                      // filter size
    add2(32, 192, 17, 17, 192, 1, 7, 1, 1, 1, same);                                                   // 1 x 7, 7 x 1
    add2(32, 192, 17, 17, 192, 7, 1, 1, 1, 1, same);
    add2(32, 128, 28, 28, 128, 1, 1, 2, 1, 1, Padding::VALID);                                         // stride 2
    add2(32, 128, 28, 28, 128, 3, 3, 2, 1, 1, same);
    for (uint32_t d : {2, 4}) add2(32, 128, 28, 28, 128, 3, 3, 1, d, 1, same);                         // dilation
    for (uint64_t h : {7, 14, 56, 112}) add2(32, 128, h, h, 128, 3, 3, 1, 1, 1, same);                 // spatial size
    add2(32, 128, 16, 128, 128, 3, 3, 1, 1, 1, same);                                                  // not square
    for (uint32_t n : {1, 4, 128}) add2(n, 128, 28, 28, 128, 3, 3, 1, 1, 1, same);                     // batch
    add2(32, 128, 28, 28, 128, 3, 3, 1, 1, 1, Padding::VALID);                                         // padding

    // conv3d, base: N 8, 64 -> 64 channels, 8 x 28 x 28, 3 x 3 x 3.
    const auto add3 = [&](uint32_t n, uint64_t c_in, std::vector<uint64_t> size, uint64_t c_out, std::vector<uint32_t> filter,
                          uint32_t stride, uint32_t groups) {
        add(3, n, c_in, std::move(size), c_out, std::move(filter), stride, 1, groups, same);
    };
    add3(8, 64, {8, 28, 28}, 64, {3, 3, 3}, 1, 1);
    for (uint64_t c : {16, 256}) add3(8, c, {8, 28, 28}, c, {3, 3, 3}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {3, 3, 3}, 1, 64);    // depthwise
    add3(8, 64, {8, 28, 28}, 64, {5, 5, 5}, 1, 64);
    add3(8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 32);  // 4 channels a group
    add3(8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 8);   // 16 a group
    add3(8, 64, {8, 28, 28}, 64, {1, 1, 1}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {5, 5, 5}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {3, 1, 1}, 1, 1);     // (2+1)D: temporal only, spatial only
    add3(8, 64, {8, 28, 28}, 64, {1, 3, 3}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {3, 3, 3}, 2, 1);
    add3(32, 64, {4, 14, 14}, 64, {3, 3, 3}, 1, 1);
    add3(4, 64, {16, 56, 56}, 64, {3, 3, 3}, 1, 1);
    add3(1, 64, {8, 28, 28}, 64, {3, 3, 3}, 1, 1);

    // conv1d, base: N 16, 512 channels, 2048 wide, 3 taps. Dense: depthwise is the direct kernels' (at a stride or a
    // width that changes, up to 32 taps where the stride and the dilation share no factor), every other shape cuDNN's.
    const auto add1 = [&](uint32_t n, uint64_t c_in, uint64_t w, uint64_t c_out, uint32_t r, uint32_t stride, uint32_t dilation,
                          uint32_t groups, Padding padding) {
        add(1, n, c_in, {w}, c_out, {r}, stride, dilation, groups, padding);
    };
    add1(16, 512, 2048, 512, 3, 1, 1, 512, same);
    for (uint64_t c : {64, 256, 2048}) add1(16, c, 2048, c, 3, 1, 1, static_cast<uint32_t>(c), same);  // depthwise channels
    for (uint64_t c : {64, 256, 1024}) add1(16, c, 2048, c, 3, 1, 1, 1, same);                         // mixing channels
    for (uint64_t cg : {2, 4, 8, 16, 64}) add1(16, 512, 2048, 512, 3, 1, 1, static_cast<uint32_t>(512 / cg), same);
    add1(16, 512, 2048, 512, 3, 1, 1, 1, same);
    for (uint32_t r : {1, 7, 15, 23, 31, 39, 47, 51, 55, 59, 63, 127}) add1(16, 512, 2048, 512, r, 1, 1, 512, same);  // depthwise taps
    for (uint32_t r : {1, 7}) add1(16, 512, 2048, 512, r, 1, 1, 1, same);                              // mixing taps
    add1(16, 512, 2048, 512, 4, 1, 1, 512, Padding::CAUSAL);
    add1(16, 512, 2048, 512, 3, 2, 1, 512, same);                                                      // stride
    add1(16, 512, 2048, 512, 3, 2, 1, 1, same);
    add1(16, 512, 2048, 512, 7, 2, 1, 512, same);                                                      // depthwise: stride and taps
    add1(16, 512, 2048, 512, 15, 4, 1, 512, same);
    for (uint32_t r : {47, 63}) add1(16, 512, 2048, 512, r, 2, 1, 512, same);                          // long filters at a stride
    add1(16, 512, 2048, 512, 33, 8, 1, 512, same);  // a strand that holds 240 floats with 34 sums: a long window of x
    add1(16, 512, 2048, 512, 3, 1, 1, 512, Padding::VALID);                                            // the rows shorten
    for (uint32_t d : {2, 8}) add1(16, 512, 2048, 512, 3, 1, d, 512, same);                            // dilation
    for (uint32_t r : {7, 15, 31, 63}) add1(16, 512, 2048, 512, r, 1, 2, 512, same);                   // dilation and taps
    add1(128, 512, 128, 512, 3, 1, 1, 512, same);                                                      // width, batch
    add1(2, 512, 16384, 512, 3, 1, 1, 512, same);
    add1(1, 512, 2048, 512, 3, 1, 1, 512, same);
    add1(16, 512, 2048, 2048, 1, 1, 1, 1, same);
    return out;
}

// Random shapes from seed, for the corners the sweep misses: a rank, channels (multiples of 8 and not), a channels a
// group from depthwise to dense, filter, stride, dilation, padding and size; then the largest batch (of 1 ... 64) that
// keeps the training footprint under 512 MiB and the forward under 0.5 TFLOP.
std::vector<Shape> randomShapes(uint32_t count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const auto pick = [&](const auto& list) { return list[rng() % list.size()]; };
    const auto chance = [&](double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p; };
    const std::vector<uint64_t> channels = {3, 4, 8, 12, 16, 24, 32, 48, 64, 96, 100, 128, 192, 256, 384, 512, 768, 1024};
    std::vector<Shape> out;
    for (uint32_t attempt = 0; out.size() < count && attempt < 100 * count; ++attempt) {
        Shape shape;
        const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        shape.rank = r < 0.3 ? 1 : r < 0.75 ? 2 : 3;
        shape.c_in = pick(channels);
        const double g = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        uint64_t per_group = shape.c_in;  // dense
        if (g < 0.25) {
            per_group = 1;
        } else if (g < 0.45) {
            per_group = pick(std::vector<uint64_t>{2, 4, 8});
        } else if (g < 0.6) {
            per_group = pick(std::vector<uint64_t>{16, 32, 64});
        }
        if (shape.c_in % per_group != 0) per_group = shape.c_in;
        shape.groups = static_cast<uint32_t>(shape.c_in / per_group);
        if (per_group == 1) {
            shape.c_out = shape.c_in;
        } else {
            const double ratio = pick(std::vector<double>{0.25, 0.5, 1.0, 1.0, 2.0, 4.0});
            shape.c_out = std::max<uint64_t>(shape.groups, static_cast<uint64_t>(std::llround(shape.c_in * ratio)) / shape.groups * shape.groups);
        }
        uint32_t k = 1;
        if (shape.rank == 1) {
            k = pick(std::vector<uint32_t>{1, 3, 4, 7, 15, 31});
        } else if (shape.rank == 2) {
            k = pick(std::vector<uint32_t>{1, 3, 3, 3, 5, 7});
        } else {
            k = pick(std::vector<uint32_t>{1, 3, 3});
        }
        shape.filter.assign(shape.rank, k);
        shape.stride = chance(0.25) ? 2 : 1;
        shape.dilation = k > 1 && chance(0.15) ? 2 : 1;
        if (shape.rank == 1 && (k % 2 == 0 || chance(0.3))) {
            shape.padding = Padding::CAUSAL;
        } else {
            shape.padding = chance(0.15) ? Padding::VALID : Padding::SAME;
        }
        if (shape.rank == 1) {
            shape.size = {pick(std::vector<uint64_t>{128, 512, 1024, 2048, 4096, 16384})};
        } else if (shape.rank == 2) {
            const uint64_t h = pick(std::vector<uint64_t>{7, 14, 28, 56, 112});
            shape.size = {h, chance(0.2) ? 2 * h : h};
        } else {
            const uint64_t h = pick(std::vector<uint64_t>{14, 28, 56});
            shape.size = {pick(std::vector<uint64_t>{4, 8, 16}), h, h};
        }
        shape.n = 1;
        const auto fits = [&](uint32_t n) {
            Shape trial = shape;
            trial.n = n;
            uint64_t out_positions = n;
            for (size_t i = 0; i < trial.size.size(); ++i) {
                const uint64_t in = trial.size[i];
                if (trial.padding == Padding::VALID) {
                    const uint64_t reach = static_cast<uint64_t>(trial.dilation) * (trial.filter[i] - 1) + 1;
                    if (in < reach) return false;
                    out_positions *= (in - reach) / trial.stride + 1;
                } else {
                    out_positions *= (in + trial.stride - 1) / trial.stride;
                }
            }
            uint64_t in_positions = n;
            for (uint64_t s : trial.size) in_positions *= s;
            const double bytes = 4.0 * (2.0 * in_positions * trial.c_in + 2.0 * out_positions * trial.c_out);
            const double flop = 2.0 * out_positions * trial.c_out * (trial.c_in / trial.groups) * product(trial.filter);
            return bytes <= 512.0 * 1024 * 1024 && flop <= 0.5e12;
        };
        if (!fits(1)) continue;
        for (uint32_t n : {64u, 32u, 16u, 8u, 4u, 2u}) {
            if (fits(n)) {
                shape.n = n;
                break;
            }
        }
        shape.name = shapeName(format("rnd%llu_%zu_", static_cast<unsigned long long>(seed), out.size()).c_str(), shape);
        out.push_back(std::move(shape));
    }
    return out;
}

// The roof for a dtype: one large cuBLAS GEMM (8192^3), FP32 accumulation, TF32 compute for FP32 storage, the best of
// five samples of four runs. Measured rather than taken from a spec sheet, as the copy curve is.
double gemmTflops(DataType dtype, Stream& stream) {
    constexpr int64_t n = 8192;
    const Tensor a = randomGpuTensor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}, stream);
    const Tensor b = randomGpuTensor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}, stream);
    Tensor c(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()),
             TensorDescriptor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}));
    stream.synchronize();
    const cudaDataType_t type = dtype == DataType::FP32 ? CUDA_R_32F : dtype == DataType::BF16 ? CUDA_R_16BF : CUDA_R_16F;
    const cublasComputeType_t compute = dtype == DataType::FP32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
    cublasSetStream(handle, stream.getStream());
    const float alpha = 1.0f, beta = 0.0f;
    const auto gemm = [&]() {
        const cublasStatus_t status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, a.getMemPtr(), type, n,
                                                   b.getMemPtr(), type, n, &beta, c.getMemPtr(), type, n, compute,
                                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed");
    };
    for (int i = 0; i < 3; ++i) gemm();
    double best_us = 1e30;
    for (int sample = 0; sample < 5; ++sample) {
        Event start = stream.putEvent(true);
        for (int i = 0; i < 4; ++i) gemm();
        Event stop = stream.putEvent(true, true);
        best_us = std::min(best_us, 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / 4.0);
    }
    cublasDestroy(handle);
    return 2.0 * n * n * n / (best_us * 1e6);
}

// One instance's plan: what to run, with which runtime scalars, and the stream it was stamped on. stage >= 0 runs that
// stage alone (StampedExecutionPlan::runStageForDiagnostics).
struct InstancePlan {
    std::shared_ptr<Impl::StampedExecutionPlan> plan;
    std::unordered_map<std::string, float> runtime_scalars;
    int stage = -1;
};

struct Timing {
    double cold_us = 0.0;
    double warm_us = 0.0;
    double hop_us = 0.0;   // per run, subtracted from cold_us (chained only)
    uint64_t launches = 0; // runs per sample
    bool chained = false;
};

// Rotating runs of one plan per instance (see the file comment).
class RotationTimer {
   public:
    RotationTimer(int samples, double interval_us, Stream& bench) : samples_(samples), interval_us_(interval_us), bench_(bench) {}

    Timing time(const std::vector<InstancePlan>& instances) {
        Timing timing;
        if (instances.empty()) throw std::runtime_error("no instances to time");
        std::vector<Stream> streams;
        for (const InstancePlan& instance : instances) {
            if (instance.plan == nullptr) throw std::runtime_error("an instance has no stamped plan");
            const bool bound = instance.plan->runsOnlyOnStampingStream();
            timing.chained = timing.chained || bound;
            streams.push_back(instance.plan->stampingStream());
        }
        const size_t count = instances.size();

        // One run of instance i. Chained: on its stamping stream, after the run before it (prev).
        std::optional<Event> prev;
        const auto run = [&](size_t i) {
            const InstancePlan& instance = instances[i];
            if (!timing.chained) {
                runPlan(instance, bench_);
                return;
            }
            Stream& stream = streams[i];
            if (prev.has_value()) stream.waitEvent(prev.value());
            runPlan(instance, stream);
            prev = stream.putEvent();
        };
        const auto hop = [&](size_t i) {
            Stream& stream = streams[i];
            if (prev.has_value()) stream.waitEvent(prev.value());
            prev = stream.putEvent();
        };
        const auto finish = [&]() {
            if (timing.chained && prev.has_value()) bench_.waitEvent(prev.value());
        };
        const auto syncAll = [&]() {
            bench_.synchronize();
            for (Stream& stream : streams) stream.synchronize();
        };

        // Load every instance once; then a probe of one round, behind a hold, for the per-run time and the host's
        // queueing time.
        for (size_t i = 0; i < count; ++i) run(i);
        finish();
        syncAll();
        prev.reset();
        Impl::holdStreamForTimingContest(bench_, 2000);
        Event probe_start = bench_.putEvent(true);
        if (timing.chained) prev = probe_start;
        const auto queue_start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < count; ++i) run(i);
        finish();
        const double host_per_run_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count() / count;
        Event probe_stop = bench_.putEvent(true, true);
        const double probe_us = 1000.0 * probe_stop.synchronizeAndReportElapsedTimeInMilliseconds(probe_start) / count;
        syncAll();
        prev.reset();

        // Runs per sample: about interval_us of GPU time, at least one round, and few enough that the host queues them
        // within the hold's reach.
        uint64_t launches = Cold::launchesPerSample(probe_us, interval_us_, 16384);
        launches = std::max<uint64_t>(launches, count);
        const double host_cap = 15000.0 / std::max(host_per_run_us, 0.1);
        launches = std::max<uint64_t>(1, std::min<uint64_t>(launches, static_cast<uint64_t>(host_cap)));
        timing.launches = launches;
        const uint32_t hold_us = static_cast<uint32_t>(std::clamp(1.3 * host_per_run_us * launches + 100.0, 100.0, 20000.0));

        // Samples: hold, start, `launches` runs round robin, stop.
        const auto sample = [&](const std::function<void(size_t)>& step) {
            prev.reset();
            Impl::holdStreamForTimingContest(bench_, hold_us);
            Event start = bench_.putEvent(true);
            if (timing.chained) prev = start;
            size_t next = 0;
            for (uint64_t l = 0; l < launches; ++l) {
                step(next);
                next = next + 1 == count ? 0 : next + 1;
            }
            finish();
            Event stop = bench_.putEvent(true, true);
            const double us = 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / static_cast<double>(launches);
            syncAll();
            return us;
        };
        std::vector<double> cold, hops;
        for (int s = 0; s < samples_; ++s) {
            cold.push_back(sample(run));
            if (timing.chained) hops.push_back(sample(hop));
        }
        timing.cold_us = Cold::median(cold);
        if (timing.chained) {
            timing.hop_us = Cold::median(hops);
            timing.cold_us = std::max(timing.cold_us - timing.hop_us, 0.0);
        }

        // Warm: the first instance back to back on its own stream (or the benchmark's).
        Stream warm_stream = timing.chained ? streams[0] : bench_;
        const InstancePlan& first = instances[0];
        for (int i = 0; i < 3; ++i) runPlan(first, warm_stream);
        warm_stream.synchronize();
        std::vector<double> warm;
        for (int s = 0; s < samples_; ++s) {
            Impl::holdStreamForTimingContest(warm_stream, hold_us);
            Event start = warm_stream.putEvent(true);
            for (uint64_t l = 0; l < launches; ++l) runPlan(first, warm_stream);
            Event stop = warm_stream.putEvent(true, true);
            warm.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / static_cast<double>(launches));
        }
        timing.warm_us = Cold::median(warm);
        return timing;
    }

   private:
    static void runPlan(const InstancePlan& instance, Stream& stream) {
        if (instance.stage >= 0) {
            instance.plan->runStageForDiagnostics(static_cast<size_t>(instance.stage), stream, instance.runtime_scalars);
            return;
        }
        if (instance.runtime_scalars.empty()) {
            instance.plan->runOn(stream);
        } else {
            instance.plan->runOn(stream, instance.runtime_scalars);
        }
    }

    int samples_;
    double interval_us_;
    Stream& bench_;
};

// Each stage of the instances' plan timed by itself ("a|b|c" in microseconds); a one-stage plan is its whole time.
std::string stageTimes(RotationTimer& timer, const std::vector<InstancePlan>& instances, double whole_us) {
    const size_t stages = instances.front().plan->stageCountForDiagnostics();
    if (stages <= 1) return format("%.2f", whole_us);
    std::string out;
    for (size_t stage = 0; stage < stages; ++stage) {
        std::vector<InstancePlan> one = instances;
        for (InstancePlan& instance : one) instance.stage = static_cast<int>(stage);
        out += (out.empty() ? "" : "|") + format("%.2f", timer.time(one).cold_us);
    }
    return out;
}

// A placed network around one convolution layer, after one pass through the layer's own forward (and backward when
// training), so its plans are stamped and hold this pass's state.
struct PlacedLayer {
    std::unique_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Impl::CustomLayer> layer;
    std::string engine;
};

std::shared_ptr<Api::Activation> activationFor(const std::string& activation) {
    if (activation == "relu") return Api::Relu::Builder().build();
    if (activation == "gelu") return Api::Gelu::Builder().build();
    if (activation == "none") return nullptr;
    throw std::invalid_argument("unknown activation " + activation);
}

PlacedLayer placeLayer(const Shape& shape,
                       bool ragged,
                       DataType dtype,
                       const std::string& activation,
                       const std::vector<uint64_t>& host_offsets,
                       bool inference,
                       Stream& stream) {
    PlacedLayer out;
    out.network = std::make_unique<Api::Network>(shape.name + (ragged ? "_ragged" : "_dense") + (inference ? "_infer" : "_train"));
    Api::Network& network = *out.network;

    std::optional<Api::RaggedTensor> ragged_input;
    std::optional<Api::Tensor> feature_input;
    if (ragged) {
        ragged_input = Api::RaggedNetworkInput::Builder()
                           .network(network)
                           .name("tokens")
                           .valuesDataType(dtype)
                           .offsetsDataType(DataType::UINT32)
                           .trailingDimensions({shape.c_in})
                           .maxValuesPerRow(shape.size[0])
                           .build();
    } else {
        const std::vector<uint64_t> dims = exampleDims(shape);
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions(dims).dataType(dtype).build();
        feature_input = input.getFeatureOutput().value();
    }
    // The rivet makes the layer compute dX, as a layer inside a model does; without it the layer reads the network
    // input, as a stem does, and computes no dX.
    const Api::Tensor input_values = ragged ? ragged_input->getValues() : feature_input.value();
    std::optional<Api::GradientRivet> input_rivet;
    if (shape.input_gradient) input_rivet = Api::GradientRivet::Builder().network(network).tensor(input_values).build();
    const Api::Tensor riveted = shape.input_gradient ? input_rivet->getFeatureOutput().value() : input_values;
    const std::shared_ptr<Api::Activation> act = activationFor(activation);

    uint64_t layer_id = 0;
    Api::Tensor conv_output;
    if (shape.rank == 1) {
        Api::Convolution1d::Builder builder;
        builder.network(network).numOutputChannels(static_cast<uint32_t>(shape.c_out)).filterWidth(shape.filter[0]).groups(shape.groups).hasBias(true);
        if (ragged) {
            builder.featureInput(Api::RaggedTensor(riveted, ragged_input->getRowPartitionToken(), shape.size[0]));
        } else {
            builder.featureInput(riveted);
            builder.stride(shape.stride);
        }
        builder.dilation(shape.dilation);
        if (shape.padding == Padding::CAUSAL) {
            builder.causalPadding();
        } else if (shape.padding == Padding::SAME) {
            builder.samePadding();
        } else {
            builder.validPadding();
        }
        if (act != nullptr) {
            builder.activation(act);
        } else {
            builder.noActivation();
        }
        Api::Convolution1d conv = builder.build();
        out.engine = conv.usesDirectKernel() ? "direct" : conv.usesMixingGemm() ? "gemm_fold" : "cudnn";
        conv_output = ragged ? conv.getRaggedFeatureOutput()->getValues() : conv.getFeatureOutput().value();
        layer_id = conv.getId();
    } else if (shape.rank == 2) {
        if (shape.padding == Padding::CAUSAL) throw std::invalid_argument("conv2d has no causal padding");
        Api::Convolution2d::Builder builder;
        builder.network(network)
            .featureInput(riveted)
            .numOutputChannels(static_cast<uint32_t>(shape.c_out))
            .filterHeight(shape.filter[0])
            .filterWidth(shape.filter[1])
            .groups(shape.groups)
            .verticalStride(shape.stride)
            .horizontalStride(shape.stride)
            .dilation(shape.dilation)
            .hasBias(true);
        if (shape.padding == Padding::SAME) {
            builder.samePadding();
        } else {
            builder.validPadding();
        }
        if (act != nullptr) {
            builder.activation(std::shared_ptr<Api::Activation>(act));
        } else {
            builder.noActivation();
        }
        Api::Convolution2d conv = builder.build();
        out.engine = "cudnn";
        conv_output = conv.getFeatureOutput().value();
        layer_id = conv.getId();
    } else {
        if (shape.padding == Padding::CAUSAL) throw std::invalid_argument("conv3d has no causal padding");
        Api::Convolution3d::Builder builder;
        builder.network(network)
            .featureInput(riveted)
            .numOutputChannels(static_cast<uint32_t>(shape.c_out))
            .filterDepth(shape.filter[0])
            .filterHeight(shape.filter[1])
            .filterWidth(shape.filter[2])
            .groups(shape.groups)
            .depthStride(shape.stride)
            .verticalStride(shape.stride)
            .horizontalStride(shape.stride)
            .dilation(shape.dilation)
            .hasBias(true);
        if (shape.padding == Padding::SAME) {
            builder.samePadding();
        } else {
            builder.validPadding();
        }
        if (act != nullptr) {
            builder.activation(act);
        } else {
            builder.noActivation();
        }
        Api::Convolution3d conv = builder.build();
        out.engine = "cudnn";
        conv_output = conv.getFeatureOutput().value();
        layer_id = conv.getId();
    }

    Api::GradientRivet output_rivet = Api::GradientRivet::Builder().network(network).tensor(conv_output).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(output_rivet.getFeatureOutput().value())
                                    .dataType(dtype)
                                    .build();
    (void)Api::Sgd::Builder().network(network).initialLearningRate(1e-20f).decay(0.0f).momentum(0.0f).build();

    out.placed = network.place(shape.n, inference);
    if (out.placed == nullptr) throw std::runtime_error("placement failed");
    Impl::StampedNetwork& stamped = out.placed->getStampedNetwork(0);
    out.layer = std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(layer_id));
    auto physical_output = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    if (out.layer == nullptr || physical_output == nullptr) throw std::runtime_error("the physical layer is not a CustomLayer");

    // One pass through the layer's own code.
    if (ragged) {
        const uint64_t capacity = static_cast<uint64_t>(shape.n) * shape.size[0];
        Tensor offsets_host(TensorPlacement(TensorPlacement::MemDevices::CPU),
                            TensorDescriptor(DataType::UINT32, {static_cast<uint64_t>(shape.n) + 1}));
        for (uint32_t i = 0; i <= shape.n; ++i) offsets_host.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(host_offsets[i]);
        // The network's managed offsets input (StampedNetwork.h exposes it under THOR_GTEST, as thor_tests builds it).
        stamped.getManagedPartitionOffsetsInputForTest(ragged_input->getRowPartitionId())
            ->forwardRowPartitionOffsets(offsets_host,
                                         false,
                                         Impl::RowPartitionDescriptor(shape.n, capacity, DataType::UINT32, shape.size[0]),
                                         shape.n,
                                         host_offsets);
        const Tensor values = randomGpuTensor(dtype, {capacity, shape.c_in}, stream);
        stream.synchronize();
        stamped.getNamedInput("tokens.values")->forward(values, false, shape.n);
    } else {
        std::vector<uint64_t> dims = {shape.n};
        const std::vector<uint64_t> example = exampleDims(shape);
        dims.insert(dims.end(), example.begin(), example.end());
        const Tensor x = randomGpuTensor(dtype, dims, stream);
        stream.synchronize();
        stamped.getNamedInput("input")->forward(x, false, shape.n);
    }
    physical_output->getOutputReadyEvent().synchronize();
    if (!inference) {
        Tensor error_input = out.layer->getErrorInputs()[0].value();
        Stream layer_stream = out.layer->getStreams()[0];
        error_input.fillRandom(-1.0, 1.0, layer_stream);
        out.layer->backward(error_input, shape.n);
        if (out.layer->getGradientUpdateStream().has_value()) {
            Stream gradient_stream = out.layer->getGradientUpdateStream().value();
            gradient_stream.synchronize();
        }
        layer_stream.synchronize();
    }
    return out;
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

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> layers = {"conv1d", "conv2d", "conv3d"};
    std::vector<std::string> layouts = {"dense", "ragged"};
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::vector<std::string> activations = {"gelu", "relu"};
    std::vector<std::string> length_mixes = {"full", "uniform"};
    std::vector<std::string> modes = {"train", "infer"};
    std::vector<std::string> only_cases;
    bool depthwise_only = false;
    std::vector<std::string> suites = {"production"};
    uint32_t random_count = 24;
    uint64_t seed = 1;
    bool stage_times = true;
    int samples = 9;
    double interval_us = 1000.0;
    uint64_t max_instances = 64;
    std::string csv_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&](const char* prefix) { return arg.substr(std::string(prefix).size()); };
        if (arg.rfind("--suite=", 0) == 0) {
            suites = splitList(value("--suite="));
        } else if (arg.rfind("--random=", 0) == 0) {
            random_count = static_cast<uint32_t>(std::stoul(value("--random=")));
        } else if (arg.rfind("--seed=", 0) == 0) {
            seed = std::stoull(value("--seed="));
        } else if (arg == "--no-stages") {
            stage_times = false;
        } else if (arg.rfind("--layers=", 0) == 0) {
            layers = splitList(value("--layers="));
        } else if (arg.rfind("--layouts=", 0) == 0) {
            layouts = splitList(value("--layouts="));
        } else if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(value("--dtypes="));
        } else if (arg.rfind("--activations=", 0) == 0) {
            activations = splitList(value("--activations="));
        } else if (arg.rfind("--lengths=", 0) == 0) {
            length_mixes = splitList(value("--lengths="));
        } else if (arg.rfind("--modes=", 0) == 0) {
            modes = splitList(value("--modes="));
        } else if (arg.rfind("--case=", 0) == 0) {
            only_cases = splitList(value("--case="));
        } else if (arg.rfind("--samples=", 0) == 0) {
            samples = std::max(3, std::stoi(value("--samples=")));
        } else if (arg.rfind("--interval-us=", 0) == 0) {
            interval_us = std::max(50.0, std::stod(value("--interval-us=")));
        } else if (arg.rfind("--max-instances=", 0) == 0) {
            max_instances = std::max<uint64_t>(1, std::stoull(value("--max-instances=")));
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = value("--csv=");
        } else if (arg == "--depthwise") {
            depthwise_only = true;
        } else {
            std::fprintf(stderr,
                         "usage: %s [--suite=production[,sweep,random]] [--random=24] [--seed=1] "
                         "[--layers=conv1d,conv2d,conv3d] [--layouts=dense,ragged] [--dtypes=bf16,fp32] "
                         "[--activations=gelu,relu[,none]] [--lengths=full,uniform[,short]] [--case=NAME[,NAME...]] "
                         "[--modes=train,infer] [--samples=9] [--interval-us=1000] [--max-instances=64] [--no-stages] "
                         "[--csv=FILE] [--depthwise]\n",
                         argv[0]);
            return 2;
        }
    }
    std::vector<DataType> dtypes;
    for (const std::string& name : dtype_names) {
        if (name == "fp32") {
            dtypes.push_back(DataType::FP32);
        } else if (name == "bf16") {
            dtypes.push_back(DataType::BF16);
        } else if (name == "fp16") {
            dtypes.push_back(DataType::FP16);
        } else {
            std::fprintf(stderr, "unknown dtype %s\n", name.c_str());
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
    Stream bench(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);
    RotationTimer timer(samples, interval_us, bench);
    const bool train = contains(modes, "train");
    const bool infer = contains(modes, "infer");
    const auto layerName = [](uint32_t rank) { return rank == 1 ? "conv1d" : rank == 2 ? "conv2d" : "conv3d"; };

    // The cases, by suite.
    std::vector<std::pair<std::string, Shape>> catalog;
    for (const std::string& suite : suites) {
        std::vector<Shape> shapes;
        if (suite == "production") {
            shapes = kShapes;
        } else if (suite == "sweep") {
            shapes = sweepShapes();
        } else if (suite == "random") {
            shapes = randomShapes(random_count, seed);
        } else {
            std::fprintf(stderr, "unknown suite %s\n", suite.c_str());
            return 2;
        }
        for (Shape& shape : shapes) catalog.emplace_back(suite, std::move(shape));
    }

    // The copy curve, over the forward and backward bytes of the selected cases.
    std::vector<const std::pair<std::string, Shape>*> selected;
    uint64_t min_moved = ~0ULL, max_moved = 0;
    for (const auto& entry : catalog) {
        const Shape& shape = entry.second;
        if (!contains(layers, layerName(shape.rank))) continue;
        if (!only_cases.empty() && !contains(only_cases, shape.name)) continue;
        if (depthwise_only && !(shape.groups == shape.c_in && shape.c_in == shape.c_out)) continue;
        selected.push_back(&entry);
        for (DataType dtype : dtypes) {
            const uint64_t eb = elementBytes(dtype);
            const uint64_t x = shape.n * shape.c_in * product(shape.size) * eb;
            const uint64_t w = shape.c_out * (shape.c_in / shape.groups) * product(shape.filter) * eb;
            const uint64_t y = shape.n * shape.c_out * product(outputSize(shape)) * eb;
            min_moved = std::min(min_moved, x + w + y);
            max_moved = std::max(max_moved, 2 * x + y + 2 * w);
        }
    }
    if (selected.empty()) {
        std::fprintf(stderr, "no cases selected\n");
        return 2;
    }
    const TensorPlacement gpu_placement(TensorPlacement::MemDevices::GPU, gpu);
    const uint64_t ring_bytes = std::max<uint64_t>(512 * Cold::MiB, 2 * Cold::Ring::span(max_moved / 2) + 256);
    Cold::CopyCurve copy_curve;
    {
        Cold::Ring copy_in(gpu_placement, ring_bytes), copy_out(gpu_placement, ring_bytes);
        uint64_t floor_moved = 4096;
        while (floor_moved * 2 <= min_moved) floor_moved *= 2;
        copy_curve = Cold::copyCurve(copy_in, copy_out, bench, std::max<uint64_t>(max_moved, 4096), interval_us, floor_moved);
    }
    std::printf("# l2_bytes=%llu samples=%d interval_us=%.0f max_instances=%llu\n", static_cast<unsigned long long>(l2_bytes), samples,
                interval_us, static_cast<unsigned long long>(max_instances));
    {
        const auto kernelsName = [](Impl::DenseKernels kernels) {
            return kernels == Impl::DenseKernels::DENSE ? "dense" : kernels == Impl::DenseKernels::RAGGED ? "ragged" : "measured";
        };
        // "rule" where a switch is not set: the backward's own launch is not a share of the blocks, and its pass is
        // the kernel's choice.
        const auto orRule = [](const std::string& set) { return set.empty() ? std::string("rule") : set; };
        const auto shareName = [](std::optional<double> share) {
            char text[32] = "";
            if (share.has_value()) std::snprintf(text, sizeof(text), "%g", share.value());
            return std::string(text);
        };
        const auto stepsName = [](std::optional<uint32_t> steps) { return steps.has_value() ? std::to_string(steps.value()) : std::string(); };
        std::printf("# conv1d_dense_kernels forward=%s backward=%s forward_grid=%s backward_grid=%s backward_pass=%s\n",
                    kernelsName(Impl::denseForwardKernels()), kernelsName(Impl::denseBackwardKernels()),
                    orRule(shareName(Impl::denseForwardGridMultiple())).c_str(), orRule(shareName(Impl::denseBackwardGridMultiple())).c_str(),
                    orRule(stepsName(Impl::denseBackwardPassSteps())).c_str());
    }
    std::unordered_map<int, double> gemm_tflops;
    for (DataType dtype : dtypes) {
        gemm_tflops[static_cast<int>(dtype)] = gemmTflops(dtype, bench);
        std::printf("# gemm_tflops %s=%.1f\n", dtypeName(dtype), gemm_tflops[static_cast<int>(dtype)]);
    }

    out.row("path,layer,layout,case,dtype,activation,engine,lengths,n,c_in,size,c_out,filter,stride,dilation,groups,padding,active,"
            "fwd_us,fwd_warm_us,train_fwd_us,bwd_us,bwd_warm_us,step_us,fwd_tbps,bwd_tbps,copy_tbps,fwd_of_copy,bwd_of_copy,"
            "instances,rotation_mib,chained,hop_us,launches,fwd_stages,bwd_stages,input_gradient,gflop,fwd_tflops,bwd_tflops,"
            "gemm_tflops,fwd_roof_us,bwd_roof_us,fwd_of_roof,bwd_of_roof,regime,infer_place_ms,train_place_ms,fwd_stage_us,"
            "train_fwd_stage_us,bwd_stage_us");
    std::vector<std::string> summary;

    for (const auto* entry : selected) {
        const std::string& suite = entry->first;
        const Shape& shape = entry->second;
        for (const std::string& layout : layouts) {
            const bool ragged = layout == "ragged";
            // Ragged is conv1d's, and keeps each row's length: stride 1, causal or same padding.
            if (ragged && (shape.rank != 1 || shape.stride != 1 || shape.padding == Padding::VALID)) continue;
            const std::vector<std::string> mixes = ragged ? length_mixes : std::vector<std::string>{"-"};
            const std::vector<uint64_t> out_size = ragged ? shape.size : outputSize(shape);
            for (const std::string& mix : mixes) {
                std::vector<uint64_t> host_offsets;
                uint64_t active = 0;
                if (ragged) {
                    const std::vector<uint64_t> lengths = rowLengths(mix, shape.n, shape.size[0]);
                    host_offsets.assign(shape.n + 1, 0);
                    for (uint32_t b = 0; b < shape.n; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                    active = host_offsets.back();
                } else {
                    active = static_cast<uint64_t>(shape.n) * product(out_size);
                }
                for (DataType dtype : dtypes) {
                    const uint64_t eb = elementBytes(dtype);
                    const uint64_t x_positions = ragged ? active : static_cast<uint64_t>(shape.n) * product(shape.size);
                    const uint64_t x_bytes = x_positions * shape.c_in * eb;
                    const uint64_t y_bytes = active * shape.c_out * eb;
                    const uint64_t w_bytes = shape.c_out * (shape.c_in / shape.groups) * product(shape.filter) * eb;
                    const uint64_t fwd_bytes = x_bytes + w_bytes + y_bytes;
                    // The backward reads x and dY and writes dW (and dX when the layer computes it); w is read for dX.
                    const uint64_t bwd_bytes = (shape.input_gradient ? 2 : 1) * x_bytes + y_bytes + 2 * w_bytes;
                    const double copy_us = copy_curve.us(static_cast<double>(fwd_bytes));
                    // The roof: the larger of the FLOP time at the GEMM's rate and the copy time of the bytes.
                    const double fwd_flop =
                        2.0 * static_cast<double>(active) * shape.c_out * (shape.c_in / shape.groups) * product(shape.filter);
                    const double bwd_flop = (shape.input_gradient ? 2.0 : 1.0) * fwd_flop;
                    const double peak = gemm_tflops.at(static_cast<int>(dtype));
                    const double fwd_flop_us = fwd_flop / (peak * 1e6);
                    const double fwd_roof_us = std::max(fwd_flop_us, copy_us);
                    const double bwd_roof_us = std::max(bwd_flop / (peak * 1e6), copy_curve.us(static_cast<double>(bwd_bytes)));
                    const char* regime = fwd_flop_us > copy_us ? "compute" : "memory";
                    const double copy_tbps = copy_us > 0.0 ? static_cast<double>(fwd_bytes) / (copy_us * 1e6) : 0.0;
                    // Instances: between two runs of one, the others move at least 3 x L2.
                    const uint64_t footprint = std::max<uint64_t>(bwd_bytes + y_bytes, 1);
                    const uint64_t instances = std::clamp<uint64_t>(1 + Cold::ceilDiv(3 * l2_bytes, footprint), 2, max_instances);

                    for (const std::string& activation : activations) {
                        try {
                            std::string engine = "-";
                            std::string fwd_stages = "-", bwd_stages = "-";
                            std::string fwd_stage_us = "-", train_fwd_stage_us = "-", bwd_stage_us = "-";
                            double infer_place_ms = 0.0, train_place_ms = 0.0;
                            const auto placeTimed = [&](bool inference, double& first_ms) {
                                const auto start = std::chrono::steady_clock::now();
                                PlacedLayer placed_layer = placeLayer(shape, ragged, dtype, activation, host_offsets, inference, bench);
                                if (first_ms == 0.0) {
                                    first_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                                }
                                return placed_layer;
                            };
                            Timing fwd, train_fwd, bwd;
                            if (infer) try {
                                std::vector<PlacedLayer> placed;
                                std::vector<InstancePlan> plans;
                                for (uint64_t i = 0; i < instances; ++i) {
                                    placed.push_back(placeTimed(/*inference=*/true, infer_place_ms));
                                    const Impl::CustomLayer::StampedPlansForDiagnostics stamped =
                                        placed.back().layer->stampedPlansForDiagnostics(true);
                                    if (stamped.forward == nullptr) throw std::runtime_error("the inference forward plan is not stamped");
                                    plans.push_back({stamped.forward, {}});
                                }
                                engine = placed.front().engine;
                                fwd_stages = joinStages(*plans.front().plan);
                                fwd = timer.time(plans);
                                if (stage_times) fwd_stage_us = stageTimes(timer, plans, fwd.cold_us);
                            } catch (const std::exception& e) {
                                throw std::runtime_error(std::string("inference: ") + e.what());
                            }
                            if (train) try {
                                std::vector<PlacedLayer> placed;
                                std::vector<InstancePlan> forwards, backwards;
                                for (uint64_t i = 0; i < instances; ++i) {
                                    placed.push_back(placeTimed(/*inference=*/false, train_place_ms));
                                    const Impl::CustomLayer::StampedPlansForDiagnostics stamped =
                                        placed.back().layer->stampedPlansForDiagnostics();
                                    if (stamped.forward == nullptr || stamped.backward == nullptr) {
                                        throw std::runtime_error("the training plans are not stamped");
                                    }
                                    forwards.push_back({stamped.forward, {}});
                                    backwards.push_back({stamped.backward, stamped.backward_runtime_scalars});
                                }
                                engine = placed.front().engine;
                                train_fwd = timer.time(forwards);
                                if (stage_times) train_fwd_stage_us = stageTimes(timer, forwards, train_fwd.cold_us);
                                // The forwards again, so each backward reads values its own forward kept.
                                for (InstancePlan& plan : forwards) {
                                    Stream s = plan.plan->stampingStream();
                                    plan.plan->runOn(s);
                                    s.synchronize();
                                }
                                bwd = timer.time(backwards);
                                if (stage_times) {
                                    // Each stage reads values its own forward kept: run the forwards once more.
                                    for (InstancePlan& plan : forwards) {
                                        Stream s = plan.plan->stampingStream();
                                        plan.plan->runOn(s);
                                        s.synchronize();
                                    }
                                    bwd_stage_us = stageTimes(timer, backwards, bwd.cold_us);
                                }
                                if (fwd_stages == "-") fwd_stages = joinStages(*forwards.front().plan);
                                bwd_stages = joinStages(*backwards.front().plan);
                            } catch (const std::exception& e) {
                                throw std::runtime_error(std::string("training: ") + e.what());
                            }
                            const double step_us = train ? train_fwd.cold_us + bwd.cold_us : 0.0;
                            const double fwd_tbps = fwd.cold_us > 0.0 ? static_cast<double>(fwd_bytes) / (fwd.cold_us * 1e6) : 0.0;
                            const double bwd_tbps = bwd.cold_us > 0.0 ? static_cast<double>(bwd_bytes) / (bwd.cold_us * 1e6) : 0.0;
                            const Timing& reported = infer ? fwd : bwd;
                            const double hop_us = std::max({fwd.hop_us, train_fwd.hop_us, bwd.hop_us});
                            const bool chained = fwd.chained || train_fwd.chained || bwd.chained;
                            const double fwd_tflops = fwd.cold_us > 0.0 ? fwd_flop / (fwd.cold_us * 1e6) : 0.0;
                            const double bwd_tflops = bwd.cold_us > 0.0 ? bwd_flop / (bwd.cold_us * 1e6) : 0.0;
                            const double fwd_of_roof = fwd.cold_us > 0.0 ? fwd_roof_us / fwd.cold_us : 0.0;
                            const double bwd_of_roof = bwd.cold_us > 0.0 ? bwd_roof_us / bwd.cold_us : 0.0;
                            out.row(format("%s,%s,%s,%s,%s,%s,%s,%s,%u,%llu,%s,%llu,%s,%u,%u,%u,%s,%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
                                           "%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%.0f,%d,%.3f,%llu,%s,%s,%d,%.4f,%.2f,%.2f,%.1f,%.3f,%.3f,%.3f,%.3f,%s,"
                                           "%.1f,%.1f,%s,%s,%s",
                                           suite.c_str(), layerName(shape.rank), layout.c_str(), shape.name.c_str(), dtypeName(dtype), activation.c_str(),
                                           engine.c_str(), mix.c_str(), shape.n, static_cast<unsigned long long>(shape.c_in),
                                           joinDims(shape.size).c_str(), static_cast<unsigned long long>(shape.c_out),
                                           joinDims(shape.filter).c_str(), shape.stride, shape.dilation, shape.groups, paddingName(shape.padding),
                                           static_cast<unsigned long long>(active), fwd.cold_us, fwd.warm_us, train_fwd.cold_us, bwd.cold_us,
                                           bwd.warm_us, step_us, fwd_tbps, bwd_tbps, copy_tbps, copy_tbps > 0.0 ? fwd_tbps / copy_tbps : 0.0,
                                           copy_tbps > 0.0 ? bwd_tbps / copy_tbps : 0.0, static_cast<unsigned long long>(instances),
                                           static_cast<double>(instances * footprint) / static_cast<double>(Cold::MiB), chained ? 1 : 0, hop_us,
                                           static_cast<unsigned long long>(reported.launches), fwd_stages.c_str(), bwd_stages.c_str(),
                                           shape.input_gradient ? 1 : 0, fwd_flop / 1e9, fwd_tflops, bwd_tflops, peak, fwd_roof_us,
                                           bwd_roof_us, fwd_of_roof, bwd_of_roof, regime, infer_place_ms, train_place_ms,
                                           fwd_stage_us.c_str(), train_fwd_stage_us.c_str(), bwd_stage_us.c_str()));
                            summary.push_back(format("%-6s %-6s %-40s %s %-4s %-9s %-7s %-7s: fwd %9.2f us %5.3f TB/s %6.1f TFLOPS "
                                                     "(%.2f of roof), bwd %9.2f us %5.3f TB/s %6.1f TFLOPS (%.2f), step %9.2f us",
                                                     layerName(shape.rank), layout.c_str(), shape.name.c_str(), dtypeName(dtype),
                                                     activation.c_str(), engine.c_str(), mix.c_str(), regime, fwd.cold_us, fwd_tbps,
                                                     fwd_tflops, fwd_of_roof, bwd.cold_us, bwd_tbps, bwd_tflops, bwd_of_roof, step_us));
                        } catch (const std::exception& e) {
                            std::string reason = e.what();
                            for (char& ch : reason) {
                                if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                            }
                            std::printf("# %s %s %s %s %s %s %s: %s\n", suite.c_str(), layerName(shape.rank), layout.c_str(), shape.name.c_str(),
                                        dtypeName(dtype), activation.c_str(), mix.c_str(), e.what());
                            out.row(format("%s,%s,%s,%s,%s,%s,error,%s,%u,%llu,%s,%llu,%s,%u,%u,%u,%s,0,,,,,,,,,,,,,,,,,%s,,%d,,,,,,,,,,,,,,",
                                           suite.c_str(), layerName(shape.rank), layout.c_str(), shape.name.c_str(), dtypeName(dtype), activation.c_str(),
                                           mix.c_str(), shape.n, static_cast<unsigned long long>(shape.c_in), joinDims(shape.size).c_str(),
                                           static_cast<unsigned long long>(shape.c_out), joinDims(shape.filter).c_str(), shape.stride,
                                           shape.dilation, shape.groups, paddingName(shape.padding), reason.c_str(),
                                           shape.input_gradient ? 1 : 0));
                        }
                    }
                }
            }
        }
    }

    std::printf("\nSummary\n");
    for (const std::string& line : summary) std::printf("%s\n", line.c_str());
    if (out.csv != nullptr) std::fclose(out.csv);
    return 0;
}

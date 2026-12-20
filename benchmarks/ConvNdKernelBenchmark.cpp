// Thor's direct convolution kernels of rank 2 and 3 (DirectConvNdForward), kernel by kernel, on the depthwise
// shapes thor_conv_production_benchmark runs through the Convolution2d and Convolution3d layers: the same case names,
// so a row here stands beside the layer's cuDNN row of that run (its fwd_us and fwd_tbps; the layer's forward is the
// convolution and then the epilogue's kernel, this kernel is both). The 9x9 and 11x11 rows are where one window
// kernel ends and a filter's parts begin. And on its shapes of groups of several channels (--grouped keeps those
// alone: ResNeXt's 3x3 at 8 channels a group, the sweep's 2 to 16 a group, dense convolutions of 3 to 16 channels
// and the stems; and at a stride of 2, 2 to 16 a group from 56 x 56 and 4 a group at rank 3), which no layer runs on
// these kernels yet: every pass; a line where a pass has no kernel for them (dX of a stem: its outputs a group are
// more than a thread holds).
//
//   thor_convnd_kernel_benchmark [--cases=NAME[,NAME...]] [--grouped] [--dtypes=bf16,fp32] [--epilogue=bias_relu|bias] [--csv=<file>]
//                                [--pass=forward|dx|gradient] [--form=window|parts] [--parts=N] [--part-axis=N]
//                                [--window=M] [--window-block=T]
//                                [--packet=1|2|4|8] [--lane-steps=K] [--set-rows=R] [--sum-parts=N] [--max-instances=64]
//                                [--dx-kernels=rule|one|classes] [--ragged=full|uniform|short] [--output=e4m3|e5m2]
//
// --output=e4m3 or =e5m2 (the forward pass only) stores y in FP8 under a scale of 1 with its amax, x and the filter
// in the row's dtype (DirectConvFp8Store; thor/Rounding.h, "The scaled store and its amax"): the row's dtype then
// reads bf16>e4m3, to set beside the same case without it.
// --cases keeps the cases whose name holds one of the texts. --pass=dx times the gradient of x from dZ in place of
// the forward (no epilogue; DirectConvNd::inputGradientSpecs. It is one window kernel, and the kernel flags below
// are its: the forward on the flipped filter at stride 1, the kernel of every class of dX's elements with a stride,
// which a line says. Where no thread holds a strided filter whole it is DirectConvNdInputGradient's kernels, one a
// class, by their rules: a line a kernel, and the row is of all of them, its thread the last's. --dx-kernels=one
// and =classes are a strided dX as one kernel of every class and as a kernel a class, whatever the rule's is:
// DirectConvNd::StridedGradientKernels). --pass=gradient times the gradient kernel and its finish (DirectConvNdGradient: dZ, dW and dBias from x
// and dY; with --epilogue=bias there is no activation, so no Z is summed and no dZ stored; its tbps is of x, filter, dY
// and the dZ it stores; a filter no one gradient kernel holds is several walks, dZ's and then the sums' in one kernel
// or a few, and a line says what each is: the row is of them all).
// The backward of a layer is the two together: --pass=backward times them so, the gradient kernel with its finish and
// then dX's kernels on the dZ it stored, which is a backward stage's launches in their order (dZ one buffer every run
// uses, as the stage's scratch is; the gradient kernel's flags are its own, and the row's thread and launch columns
// are the gradient kernel's; a line says what dX's kernels are). --form is one kernel or parts (DirectConvNd::ForwardForm;
// DirectConvNd::preferredForm where it is not given). --form=window is one kernel, and a line where no thread holds
// the filter. --form=parts is the forward (or dX at strides of 1) in window kernels over parts of the filter
// (DirectConvNd::forwardParts), which is the rule's for 11x11 and 5x5x5: the row is of all of them, its thread the
// last's, and a line says what each earlier one is. Their sums between them are in y where it is FP32, else in one
// FP32 buffer every run uses, as a stream's scratch is. --parts=N is that with N kernels in place of the rule's count.
// With --pass=gradient and an activation, --form=parts is of Z: forward kernels of the filter's earlier taps and dZ's
// kernel over its last (--parts=N their count), the sums by their own rule (DirectConvNd::gradientParts).
// --part-axis=N cuts a filter taken in parts on its axis N (0, 1 or 2; DirectConvNd::ForwardSpec::cut_axis) in place
// of the rule's axis (rank 3: the middle; rank 2: the first, and the last where the first has no runs). On another
// axis than the first every part has every row of the walk, and of axis N a run of its taps. Without --form it is
// --form=parts on that axis, so a filter one kernel holds is cut too; --parts and --sum-parts are counts of that
// axis' runs. It is the forward's, dX's (at strides of 1), Z's and the sums'. A case without that axis is a line.
// The other flags are for measuring a kernel against its rules; a case a setting does not fit is a line saying so.
//   every pass:    --packet, the most channels a thread takes (DirectConvNd::packetElements; a depthwise case's);
//                  --load-ahead=1 or =2, the steps before its sums a window kernel loads a step's rows of x
//                  (DirectConvNd::loadAhead: where it is not given, 2 on ragged rows and on dense sequences of groups
//                  at stride 1, and 1 on every other dense spec; a strided dX of several kernels has the rule's);
//                  --lane-steps, the steps a lane takes (DirectConvNdForward::launchFor).
//   --pass=gradient: --set-rows=R, the batch items a thread takes into one set of sums
//                  (DirectConvNdGradient::launchFor; with the lanes rule's lanes). --sum-parts=N, the kernels the sums
//                  are taken in, each of some of the taps of the axis the filter is cut on (--part-axis;
//                  DirectConvNd::GradientSpec::sum_parts; with an activation dZ then has a kernel of its own): the
//                  rule's where a thread does not hold the sums (11x11: two, 5x5x5: three; Z is in parts there too),
//                  and a setting to measure it by on any filter. A line says what each kernel of a gradient is.
//                  --derivative=result, the activation's derivative taken at the forward's stored result, which
//                  the kernel reads beside dY, with no Z summed (DirectConvNd::GradientSpec::derivative_from_result:
//                  no filter read, no forward kernels of Z, no kernel for dZ alone); --derivative=z is the default;
//                  --derivative=rule takes it at the result where DirectConvNd::derivativeFromResultByRule says to
//                  (a line says so for a row that does).
//   a thread:      --window=M, the outputs of the last axis a thread takes, which also makes --packet the channels
//                  it takes and not their most (DirectConvNd::preferredWindow where it is not given);
//                  --window-block=T, a block's threads (DirectConvNd::kWindowBlockThreads). Each implies
//                  --form=window where no form is given, and with --form=parts is every part's.
//
// cold_us: every run on another of `instances` sets of x and y, which together are at least 3 x L2 where
// --max-instances allows (rotation_mib says what a row got). warm_us: one set every run. Each is the median of 9
// passes of about 2 ms of runs. tbps is (x + filter + y bytes) / time, as the production benchmark's fwd_tbps.
// compile_ms is a kernel's first compile on a machine only with the driver's compute cache off (CUDA_CACHE_DISABLE=1 in
// the environment; a repeat compile through the cache took 0.24 to 0.41 of it: Log70); the first line says which.
// c is the input's channels; c_out and groups follow the thread's columns (a depthwise case's are c).
//
// --ragged=MIX runs a sequence's groups (a case of size W x 1 at stride 1 with several channels a group; the others
// are a line) on packed ragged rows (DirectConvNd::ForwardSpec::ragged): n rows of the mix's lengths, which are
// thor_conv_production_benchmark's for the same mix, n and W (benchmarks/RaggedRowLengths.h; full is every row W, the
// dense case's elements), x [A, c] and y [A, c_out] with the offsets on the device and the filter in the GEMM's
// layout, as the ragged mixing layer holds it. The forward, with --pass=dx the gradient of x, or with --pass=gradient
// the gradient kernel (dZ, and dW in the filter's layout with dBias; a set of sums a lane). The last columns are the
// mix and A (- and 0 on a dense row); blocks, lanes and steps_per_lane are of the walk of all A values.
//
// local_bytes (the last column) is the local memory the row's kernel gives a thread (CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES):
// 0 where every value it holds is in a register, which is what these kernels' text is written for.

#include "benchmarks/DirectKernelTiming.h"
#include "benchmarks/RaggedRowLengths.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/DirectConvNdSource.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using namespace ThorImplementation::DirectKernelTiming;

namespace {

struct Shape {
    std::string name;
    uint64_t n = 0, c = 0;
    std::vector<uint64_t> size;
    std::vector<uint32_t> filter;
    uint32_t stride = 1, dilation = 1;
    uint64_t c_out = 0, groups = 0;  // 0: depthwise, both c
    [[nodiscard]] uint64_t outputChannels() const { return c_out == 0 ? c : c_out; }
    [[nodiscard]] uint64_t groupCount() const { return groups == 0 ? c : groups; }
    [[nodiscard]] bool grouped() const { return groupCount() != c || outputChannels() != c; }
};

std::string joined(const std::vector<uint64_t>& values) {
    std::string text;
    for (size_t i = 0; i < values.size(); ++i) text += (i == 0 ? "" : "x") + std::to_string(values[i]);
    return text;
}

std::string joined(const std::vector<uint32_t>& values) { return joined(std::vector<uint64_t>(values.begin(), values.end())); }

// The production benchmark's depthwise cases of rank 2 and 3 (its production, sweep and large suites), by its names.
std::vector<Shape> shapes() {
    std::vector<Shape> out = {
        {"mbv2_dw3x3_c144_56", 32, 144, {56, 56}, {3, 3}},
        {"mbv2_dw3x3_c576_14", 32, 576, {14, 14}, {3, 3}},
        {"cnx_dw7x7_c96_56", 32, 96, {56, 56}, {7, 7}},
        {"cnx_dw7x7_c384_14", 32, 384, {14, 14}, {7, 7}},
        {"vid_dw3x3x3_c128_8x28", 8, 128, {8, 28, 28}, {3, 3, 3}},
        {"vid_dw3x3x3_c64_16x56", 4, 64, {16, 56, 56}, {3, 3, 3}},
    };
    // c_out and groups of 0: depthwise.
    const auto suite = [&](const char* prefix, uint64_t n, uint64_t c, std::vector<uint64_t> size, std::vector<uint32_t> filter, uint32_t stride,
                           uint32_t dilation, uint64_t c_out = 0, uint64_t groups = 0) {
        Shape shape;
        shape.n = n;
        shape.c = c;
        shape.c_out = c_out;
        shape.groups = groups;
        shape.name = format("%s%zud_n%lu_c%lu-%lu_%s_k%s_s%u_d%u_g%lu_same", prefix, size.size(), static_cast<unsigned long>(n),
                            static_cast<unsigned long>(c), static_cast<unsigned long>(shape.outputChannels()), joined(size).c_str(), joined(filter).c_str(),
                            stride, dilation, static_cast<unsigned long>(shape.groupCount()));
        shape.size = std::move(size);
        shape.filter = std::move(filter);
        shape.stride = stride;
        shape.dilation = dilation;
        out.push_back(shape);
    };
    const auto sweep = [&](uint64_t n, uint64_t c, std::vector<uint64_t> size, std::vector<uint32_t> filter, uint32_t stride, uint32_t dilation) {
        suite("sw", n, c, std::move(size), std::move(filter), stride, dilation);
    };
    const auto large = [&](uint64_t n, uint64_t c, std::vector<uint64_t> size, std::vector<uint32_t> filter) {
        suite("lg", n, c, std::move(size), std::move(filter), 1, 1);
    };
    for (uint64_t c : {32, 96, 384, 1024}) {
        for (uint32_t k : {3, 5, 7}) sweep(32, c, {28, 28}, {k, k}, 1, 1);
    }
    for (uint64_t c : {96, 384}) {
        for (uint32_t k : {9, 11}) sweep(32, c, {28, 28}, {k, k}, 1, 1);
    }
    sweep(32, 96, {56, 56}, {3, 3}, 2, 1);
    sweep(32, 384, {28, 28}, {3, 3}, 1, 2);
    sweep(8, 64, {8, 28, 28}, {3, 3, 3}, 1, 1);
    sweep(8, 64, {8, 28, 28}, {5, 5, 5}, 1, 1);
    // Strides, past the production benchmark's one: the strided depthwise layers networks have (MobileNet's 3 x 3 at
    // 112, 56 and 14, EfficientNet's 5 x 5), and rank 3.
    sweep(32, 96, {112, 112}, {3, 3}, 2, 1);
    sweep(32, 144, {56, 56}, {3, 3}, 2, 1);
    sweep(32, 576, {14, 14}, {3, 3}, 2, 1);
    sweep(32, 240, {28, 28}, {5, 5}, 2, 1);
    sweep(8, 64, {8, 28, 28}, {3, 3, 3}, 2, 1);
    // Dilations that keep a filter from one window thread: the rule takes them in window kernels of the filter's
    // parts, of few taps each. Three kernels of 3 taps, three of 10, 10 and 5, two of 28 and 21, four of 14, 14, 14
    // and 7, three of 27.
    sweep(32, 384, {28, 28}, {3, 3}, 1, 12);
    sweep(32, 384, {28, 28}, {5, 5}, 1, 4);
    sweep(32, 384, {28, 28}, {7, 7}, 1, 2);
    sweep(32, 384, {28, 28}, {7, 7}, 1, 3);
    sweep(32, 384, {28, 28}, {9, 9}, 1, 2);
    // The production benchmark's large suite: 13 x 13, 15 x 15 and 17 x 17 in three, three and five window kernels,
    // RepLKNet's 13 x 13 at 7 x 7 in three, and 7 x 7 x 7 in seven (a middle tap each); 21 x 21 in seven and
    // RepLKNet's 31 x 31, 29 x 29 and 27 x 27 in sixteen, fifteen and fourteen; 1 x 71 and 3 x 9 x 9, whose rows of
    // taps no window thread holds, in two on the last axis and five on the middle.
    for (uint32_t k : {13, 15, 17, 21}) large(32, 384, {28, 28}, {k, k});
    large(32, 128, {56, 56}, {31, 31});
    large(32, 256, {28, 28}, {29, 29});
    large(32, 512, {14, 14}, {27, 27});
    large(32, 1024, {7, 7}, {13, 13});
    large(32, 128, {16, 128}, {1, 71});
    large(8, 64, {8, 28, 28}, {7, 7, 7});
    large(8, 64, {8, 28, 28}, {3, 9, 9});
    // Groups of several channels, the production benchmark's rows: ResNeXt's 3 x 3 at 8 channels a group; its sweep's
    // 2, 4, 8 and 16 a group on 256 channels, and 4 and 16 a group at rank 3; dense convolutions of 3, 8, 12 and 16
    // channels (one group); a 3-channel stem at stride 2 and ResNet's 7 x 7 (three inputs a group, every output).
    out.push_back(Shape{"rnx_3x3_c256_g32_28", 32, 256, {28, 28}, {3, 3}, 1, 1, 256, 32});
    for (uint64_t cg : {2, 4, 8, 16}) suite("sw", 32, 256, {28, 28}, {3, 3}, 1, 1, 256, 256 / cg);
    suite("sw", 8, 128, {8, 28, 28}, {3, 3, 3}, 1, 1, 128, 32);
    suite("sw", 8, 128, {8, 28, 28}, {3, 3, 3}, 1, 1, 128, 8);
    for (uint64_t c : {3, 8, 12, 16}) suite("sw", 32, c, {28, 28}, {3, 3}, 1, 1, c, 1);
    // 8 channels a group on fewer channels than the production benchmark has (it has 256 and, as one group, 8): where
    // two kernels stop being ahead of one of one output a thread (plans/Thor_Convolution_Performance_Log71).
    for (uint64_t c : {32, 64, 128}) suite("sw", 32, c, {28, 28}, {3, 3}, 1, 1, c, c / 8);
    suite("sw", 32, 3, {112, 112}, {3, 3}, 2, 1, 32, 1);
    out.push_back(Shape{"r50_stem_7x7_s2", 32, 3, {224, 224}, {7, 7}, 2, 1, 64, 1});
    // At a stride of 2, as a ResNeXt stage's first block: 2, 4, 8 and 16 a group on 256 channels from 56 x 56, and 4 a
    // group at rank 3. Their gradient of x is a lattice's kernels (one, and four at 16 a group, which no thread holds
    // together).
    for (uint64_t cg : {2, 4, 8, 16}) suite("sw", 32, 256, {56, 56}, {3, 3}, 2, 1, 256, 256 / cg);
    suite("sw", 8, 128, {8, 28, 28}, {3, 3, 3}, 2, 1, 128, 32);
    // Sequences, as the kernels take rank 1 (a last axis of one position and one tap): the production benchmark's
    // sw1d rows at 512 channels, 2048 wide. Dense as they are, and with --ragged on packed rows.
    for (uint64_t cg : {4, 8, 16}) suite("sw", 16, 512, {2048, 1}, {3, 1}, 1, 1, 512, 512 / cg);
    suite("sw", 16, 512, {2048, 1}, {7, 1}, 1, 1, 512, 128);
    suite("sw", 16, 512, {2048, 1}, {7, 1}, 1, 1, 512, 32);
    suite("sw", 16, 512, {2048, 1}, {3, 1}, 1, 8, 512, 128);
    return out;
}

// One instance of a row's tensors.
struct Set {
    Tensor x, y;
};

// One instance of a gradient row's tensors.
struct GradientSet {
    Tensor x, dy, dz, y;  // y: the forward's result, read with --derivative=result
};

struct Row {
    std::string name, dtype;
    Shape shape;
    double cold_us = 0.0, warm_us = 0.0, bytes = 0.0, rotation_mib = 0.0, compile_ms = 0.0, scratch_mib = 0.0;
    size_t instances = 0;
    DirectConvNd::ForwardLayout layout;
    uint32_t registers = 0, blocks_per_sm = 0, blocks = 0, steps_per_lane = 0, rows_per_set = 1;
    uint32_t kernels = 1;  // of a forward in parts
    uint64_t lanes = 0;
    uint64_t active_values = 0;  // --ragged: A
    uint32_t local_bytes = 0;    // a thread's local memory in the row's kernel: 0 where its values are all in registers
};

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> case_filters;
    bool grouped_only = false;  // --grouped
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::string csv_path;
    bool activation = true;
    std::optional<DataType> fp8_output;  // --output
    std::string fp8_output_name;
    bool gradient = false;   // --pass=dx
    bool sums_pass = false;  // --pass=gradient, and --pass=backward
    bool with_dx = false;    // --pass=backward: dX's kernels after the gradient kernel
    bool from_result = false;  // --derivative=result
    bool result_by_rule = false;  // --derivative=rule
    uint32_t packet = 8, lane_steps = 0, set_rows = 0, sum_parts = 0, window_outputs = 0, window_block = 0, part_count = 0, load_ahead = 0;
    std::optional<uint32_t> cut_axis;
    bool window_flag = false;  // --window or --window-block: one window kernel where no form is given
    DirectConvNd::StridedGradientKernels dx_kernels = DirectConvNd::StridedGradientKernels::Rule;  // --dx-kernels
    std::optional<DirectConvNd::ForwardForm> form;
    uint64_t max_instances = 64;
    std::string ragged_mix;  // --ragged: the row lengths' mix; empty: dense
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto number = [&](size_t prefix) { return static_cast<uint32_t>(std::stoul(arg.substr(prefix))); };
        if (arg.rfind("--cases=", 0) == 0) {
            case_filters = splitList(arg.substr(8), ',');
        } else if (arg == "--grouped") {
            grouped_only = true;
        } else if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(arg.substr(9), ',');
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = arg.substr(6);
        } else if (arg.rfind("--output=", 0) == 0) {
            fp8_output_name = arg.substr(9);
            if (fp8_output_name != "e4m3" && fp8_output_name != "e5m2") {
                std::fprintf(stderr, "--output takes e4m3 or e5m2\n");
                return 2;
            }
            fp8_output = fp8_output_name == "e4m3" ? DataType::FP8_E4M3 : DataType::FP8_E5M2;
        } else if (arg.rfind("--epilogue=", 0) == 0) {
            const std::string name = arg.substr(11);
            if (name != "bias_relu" && name != "bias") {
                std::fprintf(stderr, "--epilogue takes bias_relu or bias\n");
                return 2;
            }
            activation = name == "bias_relu";
        } else if (arg.rfind("--pass=", 0) == 0) {
            const std::string name = arg.substr(7);
            if (name != "forward" && name != "dx" && name != "gradient" && name != "backward") {
                std::fprintf(stderr, "--pass takes forward, dx, gradient or backward\n");
                return 2;
            }
            gradient = name == "dx";
            sums_pass = name == "gradient" || name == "backward";
            with_dx = name == "backward";
        } else if (arg.rfind("--window-block=", 0) == 0) {
            window_block = number(15);
            if (window_block == 0 || window_block % 32 != 0 || window_block > DirectConvNd::kMaxBlockThreads) {
                std::fprintf(stderr, "--window-block takes a multiple of 32 up to %u\n", DirectConvNd::kMaxBlockThreads);
                return 2;
            }
            window_flag = true;
        } else if (arg.rfind("--dx-kernels=", 0) == 0) {
            const std::string name = arg.substr(13);
            if (name != "rule" && name != "one" && name != "classes") {
                std::fprintf(stderr, "--dx-kernels takes rule, one or classes\n");
                return 2;
            }
            dx_kernels = name == "one"       ? DirectConvNd::StridedGradientKernels::Together
                         : name == "classes" ? DirectConvNd::StridedGradientKernels::AClass
                                             : DirectConvNd::StridedGradientKernels::Rule;
        } else if (arg.rfind("--form=", 0) == 0) {
            const std::string name = arg.substr(7);
            if (name != "window" && name != "parts") {
                std::fprintf(stderr, "--form takes window or parts\n");
                return 2;
            }
            form = name == "window" ? DirectConvNd::ForwardForm::Window : DirectConvNd::ForwardForm::Parts;
        } else if (arg.rfind("--part-axis=", 0) == 0) {
            cut_axis = number(12);
            if (*cut_axis >= DirectConvNd::kMaxRank) {
                std::fprintf(stderr, "--part-axis takes 0 to %u\n", DirectConvNd::kMaxRank - 1);
                return 2;
            }
        } else if (arg.rfind("--parts=", 0) == 0) {
            part_count = number(8);
            if (part_count < 2) {
                std::fprintf(stderr, "--parts takes 2 or more\n");
                return 2;
            }
            form = DirectConvNd::ForwardForm::Parts;
        } else if (arg.rfind("--window=", 0) == 0) {
            window_outputs = number(9);
            if (window_outputs == 0 || window_outputs > DirectConvNd::kWindowMaxOutputs) {
                std::fprintf(stderr, "--window takes 1 to %u\n", DirectConvNd::kWindowMaxOutputs);
                return 2;
            }
            window_flag = true;
        } else if (arg.rfind("--packet=", 0) == 0) {
            packet = number(9);
            if (packet != 1 && packet != 2 && packet != 4 && packet != 8) {
                std::fprintf(stderr, "--packet takes 1, 2, 4 or 8\n");
                return 2;
            }
        } else if (arg.rfind("--lane-steps=", 0) == 0) {
            lane_steps = number(13);
        } else if (arg.rfind("--set-rows=", 0) == 0) {
            set_rows = number(11);
        } else if (arg.rfind("--derivative=", 0) == 0) {
            const std::string name = arg.substr(13);
            if (name != "z" && name != "result" && name != "rule") {
                std::fprintf(stderr, "--derivative takes z, result or rule\n");
                return 2;
            }
            from_result = name == "result";
            result_by_rule = name == "rule";
        } else if (arg.rfind("--sum-parts=", 0) == 0) {
            sum_parts = number(12);
            if (sum_parts < 2) {
                std::fprintf(stderr, "--sum-parts takes 2 or more\n");
                return 2;
            }
        } else if (arg.rfind("--max-instances=", 0) == 0) {
            max_instances = std::max<uint64_t>(1, std::stoull(arg.substr(16)));
        } else if (arg.rfind("--load-ahead=", 0) == 0) {
            load_ahead = number(13);
            if (load_ahead != 1 && load_ahead != 2) {
                std::fprintf(stderr, "--load-ahead takes 1 or 2\n");
                return 2;
            }
        } else if (arg.rfind("--ragged=", 0) == 0) {
            ragged_mix = arg.substr(9);
            if (ragged_mix != "full" && ragged_mix != "uniform" && ragged_mix != "short") {
                std::fprintf(stderr, "--ragged takes full, uniform or short\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }
    if (window_flag && !form.has_value()) form = DirectConvNd::ForwardForm::Window;
    // --part-axis without --form is the form of parts on that axis. The sums without an activation have no Z to take in
    // parts: they are cut by the axis alone.
    // (Nor has the gradient at the result: --derivative=result with --part-axis is the sums' cut alone.)
    if (cut_axis.has_value() && !form.has_value() && (!sums_pass || (activation && !from_result))) form = DirectConvNd::ForwardForm::Parts;
    if (cut_axis.has_value() && form.has_value() && form != DirectConvNd::ForwardForm::Parts) {
        std::fprintf(stderr, "--part-axis is the form of parts': not with another --form\n");
        return 2;
    }
    if (part_count != 0 && form != DirectConvNd::ForwardForm::Parts) {
        std::fprintf(stderr, "--parts is the form of parts': not with another --form\n");
        return 2;
    }
    if ((set_rows != 0 || sum_parts != 0) && !sums_pass) {
        std::fprintf(stderr, "--set-rows and --sum-parts are the gradient kernel's: give them with --pass=gradient\n");
        return 2;
    }
    if ((from_result || result_by_rule) && (!sums_pass || !activation || (from_result && form == DirectConvNd::ForwardForm::Parts))) {
        std::fprintf(stderr, "--derivative=result and =rule are the gradient kernel's with an activation, and at the result no Z is summed (no --form=parts): "
                             "give them with --pass=gradient\n");
        return 2;
    }
    if (dx_kernels != DirectConvNd::StridedGradientKernels::Rule && !gradient) {
        std::fprintf(stderr, "--dx-kernels is of the gradient of x at a stride: give it with --pass=dx\n");
        return 2;
    }
    const auto formName = [](DirectConvNd::ForwardForm f) { return f == DirectConvNd::ForwardForm::Window ? "window" : "parts"; };

    const int gpu = 0;
    Stream stream(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);
    const char* const cache_setting = std::getenv("CUDA_CACHE_DISABLE");
    const bool compile_cache_off = cache_setting != nullptr && std::string(cache_setting) == "1";
    std::printf("# thor_convnd_kernel_benchmark: %s, L2 %.0f MiB, compile cache %s\n", properties.name, static_cast<double>(l2_bytes) / 1048576.0,
                compile_cache_off ? "off" : "on");
    const auto ruleOr = [](uint32_t value) { return value == 0 ? std::string("rule") : std::to_string(value); };
    std::printf("# packet=%u lane_steps=%s set_rows=%s sum_parts=%s epilogue=%s form=%s window=%s window_block=%s pass=%s parts=%s part_axis=%s load_ahead=%s%s%s\n", packet,
                ruleOr(lane_steps).c_str(), ruleOr(set_rows).c_str(), ruleOr(sum_parts).c_str(), gradient ? "none" : activation ? "bias_relu" : "bias",
                form.has_value() ? formName(form.value()) : "rule", ruleOr(window_outputs).c_str(), ruleOr(window_block).c_str(),
                gradient ? "dx" : with_dx ? "backward" : sums_pass ? "gradient" : "forward", ruleOr(part_count).c_str(), cut_axis.has_value() ? std::to_string(*cut_axis).c_str() : "rule",
                ruleOr(load_ahead).c_str(),
                !sums_pass ? "" : from_result ? " derivative=result" : result_by_rule ? " derivative=rule" : " derivative=z",
                !gradient                                                   ? ""
                : dx_kernels == DirectConvNd::StridedGradientKernels::Together ? " dx_kernels=one"
                : dx_kernels == DirectConvNd::StridedGradientKernels::AClass   ? " dx_kernels=classes"
                                                                               : " dx_kernels=rule");
    // A row in parts is of all its kernels: `kernels` of them, and the thread's columns are the last's.
    const std::string header =
        "case,dtype,n,c,size,filter,stride,dilation,cold_us,warm_us,cold_tbps,warm_tbps,packet,block_threads,registers,blocks_per_sm,blocks,lanes,"
        "steps_per_lane,instances,rotation_mib,compile_ms,window_outputs,window_values,scratch_mib,rows_per_set,kernels,c_out,groups,lengths,active_values,local_bytes";
    std::printf("%s\n", header.c_str());
    std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
    if (csv != nullptr) std::fprintf(csv, "%s\n", header.c_str());

    std::vector<Row> rows;
    for (const Shape& shape : shapes()) {
        if (!case_filters.empty() &&
            std::none_of(case_filters.begin(), case_filters.end(), [&](const std::string& text) { return shape.name.find(text) != std::string::npos; })) {
            continue;
        }
        if (grouped_only && !shape.grouped()) continue;
        for (const std::string& dtype_name : dtype_names) {
            if (dtype_name != "bf16" && dtype_name != "fp32") {
                std::fprintf(stderr, "--dtypes takes bf16 and fp32, not %s\n", dtype_name.c_str());
                return 2;
            }
            const DataType dtype = dtype_name == "bf16" ? DataType::BF16 : DataType::FP32;
            const uint64_t element_bytes = dtype == DataType::BF16 ? 2 : 4;
            const size_t rank = shape.size.size();

            // Same padding, the smaller half before, as the layer resolves it.
            DirectConvNd::ForwardSpec spec;
            spec.input_dtype = spec.filter_dtype = spec.output_dtype = dtype;
            // An FP8 y is the forward's (the other passes' kernels refuse it, which is a line of theirs).
            if (fp8_output.has_value()) spec.output_dtype = fp8_output.value();
            // The spec's channels are the outputs', and a group has shape.c / groups of the inputs'.
            spec.channels = shape.outputChannels();
            spec.channels_per_group = static_cast<uint32_t>(shape.c / shape.groupCount());
            spec.outputs_per_group = static_cast<uint32_t>(shape.outputChannels() / shape.groupCount());
            spec.input_size = shape.size;
            spec.kernel = shape.filter;
            uint64_t in_positions = 1, out_positions = 1, taps = 1;
            for (size_t axis = 0; axis < rank; ++axis) {
                const uint64_t out = (shape.size[axis] - 1) / shape.stride + 1;
                const uint64_t reach = static_cast<uint64_t>(shape.dilation) * (shape.filter[axis] - 1);
                const uint64_t needed = (out - 1) * shape.stride + reach + 1;
                const uint64_t padding = needed > shape.size[axis] ? needed - shape.size[axis] : 0;
                spec.output_size.push_back(out);
                spec.stride.push_back(shape.stride);
                spec.dilation.push_back(shape.dilation);
                spec.pre_padding.push_back(static_cast<uint32_t>(padding / 2));
                in_positions *= shape.size[axis];
                out_positions *= out;
                taps *= shape.filter[axis];
            }
            spec.epilogue = activation ? DirectConvNd::Epilogue::biasRelu(dtype) : DirectConvNd::Epilogue::bias(dtype);
            // --ragged: the sequence on packed rows. `items` is what a run is of and a tensor's first dim: the batch
            // items, or the active values (each then one position).
            const bool ragged = !ragged_mix.empty();
            std::vector<uint64_t> row_offsets = {0};
            if (ragged) {
                if (rank != 2 || shape.size[1] != 1 || shape.filter[1] != 1 || shape.stride != 1 || !shape.grouped()) {
                    std::printf("# %s %s: --ragged is of a sequence's groups at stride 1\n", shape.name.c_str(), dtype_name.c_str());
                    continue;
                }
                for (uint64_t length : BenchmarkRows::rowLengths(ragged_mix, static_cast<uint32_t>(shape.n), shape.size[0])) {
                    row_offsets.push_back(row_offsets.back() + length);
                }
                spec.input_size = spec.output_size = {1, 1};
                spec.dilation[1] = 1;           // (a case's dilation is every axis'; the last has one tap)
                spec.filter_transposed = true;  // the GEMM's layout
                spec.ragged = DirectConvNd::ForwardSpec::Ragged{};
                in_positions = out_positions = 1;
            }
            const uint64_t items = ragged ? row_offsets.back() : shape.n;
            const DirectConvNd::ForwardSpec forward_spec = spec;
            bool strided_dx = false;
            if (gradient) {
                // The kernel's x is dZ and its y is dX.
                try {
                    std::vector<DirectConvNd::ForwardSpec> parts = DirectConvNd::inputGradientSpecs(spec, dx_kernels);
                    strided_dx = parts.size() > 1;
                    if (strided_dx) {
                        std::swap(spec.input_size, spec.output_size);
                    } else {
                        spec = parts.front();
                        if (spec.lattice.has_value()) {
                            std::printf("# %s %s: dX in one kernel of %zu classes on a window of %s\n", shape.name.c_str(), dtype_name.c_str(),
                                        spec.lattice->parts.size(), joined(spec.kernel).c_str());
                        }
                    }
                } catch (const std::exception& error) {
                    std::printf("# %s %s: %s\n", shape.name.c_str(), dtype_name.c_str(), error.what());
                    continue;
                }
                std::swap(in_positions, out_positions);
            }
            if (cut_axis.has_value() && *cut_axis >= spec.kernel.size()) {
                std::printf("# %s %s: no axis %u to cut on\n", shape.name.c_str(), dtype_name.c_str(), *cut_axis);
                continue;
            }
            // The most runs a cut of the filter has: the taps of --part-axis' axis, or without it of the longest.
            const uint32_t most_runs = cut_axis.has_value() ? spec.kernel[*cut_axis] : *std::max_element(spec.kernel.begin(), spec.kernel.end());
            spec.form = form;
            spec.cut_axis = cut_axis;
            spec.part_count = part_count <= most_runs ? part_count : 0;  // past the taps of the axis the filter is cut on: the rule's count
            spec.window_outputs = window_outputs;
            spec.window_block_threads = window_block;
            spec.max_packet_elements = packet;
            spec.load_ahead = load_ahead;

            Row row;
            row.name = shape.name;
            row.dtype = fp8_output.has_value() ? dtype_name + ">" + fp8_output_name : dtype_name;
            row.shape = shape;
            row.active_values = ragged ? items : 0;
            try {
                // The kernel's x and y: the forward's, or dZ and dX. Their channels differ with groups of several (a
                // strided dX of several kernels has the forward's spec here, its sizes the other way round).
                const uint64_t x_channels = strided_dx ? forward_spec.channels : DirectConvNd::inputChannels(spec);
                const uint64_t y_channels = strided_dx ? DirectConvNd::inputChannels(forward_spec) : spec.channels;
                const uint64_t x_bytes = items * in_positions * x_channels * element_bytes;
                const uint64_t y_bytes = items * out_positions * y_channels * (fp8_output.has_value() ? 1 : element_bytes);
                // (With --derivative=result the result is read with them, and the filter is not.)
                // (With --pass=backward dX is written as well: x's bytes again.)
                const uint64_t set_bytes = x_bytes + y_bytes + (sums_pass && activation ? y_bytes : 0) + (from_result ? y_bytes : 0) + (with_dx ? x_bytes : 0);
                row.bytes = static_cast<double>(set_bytes + (from_result ? 0 : DirectConvNd::filterElements(forward_spec) * element_bytes));
                row.instances = static_cast<size_t>(std::clamp<uint64_t>((3 * l2_bytes + set_bytes - 1) / set_bytes, 1, max_instances));
                row.rotation_mib = static_cast<double>(row.instances * set_bytes) / 1048576.0;
                std::vector<uint64_t> x_dims = {items}, y_dims = {items}, filter_dims = {shape.outputChannels()};
                x_dims.insert(x_dims.end(), spec.input_size.begin(), spec.input_size.end());
                x_dims.push_back(x_channels);
                // A strided dX's kernel writes the whole of dX (its lattice's grid), whatever a class' outputs.
                const std::vector<uint64_t>& y_size = spec.lattice.has_value() ? spec.lattice->grid : spec.output_size;
                y_dims.insert(y_dims.end(), y_size.begin(), y_size.end());
                y_dims.push_back(y_channels);
                filter_dims.insert(filter_dims.end(), shape.filter.begin(), shape.filter.end());
                filter_dims.push_back(forward_spec.channels_per_group);
                // A ragged row's filter: [C_in, R * m], the same elements.
                if (ragged) filter_dims = {shape.c, static_cast<uint64_t>(shape.filter[0]) * forward_spec.outputs_per_group};
                Tensor offsets;
                if (ragged) {
                    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(DataType::UINT32, {row_offsets.size()}));
                    for (size_t i = 0; i < row_offsets.size(); ++i) host.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(row_offsets[i]);
                    offsets = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::UINT32, {row_offsets.size()}));
                    offsets.copyFromAsync(host, stream);
                    stream.synchronize();
                }

                if (sums_pass) {
                    DirectConvNd::GradientSpec gradient_spec;
                    gradient_spec.forward = spec;
                    gradient_spec.store_dz = activation;
                    gradient_spec.derivative_from_result = from_result;
                    // A filter the sums' kernels do not take that many of (--sum-parts past the taps of the axis it is cut on): the rule's.
                    gradient_spec.sum_parts = sum_parts <= most_runs ? sum_parts : 0;
                    if (result_by_rule && DirectConvNd::derivativeFromResultByRule(gradient_spec)) {
                        gradient_spec.derivative_from_result = true;
                        // The result is read with x and dY, and the filter is not.
                        row.bytes += static_cast<double>(y_bytes) - static_cast<double>(DirectConvNd::filterElements(forward_spec) * element_bytes);
                        std::printf("# %s %s: the derivative at the result\n", shape.name.c_str(), dtype_name.c_str());
                    }
                    const bool reads_result = gradient_spec.derivative_from_result;
                    DirectConvNdGradient conv(gradient_spec, gpu);
                    conv.setStepsPerLane(lane_steps);
                    conv.setRowsPerSet(set_rows);
                    // Several walks (DirectConvNd::gradientParts): the row below is of them all, its kernel the last.
                    for (const std::unique_ptr<DirectConvNdForward>& z : conv.zKernels()) {
                        const DirectConvNdForward::Launch z_launch = z->launchFor(items);
                        std::printf("# %s %s: Z of %u taps by a forward kernel before dZ's: %u outputs, %u values, %u registers, %u blocks an SM, %u blocks, "
                                    "%lu lanes\n",
                                    shape.name.c_str(), dtype_name.c_str(), z->layout().taps, z->layout().window_outputs, z->layout().window_values,
                                    z->registersPerThread(), z->blocksPerSm(), z_launch.grid_blocks, static_cast<unsigned long>(z_launch.lanes));
                    }
                    if (const DirectConvNdGradient* first = conv.dzKernel(); first != nullptr) {
                        const DirectConvNdGradient::Launch first_launch = first->launchFor(items);
                        std::printf("# %s %s: dZ by a first kernel, Z of %u taps: %u outputs, %u values, %u registers, %u blocks an SM, %u blocks, %lu lanes\n",
                                    shape.name.c_str(), dtype_name.c_str(), first->layout().taps, first->layout().window_outputs, first->layout().window_values,
                                    first->registersPerThread(), first->blocksPerSm(), first_launch.grid_blocks, static_cast<unsigned long>(first_launch.lanes));
                    }
                    for (const std::unique_ptr<DirectConvNdGradient>& earlier : conv.sumsKernels()) {
                        const DirectConvNdGradient::Launch earlier_launch = earlier->launchFor(items);
                        std::printf("# %s %s: the sums of %u taps by a kernel before the row's (of %u): %u outputs, %u values, %u registers, %u blocks an SM, "
                                    "%u blocks, %lu lanes, %u a set\n",
                                    shape.name.c_str(), dtype_name.c_str(), earlier->layout().taps, conv.layout().taps, earlier->layout().window_outputs,
                                    earlier->layout().window_values, earlier->registersPerThread(), earlier->blocksPerSm(), earlier_launch.grid_blocks,
                                    static_cast<unsigned long>(earlier_launch.lanes), earlier_launch.rows_per_set);
                    }
                    std::vector<GradientSet> sets;
                    for (size_t i = 0; i < row.instances; ++i)
                        sets.push_back(GradientSet{randomTensor(dtype, x_dims, stream), randomTensor(dtype, y_dims, stream), randomTensor(dtype, y_dims, stream),
                                                   reads_result ? randomTensor(dtype, y_dims, stream) : Tensor()});
                    Tensor filter = randomTensor(dtype, filter_dims, stream);
                    const std::vector<Tensor> operands = {randomTensor(dtype, {spec.channels}, stream)};
                    Tensor dw = randomTensor(DataType::FP32, filter_dims, stream);
                    Tensor dbias = randomTensor(DataType::FP32, {spec.channels}, stream);
                    // One scratch, as a stream's scratch pool hands the same one out.
                    Tensor scratch = randomTensor(DataType::FP32, {std::max<uint64_t>(conv.scratchElements(items), 1)}, stream);
                    // --pass=backward: dX's kernels after the gradient kernel and its finish, on the dZ it stored (on dY
                    // where the epilogue has no derivative), which is a backward stage's launches in their order. dZ is
                    // then one buffer every run writes and reads, as the stage's scratch is, and dX a set's.
                    std::unique_ptr<DirectConvNdInputGradient> dx_conv;
                    std::vector<Tensor> dx_of_set;
                    Tensor stage_dz, dx_partial;
                    if (with_dx) {
                        DirectConvNd::ForwardSpec dx_forward = forward_spec;
                        dx_forward.load_ahead = load_ahead;
                        dx_conv = std::make_unique<DirectConvNdInputGradient>(dx_forward, gpu, dx_kernels);
                        for (size_t i = 0; i < row.instances; ++i) dx_of_set.push_back(randomTensor(dtype, x_dims, stream));
                        stage_dz = randomTensor(dtype, y_dims, stream);
                        dx_partial = randomTensor(DataType::FP32, {std::max<uint64_t>(dx_conv->partialElements(items), 1)}, stream);
                        const DirectConvNdForward& last = *dx_conv->kernels().back();
                        std::printf("# %s %s: then dX by %zu kernel(s) on the dZ stored, the last's: %u values, %u registers, %u blocks an SM\n", shape.name.c_str(),
                                    dtype_name.c_str(), dx_conv->kernels().size(), last.layout().window_values, last.registersPerThread(), last.blocksPerSm());
                    }
                    stream.synchronize();
                    size_t next = 0;
                    const auto runOn = [&](size_t at) {
                        GradientSet& set = sets[at];
                        const Tensor* const result = reads_result ? &set.y : nullptr;
                        Tensor& dz = with_dx ? stage_dz : set.dz;
                        if (ragged) {
                            conv.runRagged(set.x, offsets, filter, operands, set.dy, dz, dw, dbias, scratch, items, shape.n, stream, result);
                        } else {
                            conv.run(set.x, filter, operands, set.dy, dz, dw, dbias, scratch, shape.n, stream, result);
                        }
                        if (!with_dx) return;
                        const Tensor& upstream = activation ? dz : set.dy;
                        if (ragged) {
                            dx_conv->runRagged(upstream, offsets, filter, dx_of_set[at], items, shape.n, stream, &dx_partial);
                        } else {
                            dx_conv->run(upstream, filter, dx_of_set[at], shape.n, stream, &dx_partial);
                        }
                    };
                    const auto cold = [&]() { runOn(next++ % sets.size()); };
                    const auto warm = [&]() { runOn(0); };
                    row.cold_us = medianMicroseconds(cold, stream);
                    row.warm_us = medianMicroseconds(warm, stream);
                    row.layout = conv.layout();
                    // Of the kernel the launch ran: the one with the loop over batch items past one a set.
                    const DirectConvNdGradient::Launch launch = conv.launchFor(items);
                    row.registers = conv.registersPerThread();
                    row.local_bytes = conv.localBytesPerThread();
                    row.blocks_per_sm = conv.blocksPerSm();
                    row.compile_ms = conv.compileMilliseconds();
                    row.blocks = launch.grid_blocks;
                    row.lanes = launch.lanes;
                    row.steps_per_lane = launch.steps_per_lane;
                    row.rows_per_set = launch.rows_per_set;
                    row.scratch_mib = static_cast<double>(conv.scratchElements(items)) * 4.0 / 1048576.0;
                } else if (strided_dx) {
                    // dX of a strided forward no one thread holds: a kernel a class of dX's elements, all on the same dZ and filter.
                    DirectConvNdInputGradient conv(forward_spec, gpu, dx_kernels);
                    row.kernels = static_cast<uint32_t>(conv.kernels().size());
                    std::vector<Set> sets;
                    for (size_t i = 0; i < row.instances; ++i) sets.push_back(Set{randomTensor(dtype, x_dims, stream), randomTensor(dtype, y_dims, stream)});
                    Tensor filter = randomTensor(dtype, filter_dims, stream);
                    stream.synchronize();
                    size_t next = 0;
                    const auto cold = [&]() {
                        Set& set = sets[next++ % sets.size()];
                        conv.run(set.x, filter, set.y, shape.n, stream);
                    };
                    const auto warm = [&]() { conv.run(sets[0].x, filter, sets[0].y, shape.n, stream); };
                    row.cold_us = medianMicroseconds(cold, stream);
                    row.warm_us = medianMicroseconds(warm, stream);
                    row.compile_ms = conv.compileMilliseconds();
                    row.blocks_per_sm = ~0u;
                    for (const std::unique_ptr<DirectConvNdForward>& kernel : conv.kernels()) {
                        const DirectConvNdForward::Launch launch = kernel->launchFor(shape.n);
                        std::printf("# %s %s: dX kernel of the class at %s, %u taps: %u outputs, %u values, %u registers, %u blocks an SM, %u blocks, %lu lanes\n",
                                    shape.name.c_str(), dtype_name.c_str(), joined(kernel->spec().lattice->parts.front().offset).c_str(), kernel->layout().taps,
                                    kernel->layout().window_outputs, kernel->layout().window_values, kernel->registersPerThread(), kernel->blocksPerSm(),
                                    launch.grid_blocks, static_cast<unsigned long>(launch.lanes));
                        row.layout = kernel->layout();
                        row.registers = std::max(row.registers, kernel->registersPerThread());
                        row.local_bytes = std::max(row.local_bytes, kernel->localBytesPerThread());
                        row.blocks_per_sm = std::min(row.blocks_per_sm, kernel->blocksPerSm());
                        row.blocks += launch.grid_blocks;
                        row.lanes = launch.lanes;
                        row.steps_per_lane = launch.steps_per_lane;
                    }
                } else {
                DirectConvNdForward conv(spec, gpu);
                conv.setStepsPerLane(lane_steps);
                // A forward in parts (DirectConvNd::forwardParts): the row below is of every kernel, its thread the last's.
                for (const std::unique_ptr<DirectConvNdForward>& earlier : conv.earlierParts()) {
                    const DirectConvNdForward::Launch earlier_launch = earlier->launchFor(items);
                    std::printf("# %s %s: %u taps by a kernel before the row's (of %u): %u outputs, %u values, %u registers, %u blocks an SM, %u blocks, "
                                "%lu lanes\n",
                                shape.name.c_str(), dtype_name.c_str(), earlier->layout().taps, conv.layout().taps, earlier->layout().window_outputs,
                                earlier->layout().window_values, earlier->registersPerThread(), earlier->blocksPerSm(), earlier_launch.grid_blocks,
                                static_cast<unsigned long>(earlier_launch.lanes));
                }
                row.kernels = static_cast<uint32_t>(conv.earlierParts().size() + 1);
                std::vector<Set> sets;
                for (size_t i = 0; i < row.instances; ++i) {
                    // An FP8 y is written, not read: allocated, as it comes.
                    sets.push_back(Set{randomTensor(dtype, x_dims, stream),
                                       fp8_output.has_value() ? Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(spec.output_dtype, y_dims))
                                                              : randomTensor(dtype, y_dims, stream)});
                }
                // Its scale (1) and its amax, one of each for every run, as a stage's would be.
                DirectConvFp8Store fp8_store;
                if (fp8_output.has_value()) {
                    fp8_store.scale = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::FP32, {1}));
                    fp8_store.amax = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, gpu), TensorDescriptor(DataType::FP32, {1}));
                    fp8_store.scale.fill(1.0, stream);
                    fp8_store.amax.fill(0.0, stream);
                }
                const DirectConvFp8Store* const fp8_pointer = fp8_output.has_value() ? &fp8_store : nullptr;
                Tensor filter = randomTensor(dtype, filter_dims, stream);
                std::vector<Tensor> operands;
                if (!gradient) operands.push_back(randomTensor(dtype, {spec.channels}, stream));
                // The parts' sums between them, where y is not FP32: one buffer, as a stream's scratch pool hands the same one out.
                const uint64_t partial_elements = conv.partialElements(items);
                Tensor partial = randomTensor(DataType::FP32, {std::max<uint64_t>(partial_elements, 1)}, stream);
                Tensor* const partial_pointer = partial_elements != 0 ? &partial : nullptr;
                row.scratch_mib = static_cast<double>(partial_elements) * 4.0 / 1048576.0;
                stream.synchronize();

                size_t next = 0;
                const auto runOn = [&](Set& set) {
                    if (ragged) {
                        conv.runRagged(set.x, offsets, filter, operands, set.y, items, shape.n, stream, partial_pointer, nullptr, fp8_pointer);
                    } else {
                        conv.run(set.x, filter, operands, set.y, shape.n, stream, partial_pointer, nullptr, fp8_pointer);
                    }
                };
                const auto cold = [&]() { runOn(sets[next++ % sets.size()]); };
                const auto warm = [&]() { runOn(sets[0]); };
                row.cold_us = medianMicroseconds(cold, stream);
                row.warm_us = medianMicroseconds(warm, stream);
                row.layout = conv.layout();
                row.registers = conv.registersPerThread();
                row.local_bytes = conv.localBytesPerThread();
                row.blocks_per_sm = conv.blocksPerSm();
                row.compile_ms = conv.compileMilliseconds();
                const DirectConvNdForward::Launch launch = conv.launchFor(items);
                row.blocks = launch.grid_blocks;
                row.lanes = launch.lanes;
                row.steps_per_lane = launch.steps_per_lane;
                }
            } catch (const std::exception& error) {
                // A setting a case does not fit, or a kernel the device does not hold, is a line of its own.
                std::printf("# %s %s: %s\n", shape.name.c_str(), dtype_name.c_str(), error.what());
                std::fflush(stdout);
                continue;
            }
            const std::string line = format(
                "%s,%s,%lu,%lu,%s,%s,%u,%u,%.3f,%.3f,%.3f,%.3f,%u,%u,%u,%u,%u,%lu,%u,%zu,%.0f,%.1f,%u,%u,%.2f,%u,%u,%lu,%lu,%s,%lu,%u", row.name.c_str(), row.dtype.c_str(),
                static_cast<unsigned long>(shape.n), static_cast<unsigned long>(shape.c), joined(shape.size).c_str(), joined(shape.filter).c_str(),
                shape.stride, shape.dilation, row.cold_us, row.warm_us, row.bytes / row.cold_us * 1.0e-6, row.bytes / row.warm_us * 1.0e-6,
                row.layout.packet_elements, row.layout.block_threads, row.registers, row.blocks_per_sm, row.blocks, static_cast<unsigned long>(row.lanes),
                row.steps_per_lane, row.instances, row.rotation_mib, row.compile_ms, row.layout.window_outputs, row.layout.window_values, row.scratch_mib,
                row.rows_per_set, row.kernels, static_cast<unsigned long>(shape.outputChannels()), static_cast<unsigned long>(shape.groupCount()),
                ragged ? ragged_mix.c_str() : "-", static_cast<unsigned long>(row.active_values), row.local_bytes);
            std::printf("%s\n", line.c_str());
            std::fflush(stdout);
            if (csv != nullptr) {
                std::fprintf(csv, "%s\n", line.c_str());
                std::fflush(csv);
            }
            rows.push_back(row);
        }
    }
    if (csv != nullptr) std::fclose(csv);

    std::printf("\nSummary (microseconds; TB/s of %s)\n", gradient ? "dZ + filter + dX" : with_dx ? "x + the filter or the result + dY + the dZ stored + dX" : sums_pass ? (from_result ? "x + the result + dY + the dZ stored" : result_by_rule ? "x + the filter or the result + dY + the dZ stored" : "x + filter + dY + the dZ stored") : "x + filter + y");
    std::printf("%-46s %-5s | %9s %7s | %9s %7s | %s\n", "case", "dtype", "cold", "TB/s", "warm", "TB/s", "thread");
    for (const Row& row : rows) {
        std::printf("%-46s %-5s | %9.2f %7.3f | %9.2f %7.3f | ", row.name.c_str(), row.dtype.c_str(), row.cold_us, row.bytes / row.cold_us * 1.0e-6,
                    row.warm_us, row.bytes / row.warm_us * 1.0e-6);
        if (row.kernels > 1) std::printf("%u kernels, the last's: ", row.kernels);
        // With groups of several channels a thread is one output channel with its group's inputs.
        const std::string inputs = row.shape.grouped() ? format(" of %u inputs", row.layout.input_elements) : std::string();
        std::printf("%u outputs x %u channels%s, %u values, %u registers, %u blocks of %u\n", row.layout.window_outputs, row.layout.packet_elements,
                    inputs.c_str(), row.layout.window_values, row.registers, row.blocks, row.layout.block_threads);
    }
    return 0;
}

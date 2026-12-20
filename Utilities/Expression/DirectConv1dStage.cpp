#include "Utilities/Expression/DirectConv1dStage.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/FusedEquationInternal.h"

namespace ThorImplementation {
namespace {

uint64_t checkedProduct(uint64_t a, uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::overflow_error(std::string("Direct Conv1D ") + what + " overflows uint64_t.");
    }
    return a * b;
}

void requireDirectValueDType(DataType dtype, const char* what) {
    if (dtype != DataType::FP16 && dtype != DataType::BF16 && dtype != DataType::FP32) {
        throw std::runtime_error(std::string("Direct Conv1D supports FP16, BF16 and FP32 ") + what + ", received " +
                                 TensorDescriptor::getElementTypeName(dtype) + ".");
    }
}

const ExprNode& stageInput(const PhysicalExpression& expr, uint32_t node_idx, const char* what) {
    if (node_idx >= expr.nodes.size() || expr.nodes[node_idx].op != ExprOp::INPUT ||
        !expr.nodes[node_idx].input_tensor_dtype.has_value()) {
        throw std::runtime_error(std::string("Direct Conv1D stage ") + what + " must be a resolved local INPUT node.");
    }
    return expr.nodes[node_idx];
}

// The kernels' specs for a compiled convolution, before the tuning rules.
DirectConv1d::RaggedForwardSpec raggedForwardSpec(const CompiledDirectConv1d& c) {
    DirectConv1d::RaggedForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.offsets_dtype = c.offsets_dtype;
    spec.channels = c.fold ? c.output_channels : c.input_channels;
    spec.kernel_width = static_cast<uint32_t>(c.kernel_width);
    spec.dilation = static_cast<uint32_t>(c.spatial.dilation);
    spec.pre_padding = static_cast<uint32_t>(c.spatial.pre_padding);
    spec.epilogue = c.epilogue;
    spec.fold = c.fold;
    // A fold's groups are its planes' layout (a grouped mixing convolution's).
    if (c.fold && c.groups > 1) spec.fold_group_channels = c.output_channels / c.groups;
    spec.keep_preactivation = c.keep_preactivation;
    return spec;
}

// A dense stage's channels-last spec (outputDims has checked the shapes: x [N, W, C], filter [C, R, 1]).
DirectConv1d::ChannelsLastForwardSpec channelsLastForwardSpec(const CompiledDirectConv1d& c,
                                                               const std::vector<uint64_t>& input_dims,
                                                               const std::vector<uint64_t>& filter_dims,
                                                               const std::vector<uint64_t>& output_dims) {
    DirectConv1d::ChannelsLastForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.channels = filter_dims[0];
    spec.input_width = input_dims[1];
    spec.output_width = output_dims[1];
    spec.kernel_width = static_cast<uint32_t>(c.kernel_width);
    spec.stride = static_cast<uint32_t>(c.spatial.stride);
    spec.dilation = static_cast<uint32_t>(c.spatial.dilation);
    spec.pre_padding = static_cast<uint32_t>(c.spatial.pre_padding);
    spec.epilogue = c.epilogue;
    return spec;
}

// A mixing stage's convolution for one direction: its chunks' cap is the rule's for that direction on the device.
RaggedMixConv1dSpec mixConv1dSpec(const CompiledDirectConv1d& c, uint64_t input_channels, bool backward, int device) {
    RaggedMixConv1dSpec spec;
    spec.dtype = c.input_dtype;
    spec.output_dtype = c.output_dtype;
    spec.offsets_dtype = c.offsets_dtype;
    spec.capacity = c.ragged_max_active_values;
    spec.input_channels = input_channels;
    spec.output_channels = c.output_channels;
    spec.groups = static_cast<uint32_t>(c.groups);
    spec.kernel_width = static_cast<uint32_t>(c.kernel_width);
    spec.dilation = static_cast<uint32_t>(c.spatial.dilation);
    spec.pre_padding = static_cast<uint32_t>(c.spatial.pre_padding);
    spec.epilogue = c.epilogue;
    spec.gemm_compute_dtype = c.mix_gemm_compute_dtype;
    spec.plane_cap_bytes = mixConv1dPlaneCapBytes(device, backward, input_channels / c.groups);
    return spec;
}

// A mixing stage's x [A, C_in] and filter [C_in, R * C_out / groups]: C_in.
uint64_t mixInputChannels(const CompiledDirectConv1d& c, const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) {
    if (c.groups == 0 || c.output_channels == 0 || c.output_channels % c.groups != 0 || input_dims.size() != 2 ||
        input_dims[0] != c.ragged_max_active_values || input_dims[1] == 0 || input_dims[1] % c.groups != 0 ||
        filter_dims != std::vector<uint64_t>{input_dims[1], checkedProduct(c.kernel_width, c.output_channels / c.groups, "filter columns")}) {
        throw std::runtime_error(
            "Direct Conv1D mixing stage takes the ragged values [A, C_in] and the filter [C_in, R * C_out / groups], both divisible by its groups.");
    }
    return input_dims[1];
}

// A dense stage's rows: its x [N, W, C] (channels last) is the packed values of N rows of W values each, which the
// ragged depthwise kernels take with the offsets 0, W, 2 W ... N W. The stage owns those offsets: UINT32 while N * W fits,
// else UINT64. Written on `stream` when the stage is stamped.
struct UniformRows {
    uint64_t rows = 0;
    uint64_t values = 0;  // N * W
    Tensor offsets;       // [N + 1], on the stage's GPU
};

UniformRows uniformRows(const std::vector<uint64_t>& input_dims, const TensorPlacement& placement, const Stream& stream) {
    if (input_dims.size() != 3 || input_dims[0] == 0 || input_dims[1] == 0) {
        throw std::runtime_error("Dense direct Conv1D input must be [N, W, C], channels last.");
    }
    UniformRows out;
    out.rows = input_dims[0];
    const uint64_t width = input_dims[1];
    out.values = checkedProduct(out.rows, width, "dense direct Conv1D values");
    const bool narrow = out.values <= std::numeric_limits<uint32_t>::max();
    const TensorDescriptor descriptor(narrow ? DataType::UINT32 : DataType::UINT64, {out.rows + 1});
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), descriptor);
    for (uint64_t row = 0; row <= out.rows; ++row) {
        if (narrow) {
            host.getMemPtr<uint32_t>()[row] = static_cast<uint32_t>(row * width);
        } else {
            host.getMemPtr<uint64_t>()[row] = row * width;
        }
    }
    out.offsets = Tensor(placement, descriptor);
    Stream copy_stream = stream;
    out.offsets.copyFromAsync(host, copy_stream);
    copy_stream.synchronize();  // the host copy goes out of scope here
    return out;
}

// The width the wide backward starts at as tests set it; 0: the measured one.
std::atomic<uint32_t> wide_backward_min_taps_for_tests{0};

// A dense stage's kernels as tests set them: 0 the environment's, else 1 + the DenseKernels value.
std::atomic<uint32_t> dense_forward_kernels_for_tests{0};
std::atomic<uint32_t> dense_backward_kernels_for_tests{0};

DenseKernels denseKernelsFromEnvironment(const char* variable) {
    const char* value = std::getenv(variable);
    if (value != nullptr && std::strcmp(value, "ragged") == 0) return DenseKernels::RAGGED;
    if (value != nullptr && std::strcmp(value, "dense") == 0) return DenseKernels::DENSE;
    return DenseKernels::MEASURED;
}

}  // namespace

void setDenseForwardKernelsForTests(std::optional<DenseKernels> kernels) {
    dense_forward_kernels_for_tests.store(kernels.has_value() ? 1U + static_cast<uint32_t>(kernels.value()) : 0U);
}

DenseKernels denseForwardKernels() {
    const uint32_t set = dense_forward_kernels_for_tests.load();
    if (set != 0) return static_cast<DenseKernels>(set - 1U);
    static const DenseKernels from_environment = denseKernelsFromEnvironment("THOR_DIRECT_CONV1D_DENSE_FORWARD");
    return from_environment;
}

void setDenseBackwardKernelsForTests(std::optional<DenseKernels> kernels) {
    dense_backward_kernels_for_tests.store(kernels.has_value() ? 1U + static_cast<uint32_t>(kernels.value()) : 0U);
}

DenseKernels denseBackwardKernels() {
    const uint32_t set = dense_backward_kernels_for_tests.load();
    if (set != 0) return static_cast<DenseKernels>(set - 1U);
    static const DenseKernels from_environment = denseKernelsFromEnvironment("THOR_DIRECT_CONV1D_DENSE_BACKWARD");
    return from_environment;
}

bool denseForwardTakesTheDenseKernel(uint64_t kernel_width, uint64_t dilation, bool ragged_kernels_can) {
    if (kernel_width > DirectConv1d::kMaxKernelWidth) return false;
    if (!ragged_kernels_can) return true;
    switch (denseForwardKernels()) {
        case DenseKernels::DENSE:
            return true;
        case DenseKernels::RAGGED:
            return false;
        case DenseKernels::MEASURED:
            break;
    }
    // Under a dilation the ragged kernels gather their taps (DirectConv1d::kChannelsLastSharedShapeMaxTaps).
    return dilation > 1 || kernel_width <= DirectConv1d::kChannelsLastSharedShapeMaxTaps;
}

bool denseBackwardTakesTheDenseKernel(uint64_t kernel_width, uint64_t stride, uint64_t dilation, bool ragged_kernels_can) {
    if (kernel_width > DirectConv1d::kMaxKernelWidth || std::gcd(stride, dilation) != 1) return false;
    if (!ragged_kernels_can) return true;
    switch (denseBackwardKernels()) {
        case DenseKernels::DENSE:
            return true;
        case DenseKernels::RAGGED:
            return false;
        case DenseKernels::MEASURED:
            break;
    }
    // Every width the dense kernels have: the numbers are beside DirectConv1d::channelsLastBackwardCovers.
    return true;
}

std::optional<double> parseDenseGridMultiple(const char* text) {
    if (text == nullptr || text[0] == '\0') return std::nullopt;
    char* end = nullptr;
    const double multiple = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(multiple > 0.0) || multiple > 1024.0)
        throw std::invalid_argument(std::string("Direct conv1d: a grid multiple is a number in (0, 1024], not '") + text + "'.");
    return multiple;
}

std::optional<double> denseForwardGridMultiple() {
    static const std::optional<double> from_environment = parseDenseGridMultiple(std::getenv("THOR_DIRECT_CONV1D_DENSE_FORWARD_GRID"));
    return from_environment;
}

std::optional<double> denseBackwardGridMultiple() {
    static const std::optional<double> from_environment = parseDenseGridMultiple(std::getenv("THOR_DIRECT_CONV1D_DENSE_BACKWARD_GRID"));
    return from_environment;
}

std::optional<uint32_t> parseDensePassSteps(const char* text) {
    if (text == nullptr || text[0] == '\0') return std::nullopt;
    const std::string value(text);
    for (const uint32_t steps : {1U, 2U, 4U, 8U, 16U}) {
        if (value == std::to_string(steps)) return steps;
    }
    throw std::invalid_argument("Direct conv1d: a pass is 1, 2, 4, 8 or 16 steps, not '" + value + "'.");
}

std::optional<uint32_t> denseBackwardPassSteps() {
    static const std::optional<uint32_t> from_environment = parseDensePassSteps(std::getenv("THOR_DIRECT_CONV1D_DENSE_BACKWARD_PASS"));
    return from_environment;
}

bool denseLaunchLog() {
    static const bool from_environment = [] {
        const char* text = std::getenv("THOR_DIRECT_CONV1D_DENSE_LAUNCH_LOG");
        return text != nullptr && text[0] != '\0';
    }();
    return from_environment;
}

namespace {

// One line of the launch log, once a process.
void logDenseLaunch(const std::string& line) {
    static std::mutex mutex;
    static auto* printed = new std::unordered_set<std::string>();  // never destroyed
    const std::lock_guard<std::mutex> lock(mutex);
    if (!printed->insert(line).second) return;
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
}

// The shape's part of a launch log line.
std::string denseLaunchShape(const DirectConv1d::ChannelsLastForwardSpec& spec, uint64_t rows) {
    return " in=" + TensorDescriptor::getElementTypeName(spec.input_dtype) + " out=" + TensorDescriptor::getElementTypeName(spec.output_dtype) +
           " rows=" + std::to_string(rows) + " c=" + std::to_string(spec.channels) + " w=" + std::to_string(spec.input_width) +
           " w_out=" + std::to_string(spec.output_width) + " taps=" + std::to_string(spec.kernel_width) + " stride=" + std::to_string(spec.stride) +
           " dilation=" + std::to_string(spec.dilation);
}

}  // namespace

void setRaggedWideBackwardMinTapsForTests(std::optional<uint32_t> taps) { wide_backward_min_taps_for_tests.store(taps.value_or(0)); }

uint32_t raggedWideBackwardMinTaps() {
    const uint32_t set = wide_backward_min_taps_for_tests.load();
    return set != 0 ? set : DirectConv1d::kWideBackwardMinTaps;
}

std::vector<uint64_t> inferDirectConv1dOutputDims(const ExprNode& node,
                                                  const std::vector<uint64_t>& input_dims,
                                                  const std::vector<uint64_t>& filter_dims) {
    if (node.op != ExprOp::DIRECT_CONV1D) {
        throw std::runtime_error("inferDirectConv1dOutputDims called on a node that is not a direct Conv1D.");
    }
    const uint64_t groups = node.ragged_conv1d_groups;
    const uint64_t kernel_width = node.ragged_conv1d_kernel_width;
    if (node.direct_conv1d_fold) {
        // The tap planes [A, R * C_out] to [A, C_out]; the filter operand is a scalar that is not read. Groups are the
        // planes' layout.
        const uint64_t planes = checkedProduct(kernel_width, node.ragged_conv1d_output_channels, "tap planes");
        if (node.ragged_runtime_max_active_values == 0 || groups == 0 || node.ragged_conv1d_output_channels % groups != 0 || planes == 0 ||
            node.ragged_conv1d_input_channels != planes ||
            input_dims != std::vector<uint64_t>{node.ragged_runtime_max_active_values, planes}) {
            throw std::runtime_error("Direct Conv1D fold input must be the ragged tap planes [A, R * C_out] of the node's metadata.");
        }
        return {node.ragged_runtime_max_active_values, node.ragged_conv1d_output_channels};
    }
    const bool ragged = node.ragged_runtime_max_active_values != 0;
    if (!ragged) {
        // Dense, channels last: x [N, W, C] and a depthwise filter [C, kernel_width, 1], where
        // DirectConv1d::denseDepthwiseCovers. At stride 1 with the width kept its tensors are also the packed values of
        // N rows of W values, which the ragged depthwise kernels take (StampedDirectConv1d). Every other dense
        // convolution is cuDNN's (Expression::conv1d).
        if (filter_dims.size() != 3 || filter_dims[0] == 0 || filter_dims[1] != kernel_width || filter_dims[2] != 1 ||
            groups != filter_dims[0]) {
            throw std::runtime_error(
                "Dense direct Conv1D filter must be the depthwise [C, kernel_width, 1] (channels last), with groups = C.");
        }
        const uint64_t channels = filter_dims[0];
        if (input_dims.size() != 3 || input_dims[0] == 0 || input_dims[1] == 0 || input_dims[2] != channels) {
            throw std::runtime_error("Dense direct Conv1D input must be [N, W, C], channels last, with the filter's C.");
        }
        if ((node.ragged_conv1d_input_channels != 0 && node.ragged_conv1d_input_channels != channels) ||
            (node.ragged_conv1d_output_channels != 0 && node.ragged_conv1d_output_channels != channels)) {
            throw std::runtime_error("Dense direct Conv1D operands do not match the node's channel counts.");
        }
        const ConvolutionSpatial1d& spatial = node.ragged_conv_spatial_1d;
        const uint64_t output_width = spatial.outputWidth(input_dims[1], kernel_width);
        if (!DirectConv1d::denseDepthwiseCovers(kernel_width, static_cast<uint64_t>(spatial.stride), static_cast<uint64_t>(spatial.dilation),
                                                output_width == input_dims[1])) {
            throw std::runtime_error(
                "Dense direct Conv1D covers stride 1 with a padding that keeps the width (causal or same), and other strides and "
                "paddings up to " + std::to_string(DirectConv1d::kChannelsLastUnkeptMaxTaps) +
                " taps where the stride and the dilation share no factor.");
        }
        // The dense kernels read zeros past the row's end: at most one dilated filter's reach of them.
        if (static_cast<uint64_t>(spatial.post_padding) > static_cast<uint64_t>(spatial.dilation) * (kernel_width - 1)) {
            throw std::runtime_error("Dense direct Conv1D post padding must be at most dilation * (kernel_width - 1).");
        }
        return {input_dims[0], output_width, channels};
    }
    // Ragged depthwise: the filter is [C, 1, kernel_width], the same bytes as the dense [C, kernel_width, 1].
    if (filter_dims.size() != 3 || filter_dims[2] != kernel_width || groups == 0 || filter_dims[0] == 0 ||
        filter_dims[0] % groups != 0) {
        throw std::runtime_error("Direct Conv1D filter must be [C_out, C_in / groups, kernel_width] with C_out divisible by groups.");
    }
    const uint64_t output_channels = filter_dims[0];
    const uint64_t input_channels = checkedProduct(filter_dims[1], groups, "input channels");
    if (input_dims != std::vector<uint64_t>{node.ragged_runtime_max_active_values, node.ragged_conv1d_input_channels} ||
        input_channels != node.ragged_conv1d_input_channels || output_channels != node.ragged_conv1d_output_channels) {
        throw std::runtime_error("Ragged direct Conv1D values [A, C_in] or filter do not match the node's metadata.");
    }
    return {node.ragged_runtime_max_active_values, output_channels};
}

std::vector<uint64_t> CompiledDirectConv1d::outputDims(const std::vector<uint64_t>& input_dims,
                                                       const std::vector<uint64_t>& filter_dims) const {
    if (mix) {
        (void)mixInputChannels(*this, input_dims, filter_dims);
        return {ragged_max_active_values, output_channels};
    }
    ExprNode node;
    node.op = ExprOp::DIRECT_CONV1D;
    node.ragged_conv_spatial_1d = spatial;
    node.ragged_conv1d_input_channels = input_channels;
    node.ragged_conv1d_output_channels = output_channels;
    node.ragged_conv1d_kernel_width = kernel_width;
    node.ragged_conv1d_groups = groups;
    node.ragged_runtime_max_active_values = ragged_max_active_values;
    node.direct_conv1d_fold = fold;
    return inferDirectConv1dOutputDims(node, input_dims, filter_dims);
}

uint64_t CompiledDirectConv1d::flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const {
    if (fold) {
        return kernel_width;
    }
    if (mix) {
        if (filter_dims.size() != 2 || groups == 0) {
            throw std::runtime_error("Direct Conv1D mixing stage filter must be [C_in, R * C_out / groups].");
        }
        // The GEMM's multiply-adds for the R planes, and the fold's R adds: what the two stages it stands for count.
        return checkedProduct(2, checkedProduct(filter_dims[0] / groups, kernel_width, "FLOPs"), "FLOPs") + kernel_width;
    }
    if (filter_dims.size() != 3) {
        throw std::runtime_error("Direct Conv1D filter must be rank 3.");
    }
    return checkedProduct(2, checkedProduct(filter_dims[1], filter_dims[2], "FLOPs"), "FLOPs");
}

namespace {

// node: a DIRECT_CONV1D whose lhs, rhs and aux (the bias) are nodes of expr, and whose output dtype is set.
std::shared_ptr<CompiledDirectConv1d> compileDirectConv1dNode(const PhysicalExpression& expr, const ExprNode& node) {
    // A mixing backward stage that holds one of dX and dW has no x or no filter: that operand is a scalar constant
    // (as a fold's filter operand is), and the dtype they share is the other's.
    const auto absent = [&](uint32_t node_idx) {
        return node.direct_conv1d_mix && node_idx < expr.nodes.size() && expr.nodes[node_idx].op == ExprOp::SCALAR_FP;
    };
    const bool has_input = !absent(node.lhs), has_filter = !absent(node.rhs);
    if (!has_input && !has_filter) {
        throw std::runtime_error("A direct Conv1D mixing stage reads x or its filter.");
    }
    const ExprNode& input = has_input ? stageInput(expr, node.lhs, "input") : stageInput(expr, node.rhs, "filter");
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Direct Conv1D stage is missing its output dtype.");
    }

    auto compiled = std::make_shared<CompiledDirectConv1d>();
    compiled->fold = node.direct_conv1d_fold;
    compiled->mix = node.direct_conv1d_mix;
    compiled->mix_gemm_compute_dtype = node.direct_conv1d_mix_gemm_compute_dtype;
    if (compiled->mix && compiled->fold) {
        throw std::runtime_error("A direct Conv1D mixing stage is not a fold.");
    }
    compiled->mix_has_input = has_input;
    compiled->mix_has_filter = has_filter;
    compiled->input_dtype = input.input_tensor_dtype.value();
    if (!has_filter) {
        compiled->filter_dtype = compiled->input_dtype;
    } else if (compiled->fold) {
        // No filter: the operand is a scalar constant, and the dtype field is not read.
        if (node.rhs >= expr.nodes.size() || expr.nodes[node.rhs].op != ExprOp::SCALAR_FP) {
            throw std::runtime_error("Direct Conv1D fold stage's filter operand must be a scalar constant.");
        }
        compiled->filter_dtype = compiled->input_dtype;
    } else {
        compiled->filter_dtype = stageInput(expr, node.rhs, "filter").input_tensor_dtype.value();
    }
    compiled->output_dtype = node.output_dtype.value();
    requireDirectValueDType(compiled->input_dtype, "input");
    requireDirectValueDType(compiled->filter_dtype, "filter");
    requireDirectValueDType(compiled->output_dtype, "output");
    if (node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D stage is missing its bias.");
    }
    if (expr.nodes[node.aux].op == ExprOp::SCALAR_FP) {
        compiled->bias = expr.nodes[node.aux].scalar_fp;
    } else {
        const DataType bias_dtype = stageInput(expr, node.aux, "bias").input_tensor_dtype.value();
        requireDirectValueDType(bias_dtype, "bias");
        compiled->bias = bias_dtype;
    }

    compiled->kernel_width = node.ragged_conv1d_kernel_width;
    compiled->groups = node.ragged_conv1d_groups;
    compiled->spatial = node.ragged_conv_spatial_1d;
    compiled->input_channels = node.ragged_conv1d_input_channels;
    compiled->output_channels = node.ragged_conv1d_output_channels;
    // A fold holds no filter taps and takes wider filters than the kernels that do; a mixing stage's taps are folds'. A
    // depthwise convolution, ragged or dense, goes as wide on the wide kernels (DirectConv1d::isWide).
    const uint64_t widest = compiled->fold || compiled->mix ? DirectConv1d::kMaxFoldKernelWidth : DirectConv1d::kMaxWideKernelWidth;
    if (compiled->kernel_width == 0 || compiled->kernel_width > widest || compiled->groups == 0) {
        throw std::runtime_error("Direct Conv1D kernel width must be 1 ... " + std::to_string(widest) + " and groups positive.");
    }
    const ConvolutionSpatial1d& spatial = compiled->spatial;
    const int64_t receptive = static_cast<int64_t>(spatial.dilation) * static_cast<int64_t>(compiled->kernel_width - 1);
    if (spatial.stride <= 0 || spatial.dilation <= 0 || spatial.pre_padding < 0 || spatial.post_padding < 0 ||
        spatial.pre_padding > receptive) {
        throw std::runtime_error("Direct Conv1D covers positive stride and dilation and 0 ... dilation * (R - 1) zeros before a row.");
    }

    if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        const uint32_t slot = node.ragged_runtime_offsets_input_slot;
        const ExprNode* offsets = nullptr;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == slot) {
                offsets = &candidate;
                break;
            }
        }
        if (offsets == nullptr || !offsets->input_tensor_dtype.has_value()) {
            throw std::runtime_error("Ragged direct Conv1D row-partition slot does not reference a resolved local INPUT node.");
        }
        compiled->offsets_dtype = offsets->input_tensor_dtype.value();
        if (compiled->offsets_dtype != DataType::UINT32 && compiled->offsets_dtype != DataType::UINT64) {
            throw std::runtime_error("Ragged direct Conv1D offsets must be UINT32 or UINT64.");
        }
        compiled->ragged_offsets_input_slot = slot;
        compiled->ragged_batch_size = node.ragged_runtime_batch_size;
        compiled->ragged_max_active_values = node.ragged_runtime_max_active_values;
        if (compiled->ragged_batch_size == 0 || compiled->ragged_max_active_values == 0 || spatial.stride != 1) {
            throw std::runtime_error("Ragged direct Conv1D needs its partition's capacities and stride 1.");
        }
        if (compiled->fold) {
            if (compiled->output_channels == 0 || compiled->output_channels % compiled->groups != 0 ||
                compiled->input_channels != compiled->kernel_width * compiled->output_channels) {
                throw std::runtime_error("Direct Conv1D fold reads R * C_out tap planes, with C_out divisible by its groups.");
            }
        } else if (compiled->mix) {
            if (compiled->output_channels == 0 || compiled->output_channels % compiled->groups != 0 ||
                compiled->filter_dtype != compiled->input_dtype) {
                throw std::runtime_error("Direct Conv1D mixing stage needs C_out divisible by its groups and a filter in the values' dtype.");
            }
        } else if (compiled->input_channels == 0 || compiled->input_channels != compiled->output_channels ||
                   compiled->groups != compiled->input_channels) {
            throw std::runtime_error("Ragged direct Conv1D covers depthwise convolutions (groups = input = output channels).");
        }
    } else if (node.ragged_runtime_max_active_values != 0) {
        throw std::runtime_error("Ragged direct Conv1D stage is missing its row-partition binding.");
    }
    if ((compiled->fold || compiled->mix) && !compiled->ragged()) {
        throw std::runtime_error("A direct Conv1D fold or mixing stage is ragged.");
    }

    compiled->epilogue_json = node.direct_conv1d_epilogue;
    compiled->epilogue = directConv1dKernelEpilogue(compiled->epilogue_json, compiled->bias);
    if (node.op == ExprOp::DIRECT_CONV1D && node.direct_conv1d_fold_preactivation) {
        // Asked for by a forward compiled to retain it, for the node of the forward expression it names.
        if ((!compiled->fold && !compiled->mix) || node.direct_conv1d_fold_preactivation_node == UINT32_MAX) {
            throw std::runtime_error("Direct Conv1D: only a fold keeps its pre-activation, for a node of its forward expression.");
        }
        compiled->keep_preactivation = true;
        compiled->preactivation_node = node.direct_conv1d_fold_preactivation_node;
    }
    return compiled;
}

}  // namespace

std::shared_ptr<CompiledDirectConv1d> compileDirectConv1dStage(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size() || expr.nodes[expr.output_node].op != ExprOp::DIRECT_CONV1D) {
        throw std::runtime_error("Direct Conv1D stage output must be its DIRECT_CONV1D node.");
    }
    std::shared_ptr<CompiledDirectConv1d> compiled = compileDirectConv1dNode(expr, expr.nodes[expr.output_node]);
    if (compiled->mix && (!compiled->mix_has_input || !compiled->mix_has_filter)) {
        throw std::runtime_error("A forward direct Conv1D mixing stage reads x and its filter.");
    }
    return compiled;
}

StampedDirectConv1d::StampedDirectConv1d(std::shared_ptr<const CompiledDirectConv1d> compiled,
                                         Tensor input,
                                         Tensor filter,
                                         std::optional<Tensor> bias,
                                         std::optional<Tensor> offsets,
                                         Tensor output,
                                         const Stream& stream)
    : compiled_stage(std::move(compiled)),
      input(std::move(input)),
      filter(std::move(filter)),
      bias(std::move(bias)),
      offsets(std::move(offsets)),
      output(std::move(output)),
      stream(stream) {
    if (!compiled_stage) {
        throw std::runtime_error("StampedDirectConv1d requires a compiled stage.");
    }
    const CompiledDirectConv1d& c = *compiled_stage;
    if (this->input.getDataType() != c.input_dtype || (!c.fold && this->filter.getDataType() != c.filter_dtype) ||
        this->output.getDataType() != c.output_dtype) {
        throw std::runtime_error("StampedDirectConv1d tensor dtypes do not match the compiled stage.");
    }
    if (this->bias.has_value() != c.hasBiasTensor() ||
        (this->bias.has_value() && this->bias->getDataType() != std::get<DataType>(c.bias))) {
        throw std::runtime_error("StampedDirectConv1d bias does not match the compiled stage.");
    }
    if (this->offsets.has_value() != c.ragged() ||
        (this->offsets.has_value() && this->offsets->getDataType() != c.offsets_dtype)) {
        throw std::runtime_error("StampedDirectConv1d row offsets do not match the compiled stage.");
    }
    const std::vector<uint64_t> filter_dims = c.fold ? std::vector<uint64_t>{} : this->filter.getDimensions();
    const std::vector<uint64_t> output_dims = c.outputDims(this->input.getDimensions(), filter_dims);
    if (this->output.getDimensions() != output_dims) {
        throw std::runtime_error("StampedDirectConv1d output does not have the convolution's dimensions.");
    }
    const int device = static_cast<int>(gpuNum());
    if (this->input.getPlacement() != this->output.getPlacement() ||
        (!c.fold && this->filter.getPlacement() != this->output.getPlacement())) {
        throw std::runtime_error("StampedDirectConv1d tensors must be on the same GPU.");
    }

    if (c.mix) {
        if (c.keep_preactivation) {
            preactivation = Tensor(this->output.getPlacement(), TensorDescriptor(c.output_dtype, output_dims));
        }
        const uint64_t input_channels = mixInputChannels(c, this->input.getDimensions(), filter_dims);
        const RaggedMixConv1dSpec mix_spec = mixConv1dSpec(c, input_channels, false, device);
        if (raggedMixConv1dForwardOnDirectKernels(mix_spec, c.keep_preactivation)) {
            // The N-d family's ragged kernels: one launch, or one a part of the filter. They store the pre-activation
            // beside y where the plan keeps it and a plan reads it, as the fold does; a stage that keeps it compiles
            // them when its plans are linked (prepareKernels).
            mix_direct_forward = std::make_shared<RaggedMixConv1dDirectForward>(mix_spec, c.keep_preactivation, device);
            if (mix_direct_forward->scratchBytes() > 0) {
                workspace = StageScratch::privateBuffer(this->output.getPlacement(), mix_direct_forward->scratchBytes(), "direct_conv1d_mix");
            }
        } else {
            // The GEMMs and the folds of every row bucket, in chunks of the taps where the planes are large.
            mix_forward = std::make_shared<RaggedMixConv1dForward>(mix_spec, c.keep_preactivation, device);
            workspace = StageScratch::privateBuffer(this->output.getPlacement(), mix_forward->scratchBytes(), "direct_conv1d_mix");
        }
    } else if (c.fold) {
        // The fold's kernel: gather taps, whole packets.
        if (c.keep_preactivation) {
            preactivation = Tensor(this->output.getPlacement(), TensorDescriptor(c.output_dtype, output_dims));
        }
        ragged_forward = std::make_shared<RaggedDirectConv1dForward>(raggedForwardSpec(c), device);
    } else if (!c.ragged() &&
               denseForwardTakesTheDenseKernel(c.kernel_width, static_cast<uint64_t>(c.spatial.dilation),
                                               c.spatial.stride == 1 && output_dims[1] == this->input.getDimensions()[1])) {
        // Dense: the channels-last kernel.
        const DirectConv1d::ChannelsLastForwardSpec spec =
            channelsLastForwardSpec(c, this->input.getDimensions(), filter_dims, output_dims);
        dense_forward = std::make_shared<ChannelsLastDirectConv1dForward>(spec, device);
        if (const std::optional<double> multiple = denseForwardGridMultiple()) dense_forward->setResidentGridMultiple(multiple.value());
        if (denseLaunchLog()) {
            const uint64_t rows = this->input.getDimensions()[0];
            const ChannelsLastDirectConv1dForward::Launch launch = dense_forward->launchFor(rows);
            logDenseLaunch("# conv1d_dense_forward" + denseLaunchShape(spec, rows) + " packet=" + std::to_string(dense_forward->packetElements()) +
                           " pass=" + std::to_string(dense_forward->valuesPerStep()) + " lane_slots=" + std::to_string(dense_forward->laneSlots()) +
                           " registers=" + std::to_string(dense_forward->registersPerThread()) +
                           " block=" + std::to_string(dense_forward->threadsPerBlock()) +
                           " blocks_an_sm=" + std::to_string(dense_forward->blocksPerSm()) + " sms=" + std::to_string(dense_forward->smCount()) +
                           " lane=" + std::to_string(launch.values_per_lane) + " lanes=" + std::to_string(launch.lanes) +
                           " blocks=" + std::to_string(launch.grid_blocks));
        }
    } else {
        DirectConv1d::RaggedForwardSpec spec = raggedForwardSpec(c);
        if (!c.ragged()) {
            // Dense: N uniform rows on the ragged depthwise kernels (outputDims has checked the shapes).
            UniformRows rows = uniformRows(this->input.getDimensions(), this->output.getPlacement(), stream);
            uniform_rows = rows.rows;
            uniform_values = rows.values;
            uniform_offsets = rows.offsets;
            spec.channels = filter_dims[0];
            spec.offsets_dtype = rows.offsets.getDataType();
        }
        spec.taps = DirectConv1d::preferredTaps(spec);
        // Window taps and a wide filter take several values a pass; gather taps one.
        spec.values_per_step = DirectConv1d::preferredValuesPerStep(spec);
        ragged_forward = std::make_shared<RaggedDirectConv1dForward>(spec, device);
        // A wide filter is copied by tap for the kernel to read, each run.
        if (ragged_forward->scratchBytes() > 0) {
            workspace = StageScratch::privateBuffer(this->output.getPlacement(), ragged_forward->scratchBytes(), "direct_conv1d_wide");
        }
    }
}

const std::string& StampedDirectConv1d::kernelSource() const {
    if (mix_direct_forward) return mix_direct_forward->kernelSource(storesPreactivation());
    if (mix_forward) return mix_forward->kernelSource();
    return dense_forward ? dense_forward->source() : ragged_forward->source();
}

void StampedDirectConv1d::linkPreactivationReaders(bool read) {
    if (!preactivation.has_value()) return;
    preactivation_has_reader = preactivation_has_reader || read;
    // The kernels' forward alone has a backward that does not read it: it then runs the kernels that store y alone.
    preactivation_unread = !preactivation_has_reader && mix_direct_forward != nullptr;
    prepareKernels();
}

void StampedDirectConv1d::prepareKernels() const {
    if (mix_direct_forward) mix_direct_forward->prepare(storesPreactivation());
}

void StampedDirectConv1d::runOn(Stream& run_stream) const {
    const std::vector<Tensor> operands = bias.has_value() ? std::vector<Tensor>{bias.value()} : std::vector<Tensor>{};
    Tensor y = output;
    if (mix_forward || mix_direct_forward) {
        const CompiledDirectConv1d& c = *compiled_stage;
        const RowPartitionRuntime partition =
            RowPartitionRuntime::fromHostStateCarrier(offsets.value(), c.ragged_batch_size, c.ragged_max_active_values);
        const uint64_t active_values = partition.requireHostActiveValueCount();
        const std::optional<Tensor> scratch = workspace.tensorFor(run_stream, "DirectConv1d mixing stage");
        if (mix_direct_forward) {
            // The pre-activation with y where it is stored; else y alone, by the kernels that store no more.
            const bool keeps = storesPreactivation();
            Tensor kept = keeps ? preactivation.value() : Tensor();
            mix_direct_forward->run(input, offsets.value(), filter, operands, y, keeps ? &kept : nullptr,
                                    scratch.has_value() ? &scratch.value() : nullptr, active_values, c.ragged_batch_size, run_stream);
            return;
        }
        if (!scratch.has_value()) {
            throw std::runtime_error("DirectConv1d mixing stage has no scratch.");
        }
        Tensor z = preactivation.value_or(Tensor());
        mix_forward->run(input, offsets.value(), filter, operands, y, preactivation.has_value() ? &z : nullptr, scratch.value(), active_values,
                         c.ragged_batch_size, run_stream);
        return;
    }
    if (dense_forward) {
        dense_forward->run(input, filter, operands, y, input.getDimensions()[0], run_stream);
        return;
    }
    const CompiledDirectConv1d& c = *compiled_stage;
    // A ragged stage's rows are the batch's, published on its offsets; a dense stage's are its N uniform ones.
    const Tensor& row_offsets = c.ragged() ? offsets.value() : uniform_offsets.value();
    const uint64_t rows = c.ragged() ? c.ragged_batch_size : uniform_rows;
    const uint64_t active_values =
        c.ragged() ? RowPartitionRuntime::fromHostStateCarrier(offsets.value(), c.ragged_batch_size, c.ragged_max_active_values)
                         .requireHostActiveValueCount()
                   : uniform_values;
    if (preactivation.has_value()) {
        Tensor z = preactivation.value();
        ragged_forward->runKeeping(input, row_offsets, operands, y, z, active_values, rows, run_stream);
        return;
    }
    if (ragged_forward->scratchBytes() > 0) {
        const std::optional<Tensor> scratch = workspace.tensorFor(run_stream, "DirectConv1d wide stage");
        if (!scratch.has_value() || scratch->getArraySizeInBytes() < ragged_forward->scratchBytes()) {
            throw std::runtime_error("DirectConv1d wide stage has no scratch for its filter by tap.");
        }
        ragged_forward->run(input, row_offsets, filter, operands, y, active_values, rows, run_stream, &scratch.value());
        return;
    }
    ragged_forward->run(input, row_offsets, filter, operands, y, active_values, rows, run_stream);
}

std::optional<uint64_t> StampedDirectConv1d::publishedActiveValues(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_stage->ragged() || !offsets.has_value()) {
            return std::nullopt;
        }
        if (valid_example_count == 0 || valid_example_count >= compiled_stage->ragged_batch_size) {
            return RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(offsets.value());
        }
        return RowPartitionRuntime::getPublishedHostOffsetIfAvailable(offsets.value(), valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedDirectConv1d::runtimeLogicalFlopCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active = publishedActiveValues(valid_example_count);
        if (!active.has_value()) {
            return std::nullopt;
        }
        const std::vector<uint64_t> filter_dims = compiled_stage->fold ? std::vector<uint64_t>{} : filter.getDimensions();
        const uint64_t per_value = checkedProduct(compiled_stage->output_channels, compiled_stage->flopsPerOutputElement(filter_dims), "FLOPs");
        return checkedProduct(active.value(), per_value, "FLOPs");
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedDirectConv1d::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active = publishedActiveValues(valid_example_count);
        if (!active.has_value()) {
            return std::nullopt;
        }
        const CompiledDirectConv1d& c = *compiled_stage;
        // The output, and a kept pre-activation, which is one more store of the same size. A mixing stage's input
        // channels are its filter's rows.
        const uint64_t input_channels = c.mix ? filter.getDimensions().at(0) : c.input_channels;
        const uint64_t value_bytes =
            input_channels * static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(c.input_dtype)) +
            c.output_channels * static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(c.output_dtype)) *
                (storesPreactivation() ? 2u : 1u);
        uint64_t bytes = checkedProduct(active.value(), value_bytes, "bytes");
        if (!c.fold) {
            bytes += filter.getArraySizeInBytes();
        }
        if (bias.has_value()) {
            bytes += bias->getArraySizeInBytes();
        }
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

namespace {

bool isDirectConv1dBackwardRoute(ExprOp op) {
    return op == ExprOp::DIRECT_CONV1D_BACKWARD_X || op == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ||
           op == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS;
}

// Whether two routes are of the same forward convolution on the same local inputs.
bool sameConvolution(const ExprNode& a, const ExprNode& b) {
    return a.lhs == b.lhs && a.rhs == b.rhs && a.aux == b.aux && a.alpha_node == b.alpha_node &&
           a.direct_conv1d_mix == b.direct_conv1d_mix && (!a.direct_conv1d_mix || a.beta_node == b.beta_node) &&
           a.direct_conv1d_mix_gemm_compute_dtype == b.direct_conv1d_mix_gemm_compute_dtype &&
           a.ragged_conv_spatial_1d == b.ragged_conv_spatial_1d && a.ragged_conv1d_input_channels == b.ragged_conv1d_input_channels &&
           a.ragged_conv1d_output_channels == b.ragged_conv1d_output_channels &&
           a.ragged_conv1d_kernel_width == b.ragged_conv1d_kernel_width && a.ragged_conv1d_groups == b.ragged_conv1d_groups &&
           a.ragged_runtime_offsets_input_slot == b.ragged_runtime_offsets_input_slot &&
           a.ragged_runtime_batch_size == b.ragged_runtime_batch_size &&
           a.ragged_runtime_max_active_values == b.ragged_runtime_max_active_values &&
           a.direct_conv1d_epilogue == b.direct_conv1d_epilogue && a.direct_conv1d_fold == b.direct_conv1d_fold &&
           a.direct_conv1d_fold_preactivation == b.direct_conv1d_fold_preactivation;
}

}  // namespace

std::vector<uint64_t> directConv1dInputGradientDims(const ExprNode& route, const std::vector<uint64_t>& operand_dims) {
    if (!route.direct_conv1d_fold) {
        return operand_dims;
    }
    if (operand_dims != std::vector<uint64_t>{route.ragged_runtime_max_active_values, route.ragged_conv1d_output_channels}) {
        throw std::runtime_error("Direct Conv1D fold gradient takes the fold's output or pre-activation [A, C_out], where the derivative is taken.");
    }
    return {route.ragged_runtime_max_active_values, route.ragged_conv1d_input_channels};
}

std::vector<uint64_t> CompiledDirectConv1dBackward::filterDimsFrom(const std::vector<std::vector<uint64_t>>& input_dims) const {
    if (forward.fold) {
        return {};
    }
    if (input_dims.size() != stageInputCount()) {
        throw std::runtime_error("Direct Conv1D backward stage input count does not match its compiled binding.");
    }
    if (!forward.mix) {
        return input_dims[1];
    }
    if (forward.groups == 0 || forward.output_channels % forward.groups != 0) {
        throw std::runtime_error("Direct Conv1D mixing backward needs C_out divisible by its groups.");
    }
    const uint64_t columns = checkedProduct(forward.kernel_width, forward.output_channels / forward.groups, "filter columns");
    if (forward.mix_has_filter) {
        const std::vector<uint64_t>& filter_dims = input_dims[forward.mix_has_input ? 1 : 0];
        if (filter_dims.size() != 2 || filter_dims[0] == 0 || filter_dims[0] % forward.groups != 0 || filter_dims[1] != columns) {
            throw std::runtime_error("Direct Conv1D mixing backward takes the filter [C_in, R * C_out / groups], C_in divisible by its groups.");
        }
        return filter_dims;
    }
    const std::vector<uint64_t>& x_dims = input_dims[0];
    if (x_dims.size() != 2 || x_dims[1] == 0 || x_dims[1] % forward.groups != 0) {
        throw std::runtime_error("Direct Conv1D mixing backward takes x [A, C_in], C_in divisible by its groups.");
    }
    return {x_dims[1], columns};
}

DataType CompiledDirectConv1dBackward::outputDTypeFor(ExprOp route) const {
    switch (route) {
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            return forward.input_dtype;
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            return filter_gradient_dtype;
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            return bias_gradient_dtype;
        default:
            throw std::runtime_error("Direct Conv1D backward stage asked for the dtype of a route it does not have.");
    }
}

std::vector<uint64_t> CompiledDirectConv1dBackward::outputDimsFor(ExprOp route,
                                                                  const std::vector<std::vector<uint64_t>>& input_dims) const {
    if (input_dims.size() != stageInputCount()) {
        throw std::runtime_error("Direct Conv1D backward stage input count does not match its compiled binding.");
    }
    if (forward.fold) {
        const std::vector<uint64_t> output_dims = {forward.ragged_max_active_values, forward.output_channels};
        if (input_dims[0] != output_dims || input_dims[1] != output_dims) {
            throw std::runtime_error("Direct Conv1D fold backward takes the fold's output or pre-activation and dY, both [A, C_out].");
        }
        switch (route) {
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
                return {forward.ragged_max_active_values, forward.input_channels};
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
                if (!forward.hasBiasTensor()) {
                    throw std::runtime_error("Direct Conv1D bias gradient asked for without a bias tensor.");
                }
                return input_dims[2];
            default:
                throw std::runtime_error("Direct Conv1D fold backward stage asked for the dimensions of a route it does not have.");
        }
    }
    if (forward.mix) {
        // x [A, C_in] and the filter [C_in, R * C_out / groups] as far as the stage reads them, then dY [A, C_out].
        const std::vector<uint64_t> filter_dims = filterDimsFrom(input_dims);
        const std::vector<uint64_t> x_dims = {forward.ragged_max_active_values, filter_dims[0]};
        if ((forward.mix_has_input && input_dims[0] != x_dims) || input_dims[gradOutputInput()] != forward.outputDims(x_dims, filter_dims)) {
            throw std::runtime_error("Direct Conv1D mixing backward takes x [A, C_in] where it reads it and dY [A, C_out].");
        }
        switch (route) {
            case ExprOp::DIRECT_CONV1D_BACKWARD_X:
                if (!input_gradient) break;
                return x_dims;
            case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
                if (!filter_gradient) break;
                return filter_dims;
            case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
                if (!forward.hasBiasTensor()) {
                    throw std::runtime_error("Direct Conv1D bias gradient asked for without a bias tensor.");
                }
                return input_dims[gradOutputInput() + 1];
            default:
                break;
        }
        throw std::runtime_error("Direct Conv1D mixing backward stage asked for the dimensions of a route it does not have.");
    }
    if (forward.outputDims(input_dims[0], input_dims[1]) != input_dims[2]) {
        throw std::runtime_error("Direct Conv1D backward dY does not have the forward output's dimensions.");
    }
    switch (route) {
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            return input_dims[0];
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            return input_dims[1];
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            if (!forward.hasBiasTensor()) {
                throw std::runtime_error("Direct Conv1D bias gradient asked for without a bias tensor.");
            }
            return input_dims[3];
        default:
            throw std::runtime_error("Direct Conv1D backward stage asked for the dimensions of a route it does not have.");
    }
}

uint64_t CompiledDirectConv1dBackward::flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const {
    if (forward.fold) {
        return (forward.epilogue.derivative.empty() ? 0u : 1u) + (bias_gradient ? 1u : 0u);
    }
    if (forward.mix) {
        // The two gradient GEMMs; the derivative and dBias are the unfold's.
        const uint64_t gemm = forward.flopsPerOutputElement(filter_dims) - forward.kernel_width;
        return (input_gradient ? gemm : 0u) + (filter_gradient ? gemm : 0u) + (forward.epilogue.derivative.empty() ? 0u : 1u) +
               (bias_gradient ? 1u : 0u);
    }
    const uint64_t pass = forward.flopsPerOutputElement(filter_dims);
    uint64_t flops = 0;
    if (input_gradient) flops += pass;
    if (filter_gradient || bias_gradient) flops += pass;
    if (!forward.epilogue.derivative.empty()) flops += pass;
    if (bias_gradient) flops += 1;
    return flops;
}

std::shared_ptr<CompiledDirectConv1dBackward> compileDirectConv1dBackwardStage(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size() || !isDirectConv1dBackwardRoute(expr.nodes[expr.output_node].op)) {
        throw std::runtime_error("Direct Conv1D backward stage output must be one of its gradient routes.");
    }
    const ExprNode& root = expr.nodes[expr.output_node];
    const ExprNode& grad_output = stageInput(expr, root.aux, "dY");
    if (root.alpha_node >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D backward stage is missing the forward's bias.");
    }
    // The forward as it ran: its bias in aux, its output dtype dY's.
    ExprNode forward = root;
    forward.op = ExprOp::DIRECT_CONV1D;
    forward.aux = root.alpha_node;
    forward.alpha_node = UINT32_MAX;
    forward.output_dtype = grad_output.input_tensor_dtype.value();
    // On a route the flag says what its input operand carries; the backward stores no pre-activation.
    forward.direct_conv1d_fold_preactivation = false;
    forward.direct_conv1d_fold_preactivation_node = UINT32_MAX;

    auto compiled = std::make_shared<CompiledDirectConv1dBackward>();
    compiled->forward = *compileDirectConv1dNode(expr, forward);
    const bool fold = compiled->forward.fold;
    if (fold) {
        // The input operand is what the derivative is taken at, not the planes: y, or z where the routes say so. It
        // has dY's dtype.
        if (compiled->forward.input_dtype != compiled->forward.output_dtype) {
            throw std::runtime_error("Direct Conv1D fold backward takes the fold's output or pre-activation in dY's dtype.");
        }
        compiled->derivative_at_preactivation = root.direct_conv1d_fold_preactivation;
        const DirectConv1d::Epilogue& epilogue = compiled->forward.epilogue;
        if (compiled->derivative_at_preactivation && epilogue.derivative.empty()) {
            throw std::runtime_error("Direct Conv1D fold backward was handed a pre-activation its epilogue has no derivative at.");
        }
        if (!compiled->derivative_at_preactivation && !epilogue.derivative.empty() && epilogue.result_derivative.empty()) {
            throw std::runtime_error(
                "Direct Conv1D fold backward: this epilogue's derivative cannot be taken from the fold's output; its routes "
                "must carry the fold's pre-activation (ExprNode::direct_conv1d_fold_preactivation).");
        }
    } else if (compiled->forward.mix) {
        // What the derivative is taken at is a local input of its own, in dY's dtype: y, or z where the routes say so.
        const ExprNode& derivative_at = stageInput(expr, root.beta_node, "what the derivative is taken at");
        if (derivative_at.input_tensor_dtype.value() != compiled->forward.output_dtype) {
            throw std::runtime_error("Direct Conv1D mixing backward takes the forward's output or pre-activation in dY's dtype.");
        }
        compiled->mix_derivative_input_slot = derivative_at.input_slot;
        compiled->derivative_at_preactivation = root.direct_conv1d_fold_preactivation;
        const DirectConv1d::Epilogue& epilogue = compiled->forward.epilogue;
        if (compiled->derivative_at_preactivation && epilogue.derivative.empty()) {
            throw std::runtime_error("Direct Conv1D mixing backward was handed a pre-activation its epilogue has no derivative at.");
        }
        if (!compiled->derivative_at_preactivation && !epilogue.derivative.empty() && epilogue.result_derivative.empty()) {
            throw std::runtime_error(
                "Direct Conv1D mixing backward: this epilogue's derivative cannot be taken from the output; its routes must carry the "
                "pre-activation.");
        }
    } else if (root.direct_conv1d_fold_preactivation) {
        throw std::runtime_error("Direct Conv1D backward: only a fold's routes carry a pre-activation.");
    }
    for (const ExprNode& route : expr.nodes) {
        if (!isDirectConv1dBackwardRoute(route.op)) continue;
        if (!sameConvolution(route, root) || !route.output_dtype.has_value()) {
            throw std::runtime_error("Direct Conv1D backward stage holds routes of different convolutions or unresolved dtypes.");
        }
        const DataType dtype = route.output_dtype.value();
        if (route.op == ExprOp::DIRECT_CONV1D_BACKWARD_X) {
            if (fold) {
                // The planes' gradient, in the planes' dtype.
                if (compiled->input_gradient) throw std::runtime_error("Direct Conv1D fold's plane gradient must appear once.");
                requireDirectValueDType(dtype, "plane gradient");
                compiled->forward.input_dtype = dtype;
            } else if (compiled->input_gradient || dtype != compiled->forward.input_dtype) {
                throw std::runtime_error("Direct Conv1D dX must appear once and have x's storage dtype.");
            }
            compiled->input_gradient = true;
        } else if (route.op == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER) {
            if (fold) throw std::runtime_error("A direct Conv1D fold has no filter gradient.");
            if (compiled->filter_gradient) throw std::runtime_error("Direct Conv1D dW must appear once.");
            requireDirectValueDType(dtype, "filter gradient");
            compiled->filter_gradient = true;
            compiled->filter_gradient_dtype = dtype;
        } else {
            if (compiled->bias_gradient || !compiled->forward.hasBiasTensor()) {
                throw std::runtime_error("Direct Conv1D dBias must appear once and needs a bias tensor.");
            }
            requireDirectValueDType(dtype, "bias gradient");
            compiled->bias_gradient = true;
            compiled->bias_gradient_dtype = dtype;
        }
    }
    if (compiled->forward.mix && ((!compiled->input_gradient && !compiled->filter_gradient) ||
                                  compiled->input_gradient != compiled->forward.mix_has_filter ||
                                  compiled->filter_gradient != compiled->forward.mix_has_input)) {
        throw std::runtime_error(
            "A direct Conv1D mixing backward stage holds dX, dW or both, and reads the filter exactly where it holds dX and x "
            "exactly where it holds dW.");
    }
    if (!compiled->bias_gradient) {
        compiled->forward.epilogue.bias_operand = -1;  // the kernel then reduces no dBias
    }
    return compiled;
}

StampedDirectConv1dBackward::StampedDirectConv1dBackward(std::shared_ptr<const CompiledDirectConv1dBackward> compiled,
                                                         Tensor input,
                                                         Tensor filter,
                                                         Tensor grad_output,
                                                         std::optional<Tensor> bias,
                                                         std::optional<Tensor> offsets,
                                                         std::optional<Tensor> input_grad,
                                                         std::optional<Tensor> filter_grad,
                                                         std::optional<Tensor> bias_grad,
                                                         const Stream& stream,
                                                         std::optional<Tensor> derivative_at)
    : compiled_stage(std::move(compiled)),
      input(std::move(input)),
      filter(std::move(filter)),
      grad_output(std::move(grad_output)),
      bias(std::move(bias)),
      offsets(std::move(offsets)),
      input_grad(std::move(input_grad)),
      filter_grad(std::move(filter_grad)),
      bias_grad(std::move(bias_grad)),
      stream(stream),
      derivative_at(std::move(derivative_at)) {
    if (!compiled_stage) {
        throw std::runtime_error("StampedDirectConv1dBackward requires a compiled stage.");
    }
    const CompiledDirectConv1dBackward& c = *compiled_stage;
    const CompiledDirectConv1d& f = c.forward;
    if (this->derivative_at.has_value() != f.mix) {
        throw std::runtime_error("StampedDirectConv1dBackward: exactly a mixing stage takes what its derivative is taken at.");
    }
    if (f.fold) {
        stampUnfold();
        return;
    }
    if (f.mix) {
        stampMix();
        return;
    }
    if (this->input.getDataType() != f.input_dtype || this->filter.getDataType() != f.filter_dtype ||
        this->grad_output.getDataType() != f.output_dtype) {
        throw std::runtime_error("StampedDirectConv1dBackward tensor dtypes do not match the compiled stage.");
    }
    if (this->bias.has_value() != f.hasBiasTensor() || (this->bias.has_value() && this->bias->getDataType() != std::get<DataType>(f.bias))) {
        throw std::runtime_error("StampedDirectConv1dBackward bias does not match the compiled stage.");
    }
    if (this->offsets.has_value() != f.ragged() || (this->offsets.has_value() && this->offsets->getDataType() != f.offsets_dtype)) {
        throw std::runtime_error("StampedDirectConv1dBackward row offsets do not match the compiled stage.");
    }
    const std::vector<uint64_t> input_dims = this->input.getDimensions();
    const std::vector<uint64_t> filter_dims = this->filter.getDimensions();
    const std::vector<uint64_t> output_dims = f.outputDims(input_dims, filter_dims);
    if (this->grad_output.getDimensions() != output_dims) {
        throw std::runtime_error("StampedDirectConv1dBackward dY does not have the forward output's dimensions.");
    }
    const auto requireGradient = [&](const std::optional<Tensor>& gradient, bool asked, DataType dtype,
                                     const std::vector<uint64_t>& dims, const char* what) {
        if (gradient.has_value() != asked ||
            (asked && (gradient->getDataType() != dtype || gradient->getDimensions() != dims ||
                       gradient->getPlacement() != this->filter.getPlacement()))) {
            throw std::runtime_error(std::string("StampedDirectConv1dBackward ") + what + " does not match the compiled stage.");
        }
    };
    requireGradient(this->input_grad, c.input_gradient, f.input_dtype, input_dims, "dX");
    requireGradient(this->filter_grad, c.filter_gradient, c.filter_gradient_dtype, filter_dims, "dW");
    requireGradient(this->bias_grad, c.bias_gradient, c.bias_gradient_dtype,
                    this->bias.has_value() ? this->bias->getDimensions() : std::vector<uint64_t>{}, "dBias");
    if (this->input.getPlacement() != this->filter.getPlacement() || this->grad_output.getPlacement() != this->filter.getPlacement()) {
        throw std::runtime_error("StampedDirectConv1dBackward tensors must be on the same GPU.");
    }
    if (!c.filter_gradient && c.bias_gradient) {
        filter_grad_unused = Tensor(this->filter.getPlacement(), TensorDescriptor(c.filter_gradient_dtype, filter_dims));
    }

    const int device = static_cast<int>(gpuNum());
    uint64_t scratch_elements = 0;
    if (!f.ragged() && denseBackwardTakesTheDenseKernel(f.kernel_width, static_cast<uint64_t>(f.spatial.stride),
                                                        static_cast<uint64_t>(f.spatial.dilation),
                                                        f.spatial.stride == 1 && output_dims[1] == input_dims[1])) {
        // Dense: the channels-last kernels. Every batch item is active.
        DirectConv1d::ChannelsLastBackwardSpec spec;
        spec.forward = channelsLastForwardSpec(f, input_dims, filter_dims, output_dims);
        spec.input_gradient = c.input_gradient;
        spec.filter_gradient = c.filter_gradient || c.bias_gradient;
        spec.filter_gradient_dtype = c.filter_gradient_dtype;
        spec.bias_gradient_dtype = c.bias_gradient_dtype;
        spec.forward.max_packet_elements = DirectConv1d::preferredMaxPacketElements(spec);
        if (const std::optional<uint32_t> pass = denseBackwardPassSteps()) spec.values_per_pass = pass.value();
        dense_backward = std::make_shared<ChannelsLastDirectConv1dBackward>(spec, device);
        if (const std::optional<double> multiple = denseBackwardGridMultiple()) {
            // The share alone: not the blocks an SM the kernel's own rule means to fill.
            dense_backward->setResidentGridMultiple(multiple.value());
            dense_backward->setLaunchBlocksPerSm(0);
        }
        uniform_rows = input_dims[0];
        uniform_values = checkedProduct(input_dims[0], input_dims[1], "dense values");
        scratch_elements = dense_backward->scratchElements(uniform_rows);
        if (denseLaunchLog()) {
            const ChannelsLastDirectConv1dBackward::Launch launch = dense_backward->launchFor(uniform_rows);
            const uint32_t sum_taps = spec.filter_gradient ? DirectConv1d::preferredSumTapsPerGroup(spec) : 0;
            const std::string sums = sum_taps != 0 ? "memory_by_" + std::to_string(sum_taps) : std::string("held");
            logDenseLaunch("# conv1d_dense_backward" + denseLaunchShape(spec.forward, uniform_rows) +
                           " packet=" + std::to_string(dense_backward->packetElements()) + " pass=" + std::to_string(dense_backward->valuesPerPass()) +
                           " sums=" + sums +
                           " warm_up=" + std::to_string(dense_backward->warmUpSteps()) + " lead=" + std::to_string(dense_backward->leadSteps()) + " lane_slots=" + std::to_string(dense_backward->laneSlots()) +
                           " lanes_a_sum=" + std::to_string(dense_backward->lanesPerSum()) +
                           " registers=" + std::to_string(dense_backward->registersPerThread()) +
                           " blocks_an_sm=" + std::to_string(dense_backward->blocksPerSm()) + " sms=" + std::to_string(dense_backward->smCount()) +
                           " meant_an_sm=" + std::to_string(dense_backward->launchBlocksPerSm()) +
                           " lane=" + std::to_string(launch.values_per_lane) + " lanes=" + std::to_string(launch.lanes) +
                           " blocks=" + std::to_string(launch.grid_blocks) + " sets=" + std::to_string(dense_backward->sumSets(uniform_rows)));
        }
    } else {
        DirectConv1d::RaggedBackwardSpec spec;
        spec.forward = raggedForwardSpec(f);
        if (!f.ragged()) {
            // Dense: N uniform rows on the ragged depthwise kernels (outputDims has checked the shapes).
            UniformRows rows = uniformRows(input_dims, this->filter.getPlacement(), stream);
            uniform_rows = rows.rows;
            uniform_values = rows.values;
            uniform_offsets = rows.offsets;
            spec.forward.channels = filter_dims[0];
            spec.forward.offsets_dtype = rows.offsets.getDataType();
        }
        spec.input_gradient = c.input_gradient;
        spec.filter_gradient = c.filter_gradient || c.bias_gradient;
        spec.filter_gradient_dtype = c.filter_gradient_dtype;
        spec.bias_gradient_dtype = c.bias_gradient_dtype;
        // From the measured width a backward is the wide form's kernels, though the forward still holds its taps.
        spec.forward.filter_by_tap = spec.forward.kernel_width <= DirectConv1d::kMaxKernelWidth &&
                                     DirectConv1d::wideBackwardPreferred(spec.forward, raggedWideBackwardMinTaps());
        spec.forward.taps = DirectConv1d::preferredTaps(spec);
        spec.forward.max_packet_elements = DirectConv1d::preferredMaxPacketElements(spec);
        spec.forward.values_per_step =
            spec.forward.taps == DirectConv1d::Taps::WINDOW ? DirectConv1d::preferredValuesPerStep(spec) : 1;
        ragged_backward = std::make_shared<RaggedDirectConv1dBackward>(spec, device);
        // A wide backward's scratch holds dZ: sized by the most values the partition has.
        scratch_elements = ragged_backward->maxScratchElements(f.ragged() ? f.ragged_max_active_values : uniform_values);
    }
    if (scratch_elements > 0) {
        workspace = StageScratch::privateBuffer(this->filter.getPlacement(),
                                                checkedProduct(scratch_elements, sizeof(float), "scratch bytes"),
                                                "direct_conv1d_backward");
    }
}

// A fold's routes: the unfold kernel, with the derivative taken at y.
void StampedDirectConv1dBackward::stampUnfold() {
    const CompiledDirectConv1dBackward& c = *compiled_stage;
    const CompiledDirectConv1d& f = c.forward;
    const TensorPlacement placement = grad_output.getPlacement();
    if (input.getDataType() != f.output_dtype || grad_output.getDataType() != f.output_dtype) {
        throw std::runtime_error("StampedDirectConv1dBackward: what a fold's derivative is taken at and dY must have the compiled output dtype.");
    }
    if (bias.has_value() != f.hasBiasTensor() || (bias.has_value() && bias->getDataType() != std::get<DataType>(f.bias))) {
        throw std::runtime_error("StampedDirectConv1dBackward bias does not match the compiled stage.");
    }
    if (!offsets.has_value() || offsets->getDataType() != f.offsets_dtype) {
        throw std::runtime_error("StampedDirectConv1dBackward row offsets do not match the compiled stage.");
    }
    const std::vector<uint64_t> output_dims = {f.ragged_max_active_values, f.output_channels};
    if (input.getDimensions() != output_dims || grad_output.getDimensions() != output_dims) {
        throw std::runtime_error("StampedDirectConv1dBackward: what a fold's derivative is taken at and dY must be [A, C_out].");
    }
    const auto requireGradient = [&](const std::optional<Tensor>& gradient, bool asked, DataType dtype,
                                     const std::vector<uint64_t>& dims, const char* what) {
        if (gradient.has_value() != asked ||
            (asked && (gradient->getDataType() != dtype || gradient->getDimensions() != dims || gradient->getPlacement() != placement))) {
            throw std::runtime_error(std::string("StampedDirectConv1dBackward ") + what + " does not match the compiled stage.");
        }
    };
    requireGradient(input_grad, c.input_gradient, f.input_dtype, {f.ragged_max_active_values, f.input_channels}, "the planes' gradient");
    requireGradient(bias_grad, c.bias_gradient, c.bias_gradient_dtype, {f.output_channels}, "dBias");
    if (filter_grad.has_value()) {
        throw std::runtime_error("StampedDirectConv1dBackward: a fold has no filter gradient.");
    }
    if (input.getPlacement() != placement || (bias.has_value() && bias->getPlacement() != placement)) {
        throw std::runtime_error("StampedDirectConv1dBackward tensors must be on the same GPU.");
    }
    if (!c.input_gradient) {
        input_grad_unused = Tensor(placement, TensorDescriptor(f.input_dtype, {f.ragged_max_active_values, f.input_channels}));
    }

    DirectConv1d::RaggedUnfoldSpec spec;
    spec.fold = raggedForwardSpec(f);
    spec.derivative_from =
        c.derivative_at_preactivation ? DirectConv1d::DerivativeFrom::PREACTIVATION : DirectConv1d::DerivativeFrom::RESULT;
    spec.bias_gradient = c.bias_gradient;
    spec.bias_gradient_dtype = c.bias_gradient_dtype;
    ragged_unfold = std::make_shared<RaggedDirectConv1dUnfold>(spec, static_cast<int>(gpuNum()));
    if (ragged_unfold->biasGradient() != c.bias_gradient) {
        throw std::runtime_error("StampedDirectConv1dBackward: the unfold kernel's bias gradient does not match the compiled stage.");
    }
    const uint64_t scratch_elements = ragged_unfold->maxScratchElements();
    if (scratch_elements > 0) {
        workspace = StageScratch::privateBuffer(placement, checkedProduct(scratch_elements, sizeof(float), "scratch bytes"),
                                                "direct_conv1d_backward");
    }
}

void StampedDirectConv1dBackward::stampMix() {
    const CompiledDirectConv1dBackward& c = *compiled_stage;
    const CompiledDirectConv1d& f = c.forward;
    const TensorPlacement placement = grad_output.getPlacement();
    // x is read where dW is held, the filter where dX is.
    if ((f.mix_has_input && input.getDataType() != f.input_dtype) || (f.mix_has_filter && filter.getDataType() != f.filter_dtype) ||
        grad_output.getDataType() != f.output_dtype || derivative_at->getDataType() != f.output_dtype) {
        throw std::runtime_error("StampedDirectConv1dBackward mixing stage tensor dtypes do not match the compiled stage.");
    }
    if (bias.has_value() != f.hasBiasTensor() || (bias.has_value() && bias->getDataType() != std::get<DataType>(f.bias))) {
        throw std::runtime_error("StampedDirectConv1dBackward bias does not match the compiled stage.");
    }
    if (!offsets.has_value() || offsets->getDataType() != f.offsets_dtype) {
        throw std::runtime_error("StampedDirectConv1dBackward row offsets do not match the compiled stage.");
    }
    const uint64_t filter_columns = checkedProduct(f.kernel_width, f.groups == 0 ? 0 : f.output_channels / f.groups, "filter columns");
    if ((f.mix_has_input && input.getDimensions().size() != 2) || (f.mix_has_filter && filter.getDimensions().size() != 2)) {
        throw std::runtime_error("StampedDirectConv1dBackward: a mixing stage's x and filter are rank 2.");
    }
    mix_input_channels = f.mix_has_input ? input.getDimensions()[1] : filter.getDimensions()[0];
    const std::vector<uint64_t> input_dims = {f.ragged_max_active_values, mix_input_channels};
    const std::vector<uint64_t> filter_dims = {mix_input_channels, filter_columns};
    if ((f.mix_has_input && input.getDimensions() != input_dims) || (f.mix_has_filter && filter.getDimensions() != filter_dims)) {
        throw std::runtime_error("StampedDirectConv1dBackward: a mixing stage takes x [A, C_in] and the filter [C_in, R * C_out / groups].");
    }
    const std::vector<uint64_t> output_dims = f.outputDims(input_dims, filter_dims);
    if (grad_output.getDimensions() != output_dims || derivative_at->getDimensions() != output_dims) {
        throw std::runtime_error("StampedDirectConv1dBackward: a mixing stage's dY and what its derivative is taken at must be [A, C_out].");
    }
    const auto requireGradient = [&](const std::optional<Tensor>& gradient, bool asked, DataType dtype,
                                     const std::vector<uint64_t>& dims, const char* what) {
        if (gradient.has_value() != asked ||
            (asked && (gradient->getDataType() != dtype || gradient->getDimensions() != dims || gradient->getPlacement() != placement))) {
            throw std::runtime_error(std::string("StampedDirectConv1dBackward ") + what + " does not match the compiled stage.");
        }
    };
    requireGradient(input_grad, c.input_gradient, f.input_dtype, input_dims, "dX");
    requireGradient(filter_grad, c.filter_gradient, f.input_dtype, filter_dims, "dW");
    requireGradient(bias_grad, c.bias_gradient, c.bias_gradient_dtype, bias.has_value() ? bias->getDimensions() : std::vector<uint64_t>{},
                    "dBias");
    if (c.filter_gradient && c.filter_gradient_dtype != f.input_dtype) {
        throw std::runtime_error("StampedDirectConv1dBackward: a mixing stage's dW has the filter's dtype.");
    }
    if ((f.mix_has_input && input.getPlacement() != placement) || (f.mix_has_filter && filter.getPlacement() != placement) ||
        derivative_at->getPlacement() != placement || (bias.has_value() && bias->getPlacement() != placement)) {
        throw std::runtime_error("StampedDirectConv1dBackward tensors must be on the same GPU.");
    }

    const int device = static_cast<int>(gpuNum());
    RaggedMixConv1dBackward::Gradients gradients;
    gradients.input = c.input_gradient;
    gradients.filter = c.filter_gradient;
    gradients.bias = c.bias_gradient;
    gradients.bias_dtype = c.bias_gradient_dtype;
    gradients.derivative_from =
        c.derivative_at_preactivation ? DirectConv1d::DerivativeFrom::PREACTIVATION : DirectConv1d::DerivativeFrom::RESULT;
    const RaggedMixConv1dSpec mix_spec = mixConv1dSpec(f, mixInputChannels(f, input_dims, filter_dims), true, device);
    // The N-d family's ragged kernels where the stage has x, which they walk, and they cover its gradients with what it
    // holds: without the filter (dW alone, a first layer's) those that take the derivative from what the stage is
    // given as stored and read no filter. Else the GEMMs and unfolds.
    if (f.mix_has_input && raggedMixConv1dBackwardOnDirectKernels(mix_spec, gradients, f.mix_has_filter)) {
        mix_direct_backward = std::make_shared<RaggedMixConv1dDirectBackward>(mix_spec, gradients, f.mix_has_filter, device);
        if (mix_direct_backward->biasGradient() != c.bias_gradient) {
            throw std::runtime_error("StampedDirectConv1dBackward: the mixing stage's bias gradient does not match the compiled stage.");
        }
        if (mix_direct_backward->scratchBytes() > 0) {
            workspace = StageScratch::privateBuffer(placement, mix_direct_backward->scratchBytes(), "direct_conv1d_mix_backward");
        }
        return;
    }
    mix_backward = std::make_shared<RaggedMixConv1dBackward>(mix_spec, gradients, device);
    if (mix_backward->biasGradient() != c.bias_gradient) {
        throw std::runtime_error("StampedDirectConv1dBackward: the mixing stage's bias gradient does not match the compiled stage.");
    }
    workspace = StageScratch::privateBuffer(placement, mix_backward->scratchBytes(), "direct_conv1d_mix_backward");
}

const std::string& StampedDirectConv1dBackward::kernelSource() const {
    if (mix_direct_backward) return mix_direct_backward->kernelSource();
    if (mix_backward) return mix_backward->kernelSource();
    if (ragged_unfold) return ragged_unfold->source();
    if (dense_backward) return dense_backward->source();
    return ragged_backward->source();
}

void StampedDirectConv1dBackward::zeroParameterGradients(Stream& run_stream) const {
    if (filter_grad.has_value()) {
        Tensor dw = filter_grad.value();
        dw.memsetAsync(run_stream, 0);
    }
    if (bias_grad.has_value()) {
        Tensor dbias = bias_grad.value();
        dbias.memsetAsync(run_stream, 0);
    }
}

void StampedDirectConv1dBackward::runOn(Stream& run_stream) const {
    const CompiledDirectConv1dBackward& c = *compiled_stage;
    const std::vector<Tensor> operands = bias.has_value() ? std::vector<Tensor>{bias.value()} : std::vector<Tensor>{};
    Tensor dx = input_grad.has_value() ? input_grad.value() : input_grad_unused.value_or(Tensor());
    Tensor dw = filter_grad.has_value() ? filter_grad.value() : filter_grad_unused.value_or(Tensor());
    Tensor dbias = bias_grad.value_or(Tensor());
    // A ragged stage's rows are the batch's, published on its offsets; a dense stage's are its N uniform ones.
    const uint64_t active = c.ragged() ? RowPartitionRuntime::fromHostStateCarrier(offsets.value(),
                                                                                    c.forward.ragged_batch_size,
                                                                                    c.forward.ragged_max_active_values)
                                             .requireHostActiveValueCount()
                                       : uniform_values;
    const uint64_t rows = c.ragged() ? c.forward.ragged_batch_size : uniform_rows;
    if (active == 0) {
        zeroParameterGradients(run_stream);
        return;
    }
    if (mix_direct_backward) {
        const std::optional<Tensor> buffer = workspace.tensorFor(run_stream, "DirectConv1d mixing backward");
        mix_direct_backward->run(derivative_at.value(), grad_output, input, offsets.value(), filter, operands, c.input_gradient ? &dx : nullptr,
                                 c.filter_gradient ? &dw : nullptr, bias_grad.has_value() ? &dbias : nullptr,
                                 buffer.has_value() ? &buffer.value() : nullptr, active, c.forward.ragged_batch_size, run_stream);
        return;
    }
    if (mix_backward) {
        const std::optional<Tensor> buffer = workspace.tensorFor(run_stream, "DirectConv1d mixing backward");
        if (!buffer.has_value()) {
            throw std::runtime_error("DirectConv1d mixing backward has no scratch.");
        }
        mix_backward->run(derivative_at.value(), grad_output, input, offsets.value(), filter, operands, c.input_gradient ? &dx : nullptr,
                          c.filter_gradient ? &dw : nullptr, bias_grad.has_value() ? &dbias : nullptr, buffer.value(), active,
                          c.forward.ragged_batch_size, run_stream);
        return;
    }
    const uint64_t scratch_elements = ragged_unfold    ? ragged_unfold->scratchElements(active)
                                      : dense_backward ? dense_backward->scratchElements(rows)
                                                       : ragged_backward->scratchElements(active);
    Tensor scratch;
    if (scratch_elements > 0) {
        const std::optional<Tensor> buffer = workspace.tensorFor(run_stream, "DirectConv1d backward");
        if (!buffer.has_value() || buffer->getArraySizeInBytes() < scratch_elements * sizeof(float)) {
            throw std::runtime_error("DirectConv1d backward scratch is smaller than the launch needs.");
        }
        scratch = Tensor::startOfAllocation(buffer.value(), TensorDescriptor(DataType::FP32, {scratch_elements}));
    }
    if (ragged_unfold) {
        ragged_unfold->run(input, grad_output, offsets.value(), operands, dx, dbias, scratch, active, c.forward.ragged_batch_size,
                           run_stream);
    } else if (dense_backward) {
        dense_backward->run(input, grad_output, filter, operands, dx, dw, dbias, scratch, rows, run_stream);
    } else {
        ragged_backward->run(input, grad_output, c.ragged() ? offsets.value() : uniform_offsets.value(), filter, operands, dx, dw, dbias,
                             scratch, active, rows, run_stream);
    }
}

std::optional<uint64_t> StampedDirectConv1dBackward::publishedActiveValues(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_stage->ragged() || !offsets.has_value()) {
            return std::nullopt;
        }
        if (valid_example_count == 0 || valid_example_count >= compiled_stage->forward.ragged_batch_size) {
            return RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(offsets.value());
        }
        return RowPartitionRuntime::getPublishedHostOffsetIfAvailable(offsets.value(), valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedDirectConv1dBackward::runtimeLogicalFlopCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active = publishedActiveValues(valid_example_count);
        if (!active.has_value()) {
            return std::nullopt;
        }
        const std::vector<uint64_t> filter_dims = compiled_stage->forward.fold ? std::vector<uint64_t>{} : filter.getDimensions();
        const uint64_t per_value =
            checkedProduct(compiled_stage->forward.output_channels, compiled_stage->flopsPerOutputElement(filter_dims), "FLOPs");
        return checkedProduct(active.value(), per_value, "FLOPs");
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedDirectConv1dBackward::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active = publishedActiveValues(valid_example_count);
        if (!active.has_value()) {
            return std::nullopt;
        }
        const CompiledDirectConv1dBackward& c = *compiled_stage;
        const uint64_t in_bytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(c.forward.input_dtype));
        const uint64_t out_bytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(c.forward.output_dtype));
        if (c.forward.fold) {
            // dY read, y or z where the epilogue has a derivative, the planes' gradient written.
            const uint64_t value_bytes = c.forward.output_channels * out_bytes * (c.forward.epilogue.derivative.empty() ? 1 : 2) +
                                         (c.input_gradient ? c.forward.input_channels * in_bytes : 0);
            uint64_t bytes = checkedProduct(active.value(), value_bytes, "bytes");
            if (bias_grad.has_value()) bytes += bias_grad->getArraySizeInBytes();
            return bytes;
        }
        if (c.forward.mix) {
            // dY read, and what the derivative is taken at where the epilogue has one; x read for dW; dX written; the
            // filter read for dX.
            const uint64_t value_bytes = mix_input_channels * in_bytes * ((c.filter_gradient ? 1 : 0) + (c.input_gradient ? 1 : 0)) +
                                         c.forward.output_channels * out_bytes * (c.forward.epilogue.derivative.empty() ? 1 : 2);
            uint64_t bytes = checkedProduct(active.value(), value_bytes, "bytes");
            if (c.input_gradient) bytes += filter.getArraySizeInBytes();
            if (bias.has_value()) bytes += bias->getArraySizeInBytes();
            if (filter_grad.has_value()) bytes += filter_grad->getArraySizeInBytes();
            if (bias_grad.has_value()) bytes += bias_grad->getArraySizeInBytes();
            return bytes;
        }
        // x and dY read, dX written.
        const uint64_t input_channels = c.forward.input_channels;
        const uint64_t value_bytes = input_channels * in_bytes * (c.input_gradient ? 2 : 1) + c.forward.output_channels * out_bytes;
        uint64_t bytes = checkedProduct(active.value(), value_bytes, "bytes");
        bytes += filter.getArraySizeInBytes();
        if (bias.has_value()) bytes += bias->getArraySizeInBytes();
        if (filter_grad.has_value()) bytes += filter_grad->getArraySizeInBytes();
        if (bias_grad.has_value()) bytes += bias_grad->getArraySizeInBytes();
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

// The payloads' answers to the plan (output dtype and dims, FLOPs, logical bytes, arity, parameter fans) and their
// StampContext stamp functions.

// A direct Conv1D stage's filter and bias, with a convolution's fans (as addConvolutionParameterFanOverrides gives a
// cuDNN convolution's): filter [C_out, C_in / groups, R] has fan_in (C_in / groups) * R and fan_out (C_out / groups) *
// R. A fold has no filter: its convolution's filter is the rhs [C_in, R * C_out] of the GEMM that made its planes, to
// which that GEMM alone would give a dense layer's fans (C_in, R * C_out); a convolution's are C_in * R and C_out * R.
// The bias gets what a bias added by a fused kernel gets: fan_in 1 and the output elements per example over its own.
static void addDirectConv1dParameterFanOverrides(const CompiledExecutionStage& stage,
                                                 const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                 const std::unordered_map<uint32_t, std::string>& root_input_name_by_slot,
                                                 const std::unordered_set<std::string>& parameter_names,
                                                 const std::unordered_map<uint32_t, FoldPlanesGemm>& gemm_by_output_value,
                                                 FusedEquation::ParameterFanOverrideMap& result) {
    if (stage.kind != CompiledExecutionStage::Kind::DirectConv1d || !stage.direct_conv1d) {
        return;
    }
    const CompiledDirectConv1d& conv = *stage.direct_conv1d;
    const size_t filter_inputs = conv.fold ? 0u : 1u;
    const size_t expected_inputs = 1u + filter_inputs + (conv.hasBiasTensor() ? 1u : 0u) + (conv.ragged() ? 1u : 0u);
    if (stage_input_dims.size() != expected_inputs || stage.input_value_ids.size() != expected_inputs) {
        throw std::runtime_error("Direct Conv1D parameter fan override inference stage input count mismatch.");
    }
    auto maybe_add = [&](uint32_t value_id, uint64_t fan_in, uint64_t fan_out) {
        auto name_it = root_input_name_by_slot.find(value_id);
        if (name_it == root_input_name_by_slot.end() || !parameter_names.contains(name_it->second)) {
            return;
        }
        mergeParameterFanOverride(result,
                                  ParameterFanOverride{
                                      .input_name = name_it->second,
                                      .fan_in = std::max<uint64_t>(1, fan_in),
                                      .fan_out = std::max<uint64_t>(1, fan_out),
                                  });
    };

    const uint64_t taps = std::max<uint64_t>(1, conv.kernel_width);
    std::vector<uint64_t> filter_dims;
    if (conv.fold) {
        const auto gemm_it = gemm_by_output_value.find(stage.input_value_ids[0]);
        // With groups the GEMM is by column group: its filter [C_in, R * C_out / groups] has a group's fans.
        const uint64_t groups = std::max<uint64_t>(1, conv.groups);
        if (gemm_it != gemm_by_output_value.end() && gemm_it->second.tap_columns * groups == taps * conv.output_channels) {
            maybe_add(gemm_it->second.filter_value_id, gemm_it->second.input_channels / groups * taps, conv.output_channels / groups * taps);
        }
    } else if (conv.mix) {
        // The filter in the GEMM's layout, [C_in, R * C_out / groups], with a convolution's fans.
        filter_dims = stage_input_dims[1];
        if (filter_dims.size() != 2 || conv.groups == 0) {
            throw std::runtime_error("Direct Conv1D parameter fan override inference expects a mixing stage's rank-2 filter.");
        }
        maybe_add(stage.input_value_ids[1], filter_dims[0] / conv.groups * taps, conv.output_channels / conv.groups * taps);
    } else {
        filter_dims = stage_input_dims[1];
        if (filter_dims.size() != 3 || conv.groups == 0) {
            throw std::runtime_error("Direct Conv1D parameter fan override inference expects a rank-3 filter.");
        }
        // [C_out, C_in / groups, R] (ragged) or [C, R, 1] (dense, channels last): R * C_in / groups in, R * C_out / groups out.
        maybe_add(stage.input_value_ids[1], filter_dims[1] * filter_dims[2], (filter_dims[0] / conv.groups) * taps);
    }
    if (conv.hasBiasTensor()) {
        const size_t bias_input = 1u + filter_inputs;
        const uint64_t bias_numel = numelFromDims(stage_input_dims[bias_input]);
        const uint64_t output_numel_per_example = computeNumelPerExample(conv.outputDims(stage_input_dims[0], filter_dims));
        maybe_add(stage.input_value_ids[bias_input], 1, bias_numel == 0 ? 1 : output_numel_per_example / bias_numel);
    }
}

DataType CompiledDirectConv1d::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

DataType CompiledDirectConv1dBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    if (stage.outputs.at(output_idx).local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("CompiledExecutionStage::outputDType missing direct Conv1D backward route.");
    }
    return outputDTypeFor(stage.expr.nodes.at(stage.outputs.at(output_idx).local_node_idx).op);
}

uint64_t CompiledDirectConv1d::stageFlops(const CompiledExecutionStage& stage,
                                          const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    // Full capacity; a ragged stage reports its active values' FLOPs at run time.
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("DirectConv1d stage missing payload/input dims while computing FLOPs.");
    }
    const std::vector<uint64_t> output_dims = outputDims(stage_input_dims[0], stage_input_dims[1]);
    return checkedMulU64(numelFromDims(output_dims),
                         flopsPerOutputElement(stage_input_dims[1]),
                         "computeDirectConv1dStageFlops");
}

uint64_t CompiledDirectConv1dBackward::stageFlops(const CompiledExecutionStage& stage,
                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    // Full capacity; a ragged stage reports its active values' FLOPs at run time.
    if (stage_input_dims.size() < 3) {
        throw std::runtime_error("DirectConv1dBackward stage missing payload/input dims while computing FLOPs.");
    }
    return checkedMulU64(numelFromDims(stage_input_dims.at(gradOutputInput())),
                         flopsPerOutputElement(filterDimsFrom(stage_input_dims)),
                         "computeDirectConv1dBackwardStageFlops");
}

uint64_t CompiledDirectConv1d::stageLogicalBytes(StageLogicalByteTally& tally) const {
    if (ragged()) {
        // Runtime-active extent is supplied by the stamped stage's accounting.
        return 0;
    }
    // x + filter (+ bias) -> y.
    tally.addInput(0);
    tally.addInput(1);
    if (hasBiasTensor()) {
        tally.addInput(2);
    }
    tally.addAllOutputs();
    return tally.total;
}

uint64_t CompiledDirectConv1dBackward::stageLogicalBytes(StageLogicalByteTally& tally) const {
    if (ragged()) {
        // Runtime-active extent is supplied by the stamped stage's accounting.
        return 0;
    }
    // x, filter, dY (and the bias) -> the gradients asked for.
    for (size_t input_idx = 0; input_idx < 3u + (forward.hasBiasTensor() ? 1u : 0u); ++input_idx) {
        tally.addInput(input_idx);
    }
    tally.addAllOutputs();
    return tally.total;
}

std::vector<uint64_t> CompiledDirectConv1d::stageOutputDims(const CompiledExecutionStage& stage,
                                                            size_t output_idx,
                                                            const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("resolveOutputDimsForStageOutput DirectConv1d stage missing payload or inputs.");
    }
    return outputDims(stage_input_dims[0], stage_input_dims[1]);
}

std::vector<uint64_t> CompiledDirectConv1dBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                    size_t output_idx,
                                                                    const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput DirectConv1dBackward route missing.");
    }
    return outputDimsFor(stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op, stage_input_dims);
}

// CompiledStagePayload::checkStageArity: the input and output counts each kind's compiled stage must have.

void CompiledDirectConv1d::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() < 2 || stage.outputs.size() != 1) {
        throw std::runtime_error("DirectConv1d stage expected input, filter and one output.");
    }
}

void CompiledDirectConv1dBackward::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.outputs.empty()) {
        throw std::runtime_error("DirectConv1dBackward stage expected its inputs and at least one output.");
    }
}

void FusedEquation::StampContext::stampDirectConv1dStage(const CompiledExecutionStage& stage,
                                                         std::vector<RuntimeInputValue>& stageInputs,
                                                         std::vector<uint32_t>& dependency_stage_indices,
                                                         uint64_t stage_flops,
                                                         uint64_t logical_stage_bytes) {
    if (!stage.direct_conv1d) {
        throw std::runtime_error("DirectConv1d stage missing compiled payload.");
    }
    const CompiledDirectConv1d& conv = *stage.direct_conv1d;
    // A fold has no filter input: its bias, when a tensor, is local input 1.
    const size_t filterInputs = conv.fold ? 0u : 1u;
    const size_t expectedInputs = 1u + filterInputs + (conv.hasBiasTensor() ? 1u : 0u) + (conv.ragged() ? 1u : 0u);
    if (stageInputs.size() != expectedInputs || stage.outputs.size() != 1) {
        throw std::runtime_error("DirectConv1d stage input count does not match its compiled binding.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor filterTensor = conv.fold ? Tensor() : runtimeInputTensor(stageInputs[1]);
    std::optional<Tensor> biasTensor;
    if (conv.hasBiasTensor()) {
        biasTensor = runtimeInputTensor(stageInputs[1 + filterInputs]);
    }
    std::optional<Tensor> rowPartitionOffsets;
    if (conv.ragged()) {
        if (conv.ragged_offsets_input_slot >= stageInputs.size()) {
            throw std::runtime_error("DirectConv1d row-partition runtime input slot is out of range.");
        }
        rowPartitionOffsets = runtimeInputTensor(stageInputs[conv.ragged_offsets_input_slot]);
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims =
        conv.outputDims(inputTensor.getDimensions(), conv.fold ? std::vector<uint64_t>{} : filterTensor.getDimensions());
    std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor = preallocated.has_value()
                              ? preallocated.value()
                              : Tensor(inputTensor.getPlacement(), TensorDescriptor(conv.output_dtype, output_dims));
    std::shared_ptr<StampedDirectConv1d> stampedConv = std::make_shared<StampedDirectConv1d>(
        stage.direct_conv1d, inputTensor, filterTensor, biasTensor, rowPartitionOffsets, outputTensor, stream);
    if (conv.keep_preactivation) {
        // The fold's pre-activation, retained for its backward: the stage's own tensor, which the plan
        // hands out for the node the forward was compiled to keep it for.
        const std::optional<Tensor> preactivationTensor = stampedConv->getPreactivationTensor();
        const bool requested =
            std::find(equation.retained_forward_preactivation_node_indices.begin(),
                      equation.retained_forward_preactivation_node_indices.end(),
                      conv.preactivation_node) != equation.retained_forward_preactivation_node_indices.end();
        if (!preactivationTensor.has_value() || !requested) {
            throw std::runtime_error(
                "A direct Conv1D fold keeps its pre-activation for a node this forward was not asked to retain it for.");
        }
        auto [existing_it, inserted] =
            retained_forward_preactivation_values.emplace(conv.preactivation_node, preactivationTensor.value());
        if (!inserted && !(existing_it->second == preactivationTensor.value())) {
            throw std::runtime_error("One retained direct Conv1D fold pre-activation resolved to multiple physical tensors.");
        }
    }
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedConv, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledDirectConv1d::stampStage(StageStampRequest& request) const {
    request.context.stampDirectConv1dStage(request.stage,
                                           request.stage_inputs,
                                           request.dependency_stage_indices,
                                           request.stage_flops,
                                           request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampDirectConv1dBackwardStage(const CompiledExecutionStage& stage,
                                                                 std::vector<RuntimeInputValue>& stageInputs,
                                                                 std::vector<uint32_t>& dependency_stage_indices,
                                                                 uint64_t stage_flops,
                                                                 uint64_t logical_stage_bytes) {
    if (!stage.direct_conv1d_backward) {
        throw std::runtime_error("DirectConv1dBackward stage missing compiled payload.");
    }
    const CompiledDirectConv1dBackward& conv = *stage.direct_conv1d_backward;
    if (stageInputs.size() != conv.stageInputCount() || stage.outputs.empty() || stage.outputs.size() > 3) {
        throw std::runtime_error("DirectConv1dBackward stage input or output count does not match its compiled binding.");
    }
    // A fold's routes have no filter input: y, dY, the bias. A mixing stage has x where it holds dW and the
    // filter where it holds dX, in that order.
    const bool fold = conv.forward.fold;
    const size_t gradOutputInput = conv.gradOutputInput();
    const bool hasInput = !conv.forward.mix || conv.forward.mix_has_input;
    const bool hasFilter = !fold && (!conv.forward.mix || conv.forward.mix_has_filter);
    Tensor inputTensor = hasInput ? runtimeInputTensor(stageInputs[0]) : Tensor();
    Tensor filterTensor = hasFilter ? runtimeInputTensor(stageInputs[hasInput ? 1 : 0]) : Tensor();
    Tensor gradOutputTensor = runtimeInputTensor(stageInputs[gradOutputInput]);
    std::optional<Tensor> biasTensor;
    if (conv.forward.hasBiasTensor()) {
        biasTensor = runtimeInputTensor(stageInputs[gradOutputInput + 1]);
    }
    std::optional<Tensor> rowPartitionOffsets;
    if (conv.ragged()) {
        if (conv.forward.ragged_offsets_input_slot >= stageInputs.size()) {
            throw std::runtime_error("DirectConv1dBackward row-partition runtime input slot is out of range.");
        }
        rowPartitionOffsets = runtimeInputTensor(stageInputs[conv.forward.ragged_offsets_input_slot]);
    }
    std::array<std::optional<Tensor>, 3> gradients;  // dX, dW, dBias
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        const CompiledStageOutput& output = stage.outputs[i];
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw std::runtime_error("DirectConv1dBackward output route index out of range.");
        }
        const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
        const size_t slot = route == ExprOp::DIRECT_CONV1D_BACKWARD_X        ? 0u
                            : route == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ? 1u
                            : route == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS   ? 2u
                                                                             : 3u;
        if (slot == 3u || gradients[slot].has_value()) {
            throw std::runtime_error("DirectConv1dBackward stage contains a duplicate or invalid output route.");
        }
        const std::vector<uint64_t> dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
        std::optional<Tensor> preallocated = preallocatedForStageOutput(output, dims);
        // A fold's plane gradient between the unfold and the GEMMs that read it: the unfold writes its
        // active values, and those GEMMs take packed rows with their tails sanitized.
        if (!preallocated.has_value() && fold && slot == 0u && readByPackedRowMatmulsAlone(output.value_id)) {
            preallocated = planTemporaryForStageOutput(output, conv.outputDTypeFor(route), dims, gradOutputTensor.getPlacement());
        }
        gradients[slot] = preallocated.has_value()
                              ? preallocated.value()
                              : Tensor(gradOutputTensor.getPlacement(), TensorDescriptor(conv.outputDTypeFor(route), dims));
    }
    std::shared_ptr<StampedDirectConv1dBackward> stampedBackward =
        std::make_shared<StampedDirectConv1dBackward>(stage.direct_conv1d_backward,
                                                      inputTensor,
                                                      filterTensor,
                                                      gradOutputTensor,
                                                      biasTensor,
                                                      rowPartitionOffsets,
                                                      gradients[0],
                                                      gradients[1],
                                                      gradients[2],
                                                      stream,
                                                      // A mixing stage's: what its derivative is taken at.
                                                      conv.forward.mix
                                                          ? std::optional<Tensor>(runtimeInputTensor(
                                                                stageInputs.at(conv.mix_derivative_input_slot)))
                                                          : std::nullopt);
    for (const CompiledStageOutput& output : stage.outputs) {
        const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
        const size_t slot = route == ExprOp::DIRECT_CONV1D_BACKWARD_X ? 0u : route == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ? 1u : 2u;
        values[output.value_id] = gradients[slot].value();
        producer_stage_by_value_id[output.value_id] = static_cast<uint32_t>(stampedStages.size());
    }
    stampedStages.emplace_back(stampedBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledDirectConv1dBackward::stampStage(StageStampRequest& request) const {
    request.context.stampDirectConv1dBackwardStage(request.stage,
                                                   request.stage_inputs,
                                                   request.dependency_stage_indices,
                                                   request.stage_flops,
                                                   request.logical_stage_bytes);
}

void CompiledDirectConv1d::addStageParameterFans(StageParameterFanContext& context) const {
    addDirectConv1dParameterFanOverrides(context.stage,
                                         context.stage_input_dims,
                                         context.root_input_name_by_slot,
                                         context.parameter_names,
                                         context.gemm_by_output_value,
                                         context.result);
}

}  // namespace ThorImplementation

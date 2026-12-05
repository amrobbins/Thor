#include "Utilities/Expression/DirectConv1dStage.h"

#include <limits>
#include <stdexcept>
#include <utility>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"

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

DirectConv1d::DenseForwardSpec denseForwardSpec(const CompiledDirectConv1d& c,
                                                const std::vector<uint64_t>& input_dims,
                                                const std::vector<uint64_t>& filter_dims,
                                                const std::vector<uint64_t>& output_dims) {
    DirectConv1d::DenseForwardSpec spec;
    spec.input_dtype = c.input_dtype;
    spec.filter_dtype = c.filter_dtype;
    spec.output_dtype = c.output_dtype;
    spec.channels = filter_dims[0];
    spec.channels_per_group = filter_dims[1];
    spec.outputs_per_group = filter_dims[0] / c.groups;
    spec.input_width = input_dims[2];
    spec.output_width = output_dims[2];
    spec.kernel_width = static_cast<uint32_t>(c.kernel_width);
    spec.stride = static_cast<uint32_t>(c.spatial.stride);
    spec.dilation = static_cast<uint32_t>(c.spatial.dilation);
    spec.pre_padding = static_cast<uint32_t>(c.spatial.pre_padding);
    spec.epilogue = c.epilogue;
    return spec;
}

}  // namespace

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
    if (filter_dims.size() != 3 || filter_dims[2] != kernel_width || groups == 0 || filter_dims[0] == 0 ||
        filter_dims[0] % groups != 0) {
        throw std::runtime_error("Direct Conv1D filter must be [C_out, C_in / groups, kernel_width] with C_out divisible by groups.");
    }
    const uint64_t output_channels = filter_dims[0];
    const uint64_t input_channels = checkedProduct(filter_dims[1], groups, "input channels");
    const bool ragged = node.ragged_runtime_max_active_values != 0;
    if (ragged) {
        if (input_dims != std::vector<uint64_t>{node.ragged_runtime_max_active_values, node.ragged_conv1d_input_channels} ||
            input_channels != node.ragged_conv1d_input_channels || output_channels != node.ragged_conv1d_output_channels) {
            throw std::runtime_error("Ragged direct Conv1D values [A, C_in] or filter do not match the node's metadata.");
        }
        return {node.ragged_runtime_max_active_values, output_channels};
    }
    if (input_dims.size() != 3 || input_dims[1] != input_channels) {
        throw std::runtime_error("Dense direct Conv1D input must be [N, C_in, W] with C_in = groups * the filter's dimension 1.");
    }
    if ((node.ragged_conv1d_input_channels != 0 && node.ragged_conv1d_input_channels != input_channels) ||
        (node.ragged_conv1d_output_channels != 0 && node.ragged_conv1d_output_channels != output_channels)) {
        throw std::runtime_error("Dense direct Conv1D operands do not match the node's channel counts.");
    }
    const uint64_t output_width = node.ragged_conv_spatial_1d.outputWidth(input_dims[2], kernel_width);
    return {input_dims[0], output_channels, output_width};
}

std::vector<uint64_t> CompiledDirectConv1d::outputDims(const std::vector<uint64_t>& input_dims,
                                                       const std::vector<uint64_t>& filter_dims) const {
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
    if (filter_dims.size() != 3) {
        throw std::runtime_error("Direct Conv1D filter must be rank 3.");
    }
    return checkedProduct(2, checkedProduct(filter_dims[1], filter_dims[2], "FLOPs"), "FLOPs");
}

namespace {

// node: a DIRECT_CONV1D whose lhs, rhs and aux (the bias) are nodes of expr, and whose output dtype is set.
std::shared_ptr<CompiledDirectConv1d> compileDirectConv1dNode(const PhysicalExpression& expr, const ExprNode& node) {
    const ExprNode& input = stageInput(expr, node.lhs, "input");
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Direct Conv1D stage is missing its output dtype.");
    }

    auto compiled = std::make_shared<CompiledDirectConv1d>();
    compiled->fold = node.direct_conv1d_fold;
    compiled->input_dtype = input.input_tensor_dtype.value();
    if (compiled->fold) {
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
    if (compiled->kernel_width == 0 || compiled->kernel_width > DirectConv1d::kMaxKernelWidth || compiled->groups == 0) {
        throw std::runtime_error("Direct Conv1D kernel width must be 1 ... " + std::to_string(DirectConv1d::kMaxKernelWidth) +
                                 " and groups positive.");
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
        } else if (compiled->input_channels == 0 || compiled->input_channels != compiled->output_channels ||
                   compiled->groups != compiled->input_channels) {
            throw std::runtime_error("Ragged direct Conv1D covers depthwise convolutions (groups = input = output channels).");
        }
    } else if (node.ragged_runtime_max_active_values != 0) {
        throw std::runtime_error("Ragged direct Conv1D stage is missing its row-partition binding.");
    }
    if (compiled->fold && !compiled->ragged()) {
        throw std::runtime_error("A direct Conv1D fold is ragged.");
    }

    compiled->epilogue_json = node.direct_conv1d_epilogue;
    compiled->epilogue = directConv1dKernelEpilogue(compiled->epilogue_json, compiled->bias);
    if (node.op == ExprOp::DIRECT_CONV1D && node.direct_conv1d_fold_preactivation) {
        // Asked for by a forward compiled to retain it, for the node of the forward expression it names.
        if (!compiled->fold || node.direct_conv1d_fold_preactivation_node == UINT32_MAX) {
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
    return compileDirectConv1dNode(expr, expr.nodes[expr.output_node]);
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

    if (c.fold) {
        // The fold's kernel: gather taps, whole packets.
        if (c.keep_preactivation) {
            preactivation = Tensor(this->output.getPlacement(), TensorDescriptor(c.output_dtype, output_dims));
        }
        ragged_forward = std::make_shared<RaggedDirectConv1dForward>(raggedForwardSpec(c), device);
    } else if (c.ragged()) {
        DirectConv1d::RaggedForwardSpec spec = raggedForwardSpec(c);
        spec.taps = DirectConv1d::preferredTaps(spec);
        spec.values_per_step = spec.taps == DirectConv1d::Taps::WINDOW ? DirectConv1d::preferredValuesPerStep(spec) : 1;
        ragged_forward = std::make_shared<RaggedDirectConv1dForward>(spec, device);
    } else {
        dense_forward =
            std::make_shared<DenseDirectConv1dForward>(denseForwardSpec(c, this->input.getDimensions(), filter_dims, output_dims), device);
    }
}

const std::string& StampedDirectConv1d::kernelSource() const {
    return ragged_forward ? ragged_forward->source() : dense_forward->source();
}

void StampedDirectConv1d::runOn(Stream& run_stream) const {
    const std::vector<Tensor> operands = bias.has_value() ? std::vector<Tensor>{bias.value()} : std::vector<Tensor>{};
    Tensor y = output;
    if (ragged_forward) {
        const CompiledDirectConv1d& c = *compiled_stage;
        const RowPartitionRuntime partition =
            RowPartitionRuntime::fromHostStateCarrier(offsets.value(), c.ragged_batch_size, c.ragged_max_active_values);
        const uint64_t active_values = partition.requireHostActiveValueCount();
        if (preactivation.has_value()) {
            Tensor z = preactivation.value();
            ragged_forward->runKeeping(input, offsets.value(), operands, y, z, active_values, c.ragged_batch_size, run_stream);
            return;
        }
        ragged_forward->run(input, offsets.value(), filter, operands, y, active_values, c.ragged_batch_size, run_stream);
        return;
    }
    dense_forward->run(input, filter, operands, y, input.getDimensions()[0], run_stream);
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
        // The output, and a kept pre-activation, which is one more store of the same size.
        const uint64_t value_bytes =
            c.input_channels * static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(c.input_dtype)) +
            c.output_channels * static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(c.output_dtype)) *
                (c.keep_preactivation ? 2u : 1u);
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
                                                         const Stream& stream)
    : compiled_stage(std::move(compiled)),
      input(std::move(input)),
      filter(std::move(filter)),
      grad_output(std::move(grad_output)),
      bias(std::move(bias)),
      offsets(std::move(offsets)),
      input_grad(std::move(input_grad)),
      filter_grad(std::move(filter_grad)),
      bias_grad(std::move(bias_grad)),
      stream(stream) {
    if (!compiled_stage) {
        throw std::runtime_error("StampedDirectConv1dBackward requires a compiled stage.");
    }
    const CompiledDirectConv1dBackward& c = *compiled_stage;
    const CompiledDirectConv1d& f = c.forward;
    if (f.fold) {
        stampUnfold();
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
    if (f.ragged()) {
        DirectConv1d::RaggedBackwardSpec spec;
        spec.forward = raggedForwardSpec(f);
        spec.input_gradient = c.input_gradient;
        spec.filter_gradient = c.filter_gradient || c.bias_gradient;
        spec.filter_gradient_dtype = c.filter_gradient_dtype;
        spec.bias_gradient_dtype = c.bias_gradient_dtype;
        spec.forward.taps = DirectConv1d::preferredTaps(spec);
        spec.forward.max_packet_elements = DirectConv1d::preferredMaxPacketElements(spec);
        spec.forward.values_per_step =
            spec.forward.taps == DirectConv1d::Taps::WINDOW ? DirectConv1d::preferredValuesPerStep(spec) : 1;
        ragged_backward = std::make_shared<RaggedDirectConv1dBackward>(spec, device);
        scratch_elements = ragged_backward->maxScratchElements();
    } else {
        DirectConv1d::DenseBackwardSpec spec;
        spec.forward = denseForwardSpec(f, input_dims, filter_dims, output_dims);
        spec.input_gradient = c.input_gradient;
        spec.filter_gradient = c.filter_gradient || c.bias_gradient;
        spec.filter_gradient_dtype = c.filter_gradient_dtype;
        spec.bias_gradient_dtype = c.bias_gradient_dtype;
        spec.neighbors = DirectConv1d::preferredNeighbors(spec);
        dense_backward = std::make_shared<DenseDirectConv1dBackward>(spec, device);
        scratch_elements = dense_backward->maxScratchElements();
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

const std::string& StampedDirectConv1dBackward::kernelSource() const {
    if (ragged_unfold) return ragged_unfold->source();
    return ragged_backward ? ragged_backward->source() : dense_backward->source();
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
    const uint64_t active = c.ragged() ? RowPartitionRuntime::fromHostStateCarrier(offsets.value(),
                                                                                    c.forward.ragged_batch_size,
                                                                                    c.forward.ragged_max_active_values)
                                             .requireHostActiveValueCount()
                                       : input.getDimensions()[0];
    if (active == 0) {
        zeroParameterGradients(run_stream);
        return;
    }
    const uint64_t scratch_elements = ragged_unfold     ? ragged_unfold->scratchElements(active)
                                      : ragged_backward ? ragged_backward->scratchElements(active)
                                                        : dense_backward->scratchElements(active);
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
    } else if (ragged_backward) {
        ragged_backward->run(input, grad_output, offsets.value(), filter, operands, dx, dw, dbias, scratch, active,
                             c.forward.ragged_batch_size, run_stream);
    } else {
        dense_backward->run(input, grad_output, filter, operands, dx, dw, dbias, scratch, active, run_stream);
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
        // x and dY read, dX written.
        const uint64_t value_bytes = c.forward.input_channels * in_bytes * (c.input_gradient ? 2 : 1) + c.forward.output_channels * out_bytes;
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

}  // namespace ThorImplementation

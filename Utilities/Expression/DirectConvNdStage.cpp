#include "Utilities/Expression/DirectConvNdStage.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageFusion.h"

namespace ThorImplementation {
namespace {

void requireValueDType(DataType dtype, const char* what) {
    if (dtype != DataType::FP16 && dtype != DataType::BF16 && dtype != DataType::FP32) {
        throw std::runtime_error(std::string("Direct convNd supports FP16, BF16 and FP32 ") + what + ", received " +
                                 TensorDescriptor::getElementTypeName(dtype) + ".");
    }
}

const ExprNode& stageInput(const PhysicalExpression& expr, uint32_t node_idx, const char* what) {
    if (node_idx >= expr.nodes.size() || expr.nodes[node_idx].op != ExprOp::INPUT || !expr.nodes[node_idx].input_tensor_dtype.has_value()) {
        throw std::runtime_error(std::string("Direct convNd stage ") + what + " must be a resolved local INPUT node.");
    }
    return expr.nodes[node_idx];
}

// One spatial axis of a convolution's geometry.
struct Axis {
    int32_t stride = 1, dilation = 1, pre_padding = 0, post_padding = 0;
};

// The geometry of the `rank` spatial axes, first axis first: at rank 3 depth, height and width; at rank 2 height and
// width, the depth entries being the defaults; at rank 1 the width, the depth's and the height's being the defaults.
std::vector<Axis> axesOf(const ConvolutionSpatial3d& spatial, size_t rank) {
    const Axis depth{spatial.stride_d, spatial.dilation_d, spatial.pre_padding_d, spatial.post_padding_d};
    const Axis height{spatial.stride_h, spatial.dilation_h, spatial.pre_padding_h, spatial.post_padding_h};
    const Axis width{spatial.stride_w, spatial.dilation_w, spatial.pre_padding_w, spatial.post_padding_w};
    if (rank == 3) return {depth, height, width};
    const auto unset = [](const Axis& axis) { return axis.stride == 1 && axis.dilation == 1 && axis.pre_padding == 0 && axis.post_padding == 0; };
    if (!unset(depth)) {
        throw std::runtime_error("Direct convNd of rank 1 or 2 has no depth stride, dilation or padding.");
    }
    if (rank == 2) return {height, width};
    if (!unset(height)) {
        throw std::runtime_error("Direct convNd of rank 1 has no height stride, dilation or padding.");
    }
    return {width};
}

// x [N, spatial..., C] and the filter [K, taps..., C / groups] of a convolution of rank 1, 2 or 3: the rank. The
// filter's last dim is a group's input channels and its first the output channels, a multiple of the groups
// (depthwise: [C, taps..., 1]).
size_t rankOf(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) {
    if (input_dims.size() < 3 || input_dims.size() > 5) {
        throw std::runtime_error("Direct convNd input must be [N, spatial..., C] of rank 1, 2 or 3 (3, 4 or 5 dims), received " +
                                 std::to_string(input_dims.size()) + " dims.");
    }
    const size_t rank = input_dims.size() - 2;
    if (filter_dims.size() != rank + 2) {
        throw std::runtime_error("Direct convNd filter must be [K, taps..., C / groups] of the input's rank.");
    }
    for (uint64_t dim : input_dims) {
        if (dim == 0) throw std::runtime_error("Direct convNd input dims must be positive.");
    }
    for (uint64_t dim : filter_dims) {
        if (dim == 0 || dim > std::numeric_limits<uint32_t>::max()) throw std::runtime_error("Direct convNd filter dims must be positive.");
    }
    if (input_dims.back() % filter_dims.back() != 0 || filter_dims.front() % (input_dims.back() / filter_dims.back()) != 0) {
        throw std::runtime_error("Direct convNd filter must be [K, taps..., C / groups]: its last dim divides the input's channels, and the groups its first.");
    }
    return rank;
}

// The groups of x [N, spatial..., C] under the filter [K, taps..., C / groups] (rankOf's).
uint64_t groupsOf(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) {
    (void)rankOf(input_dims, filter_dims);
    return input_dims.back() / filter_dims.back();
}

// The outputs of one axis; throws where the dilated filter is wider than the padded input.
uint64_t outputExtent(uint64_t input, uint64_t kernel, const Axis& axis) {
    if (axis.stride <= 0 || axis.dilation <= 0 || axis.pre_padding < 0 || axis.post_padding < 0) {
        throw std::runtime_error("Direct convNd covers positive strides and dilations and non-negative padding.");
    }
    const uint64_t reach = static_cast<uint64_t>(axis.dilation) * (kernel - 1);
    const uint64_t padded = input + static_cast<uint64_t>(axis.pre_padding) + static_cast<uint64_t>(axis.post_padding);
    if (padded < reach + 1) {
        throw std::runtime_error("Direct convNd: the dilated filter is wider than the padded input.");
    }
    return (padded - reach - 1) / static_cast<uint64_t>(axis.stride) + 1;
}

std::vector<uint64_t> outputDimsOf(const ConvolutionSpatial3d& spatial, const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) {
    const size_t rank = rankOf(input_dims, filter_dims);
    const std::vector<Axis> axes = axesOf(spatial, rank);
    std::vector<uint64_t> output_dims = {input_dims.front()};
    for (size_t axis = 0; axis < rank; ++axis) output_dims.push_back(outputExtent(input_dims[1 + axis], filter_dims[1 + axis], axes[axis]));
    output_dims.push_back(filter_dims.front());
    return output_dims;
}

}  // namespace

std::vector<uint64_t> inferDirectConvNdOutputDims(const ExprNode& node,
                                                  const std::vector<uint64_t>& input_dims,
                                                  const std::vector<uint64_t>& filter_dims) {
    if (!isDirectConvNdForwardOp(node.op)) {
        throw std::runtime_error("inferDirectConvNdOutputDims called on a node that is not a direct convNd.");
    }
    if (node.conv_groups != groupsOf(input_dims, filter_dims)) {
        throw std::runtime_error("Direct convNd groups are not its filter's: [K, taps..., C / groups].");
    }
    return outputDimsOf(node.conv_spatial_3d, input_dims, filter_dims);
}

std::vector<uint64_t> CompiledDirectConvNd::outputDims(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) const {
    return outputDimsOf(spatial, input_dims, filter_dims);
}

DirectConvNd::ForwardSpec CompiledDirectConvNd::forwardSpec(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) const {
    const std::vector<uint64_t> output_dims = outputDims(input_dims, filter_dims);
    const size_t rank = input_dims.size() - 2;
    const std::vector<Axis> axes = axesOf(spatial, rank);
    DirectConvNd::ForwardSpec spec;
    spec.input_dtype = input_dtype;
    spec.filter_dtype = filter_dtype;
    spec.output_dtype = output_dtype;
    // A thread is an output channel with its group's inputs (DirectConvNd::ForwardSpec); depthwise, one of each.
    spec.channels = filter_dims.front();
    spec.channels_per_group = static_cast<uint32_t>(filter_dims.back());
    spec.outputs_per_group = static_cast<uint32_t>(filter_dims.front() / groupsOf(input_dims, filter_dims));
    for (size_t axis = 0; axis < rank; ++axis) {
        spec.input_size.push_back(input_dims[1 + axis]);
        spec.output_size.push_back(output_dims[1 + axis]);
        spec.kernel.push_back(static_cast<uint32_t>(filter_dims[1 + axis]));
        spec.stride.push_back(static_cast<uint32_t>(axes[axis].stride));
        spec.dilation.push_back(static_cast<uint32_t>(axes[axis].dilation));
        spec.pre_padding.push_back(static_cast<uint32_t>(axes[axis].pre_padding));
    }
    if (rank == 1) {
        // A sequence is the kernels' rank 2 with a last axis of one position and one tap, the same elements: the
        // sequence is then the axis a thread walks, so a thread loads a position of its group once and keeps it for
        // every tap that reaches it (DirectConvNdSource.h: one output a step, the window the filter's reach).
        spec.input_size.push_back(1);
        spec.output_size.push_back(1);
        spec.kernel.push_back(1);
        spec.stride.push_back(1);
        spec.dilation.push_back(1);
        spec.pre_padding.push_back(0);
    }
    spec.epilogue = epilogue;
    return spec;
}

uint64_t CompiledDirectConvNd::flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const {
    // The filter's values an output channel has: its taps of every input channel of its group.
    uint64_t taps = 1;
    for (size_t axis = 1; axis < filter_dims.size(); ++axis) {
        if (filter_dims[axis] != 0 && taps > std::numeric_limits<uint64_t>::max() / filter_dims[axis]) {
            throw std::overflow_error("Direct convNd FLOPs overflow uint64_t.");
        }
        taps *= filter_dims[axis];
    }
    if (taps > std::numeric_limits<uint64_t>::max() / 2) throw std::overflow_error("Direct convNd FLOPs overflow uint64_t.");
    return 2 * taps;
}

namespace {

// The forward kernel's spec of a convolution with this epilogue. Throws where it is not one of these stages' (the
// dims, the groups, the dtypes, the geometry) and where no forward kernel holds its filter (a group of more than
// DirectConvNd::kMaxGroupChannels inputs among them).
DirectConvNd::ForwardSpec coveredForwardSpec(const std::vector<uint64_t>& input_dims,
                                             const std::vector<uint64_t>& filter_dims,
                                             const ConvolutionSpatial3d& spatial,
                                             uint64_t groups,
                                             DataType input_dtype,
                                             DataType filter_dtype,
                                             DataType output_dtype,
                                             const DirectConvNd::Epilogue& epilogue) {
    if (groups != groupsOf(input_dims, filter_dims)) {
        throw std::runtime_error("Direct convNd groups are not its filter's: [K, taps..., C / groups].");
    }
    CompiledDirectConvNd compiled;
    compiled.input_dtype = input_dtype;
    compiled.filter_dtype = filter_dtype;
    compiled.output_dtype = output_dtype;
    compiled.spatial = spatial;
    requireValueDType(input_dtype, "input");
    requireValueDType(filter_dtype, "filter");
    requireValueDType(output_dtype, "output");
    compiled.epilogue = epilogue;
    DirectConvNd::ForwardSpec spec = compiled.forwardSpec(input_dims, filter_dims);
    // A layout exists for every kernel of it: the window kernel, or window kernels of the filter's parts.
    for (const DirectConvNd::ForwardSpec& part : DirectConvNd::forwardParts(spec)) (void)DirectConvNd::forwardLayout(part);
    return spec;
}

// The gradient kernel's spec for a backward stage's routes on these operand dims. dZ is stored where dX reads it, and
// where the gradient is several walks (DirectConvNd::gradientParts), whose kernels of the sums read the first's dZ.
// Where the stored value the stage has is the forward's kept sums, what its kernels take there is the epilogue's own
// derivative (DirectConvNd::derivativeAtTheKeptSums).
DirectConvNd::GradientSpec gradientSpecOf(const CompiledDirectConvNdBackward& c,
                                          const std::vector<uint64_t>& input_dims,
                                          const std::vector<uint64_t>& filter_dims) {
    DirectConvNd::GradientSpec spec;
    spec.forward = c.forward.forwardSpec(input_dims, filter_dims);
    if (c.at_kept_sums) spec.forward.epilogue = DirectConvNd::derivativeAtTheKeptSums(spec.forward.epilogue);
    spec.filter_gradient = c.filter_gradient || c.bias_gradient;
    spec.filter_gradient_dtype = c.filter_gradient_dtype;
    spec.bias_gradient_dtype = c.bias_gradient_dtype;
    spec.store_dz = c.hasDerivative() && c.input_gradient;
    spec.derivative_from_result = c.reads_result;
    if (c.hasDerivative() && spec.filter_gradient && !spec.store_dz) {
        try {
            (void)DirectConvNd::gradientParts(spec);
        } catch (const std::invalid_argument&) {
            spec.store_dz = true;
        }
    }
    return spec;
}

constexpr uint64_t kTensorAlignmentBytes = 256;
constexpr uint64_t kTensorEndPaddingBytes = 128;

}  // namespace

bool directConvNdForwardCovers(const std::vector<uint64_t>& input_dims,
                               const std::vector<uint64_t>& filter_dims,
                               const ConvolutionSpatial3d& spatial,
                               uint64_t groups,
                               DataType input_dtype,
                               DataType filter_dtype,
                               DataType output_dtype) {
    try {
        (void)coveredForwardSpec(input_dims, filter_dims, spatial, groups, input_dtype, filter_dtype, output_dtype,
                                 DirectConvNd::Epilogue::none());
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool directConvNdBackwardCovers(const std::vector<uint64_t>& input_dims,
                                const std::vector<uint64_t>& filter_dims,
                                const ConvolutionSpatial3d& spatial,
                                uint64_t groups,
                                DataType input_dtype,
                                DataType filter_dtype,
                                DataType output_dtype,
                                const DirectConvNd::Epilogue& epilogue,
                                bool input_gradient) {
    try {
        DirectConvNd::GradientSpec gradient;
        gradient.forward = coveredForwardSpec(input_dims, filter_dims, spatial, groups, input_dtype, filter_dtype, output_dtype, epilogue);
        gradient.store_dz = !epilogue.derivative.empty();
        gradient.filter_gradient = true;
        (void)DirectConvNd::gradientParts(gradient);  // the most a stage of the parameters' gradients asks for (gradientSpecOf)
        if (!input_gradient) return true;
        for (const DirectConvNd::ForwardSpec& dx : DirectConvNd::inputGradientSpecs(gradient.forward)) {
            for (const DirectConvNd::ForwardSpec& part : DirectConvNd::forwardParts(dx)) (void)DirectConvNd::forwardLayout(part);
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

namespace {

// Whether the backward of forward_conv for the routes asked for takes its epilogue's derivative at a value its forward
// stored, by the kernels' rule: the forward's result, or with kept_sums the sums it kept.
bool backwardReadsStored(const ExprNode& forward_conv,
                         const std::vector<uint64_t>& input_dims,
                         const std::vector<uint64_t>& filter_dims,
                         DataType input_dtype,
                         DataType filter_dtype,
                         const DirectConv1dBias& bias,
                         bool input_gradient,
                         bool filter_gradient,
                         bool bias_gradient,
                         bool kept_sums) {
    if (!isDirectConvNdForwardOp(forward_conv.op) || !forward_conv.output_dtype.has_value()) return false;
    try {
        // The backward stage's compiled routes as compileDirectConvNdBackwardStage makes them, without the stored value.
        CompiledDirectConvNdBackward c;
        c.forward.input_dtype = input_dtype;
        c.forward.filter_dtype = filter_dtype;
        c.forward.output_dtype = forward_conv.output_dtype.value();
        c.forward.bias = bias;
        c.forward.spatial = forward_conv.conv_spatial_3d;
        c.forward.epilogue_json = forward_conv.direct_conv1d_epilogue;
        c.forward.epilogue = directConv1dKernelEpilogue(c.forward.epilogue_json, c.forward.bias);
        c.input_gradient = input_gradient;
        c.filter_gradient = filter_gradient;
        c.filter_gradient_dtype = filter_dtype;
        c.bias_gradient = bias_gradient && c.forward.hasBiasTensor();
        if (c.bias_gradient) c.bias_gradient_dtype = std::get<DataType>(bias);
        if (!c.bias_gradient) c.forward.epilogue.bias_operand = -1;
        if (kept_sums) {
            // Where the result gives the derivative it is what is read: nothing more is stored for that. The sums are
            // kept by the convolution's own stage, in the output's dtype, and read where that keeps Z's precision.
            if (c.forward.epilogue.derivative.empty() || !c.forward.epilogue.result_derivative.empty()) return false;
            if (forward_conv.beta_node != UINT32_MAX) return false;
            if (!DirectConvNd::keptSumsAreRead(c.forward.output_dtype, input_dtype, filter_dtype)) return false;
            c.at_kept_sums = true;
        }
        if (!DirectConvNd::derivativeFromResultByRule(gradientSpecOf(c, input_dims, filter_dims))) return false;
        // And the kernels the stage then builds are ones there are: else the pre-activation's, which the layers'
        // coverage is of (directConvNdBackwardCovers).
        c.reads_result = true;
        (void)DirectConvNd::gradientParts(gradientSpecOf(c, input_dims, filter_dims));
        if (kept_sums) {
            // The forward's kernels with the sums kept: the ones it has, and a store.
            DirectConvNd::ForwardSpec keeping = c.forward.forwardSpec(input_dims, filter_dims);
            keeping.epilogue = directConv1dKernelEpilogue(c.forward.epilogue_json, c.forward.bias);
            keeping.kept_sums = c.forward.output_dtype;
            for (const DirectConvNd::ForwardSpec& part : DirectConvNd::forwardParts(keeping)) (void)DirectConvNd::forwardLayout(part);
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

bool directConvNdBackwardReadsResult(const ExprNode& forward_conv,
                                     const std::vector<uint64_t>& input_dims,
                                     const std::vector<uint64_t>& filter_dims,
                                     DataType input_dtype,
                                     DataType filter_dtype,
                                     const DirectConv1dBias& bias,
                                     bool input_gradient,
                                     bool filter_gradient,
                                     bool bias_gradient) {
    return backwardReadsStored(forward_conv, input_dims, filter_dims, input_dtype, filter_dtype, bias, input_gradient, filter_gradient, bias_gradient,
                               /*kept_sums=*/false);
}

bool directConvNdBackwardReadsKeptSums(const ExprNode& forward_conv,
                                       const std::vector<uint64_t>& input_dims,
                                       const std::vector<uint64_t>& filter_dims,
                                       DataType input_dtype,
                                       DataType filter_dtype,
                                       const DirectConv1dBias& bias,
                                       bool input_gradient,
                                       bool filter_gradient,
                                       bool bias_gradient) {
    return backwardReadsStored(forward_conv, input_dims, filter_dims, input_dtype, filter_dtype, bias, input_gradient, filter_gradient, bias_gradient,
                               /*kept_sums=*/true);
}

namespace {

// node: a DIRECT_CONVND of expr's local nodes (a stage's own, or a backward stage's forward as it ran).
std::shared_ptr<CompiledDirectConvNd> compileDirectConvNdNode(const PhysicalExpression& expr, const ExprNode& node) {
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Direct convNd stage is missing its output dtype.");
    }
    auto compiled = std::make_shared<CompiledDirectConvNd>();
    compiled->input_dtype = stageInput(expr, node.lhs, "input").input_tensor_dtype.value();
    compiled->filter_dtype = stageInput(expr, node.rhs, "filter").input_tensor_dtype.value();
    compiled->output_dtype = node.output_dtype.value();
    requireValueDType(compiled->input_dtype, "input");
    requireValueDType(compiled->filter_dtype, "filter");
    requireValueDType(compiled->output_dtype, "output");
    if (node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Direct convNd stage is missing its bias.");
    }
    if (expr.nodes[node.aux].op == ExprOp::SCALAR_FP) {
        compiled->bias = expr.nodes[node.aux].scalar_fp;
    } else {
        const DataType bias_dtype = stageInput(expr, node.aux, "bias").input_tensor_dtype.value();
        requireValueDType(bias_dtype, "bias");
        compiled->bias = bias_dtype;
    }
    compiled->spatial = node.conv_spatial_3d;
    compiled->epilogue_json = node.direct_conv1d_epilogue;
    compiled->epilogue = directConv1dKernelEpilogue(compiled->epilogue_json, compiled->bias);
    if (node.direct_conv1d_fold_preactivation) {
        // Asked for by a forward compiled to retain it, for the node of the forward expression it names.
        if (node.direct_conv1d_fold_preactivation_node == UINT32_MAX || node.beta_node != UINT32_MAX) {
            throw std::runtime_error(
                "Direct convNd: a convolution whose own stage runs keeps its pre-activation, for a node of its forward expression.");
        }
        compiled->keep_preactivation = true;
        compiled->preactivation_node = node.direct_conv1d_fold_preactivation_node;
    }
    return compiled;
}

// Whether two routes are of the same forward convolution on the same local inputs.
bool sameConvolution(const ExprNode& a, const ExprNode& b) {
    return a.lhs == b.lhs && a.rhs == b.rhs && a.aux == b.aux && a.alpha_node == b.alpha_node && a.beta_node == b.beta_node &&
           a.conv_spatial_3d == b.conv_spatial_3d &&
           a.conv_groups == b.conv_groups && a.direct_conv1d_epilogue == b.direct_conv1d_epilogue &&
           a.direct_conv1d_fold_preactivation == b.direct_conv1d_fold_preactivation;
}

}  // namespace

namespace {
// The layers' kernels as a test or the benchmark set them: 0 the environment's, else 1 + the ConvNdLayerKernels value.
std::atomic<uint32_t> layer_kernels_for_tests{0};
}  // namespace

ConvNdLayerKernels parseConvNdLayerKernels(const char* text) {
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "rule") == 0) return ConvNdLayerKernels::RULE;
    if (std::strcmp(text, "direct") == 0) return ConvNdLayerKernels::DIRECT;
    if (std::strcmp(text, "cudnn") == 0) return ConvNdLayerKernels::CUDNN;
    if (std::strcmp(text, "mixed") == 0) return ConvNdLayerKernels::MIXED;
    throw std::invalid_argument(std::string("THOR_DIRECT_CONVND_LAYERS is rule, direct, cudnn or mixed, not \"") + text + "\".");
}

ConvNdLayerKernels convNdLayerKernels() {
    const uint32_t set = layer_kernels_for_tests.load();
    if (set != 0) return static_cast<ConvNdLayerKernels>(set - 1U);
    static const ConvNdLayerKernels from_environment = parseConvNdLayerKernels(std::getenv("THOR_DIRECT_CONVND_LAYERS"));
    return from_environment;
}

void setConvNdLayerKernelsForTests(std::optional<ConvNdLayerKernels> kernels) {
    layer_kernels_for_tests.store(kernels.has_value() ? 1U + static_cast<uint32_t>(kernels.value()) : 0U);
}

bool directConvNdLayerCovers(const std::vector<uint64_t>& input_dims,
                             const std::vector<uint64_t>& filter_taps,
                             const ConvolutionSpatial3d& spatial,
                             uint64_t groups,
                             uint64_t output_channels,
                             DataType dtype,
                             bool has_bias,
                             const Expression& epilogue,
                             bool input_gradient) {
    try {
        if (input_dims.empty() || filter_taps.size() + 1 != input_dims.size()) return false;
        const uint64_t channels = input_dims.back();
        if (groups == 0 || channels % groups != 0 || output_channels == 0 || output_channels % groups != 0) return false;
        std::vector<uint64_t> x_dims = {1};
        x_dims.insert(x_dims.end(), input_dims.begin(), input_dims.end());
        std::vector<uint64_t> filter_dims = {output_channels};
        filter_dims.insert(filter_dims.end(), filter_taps.begin(), filter_taps.end());
        filter_dims.push_back(channels / groups);
        const DirectConvNd::Epilogue kernel_epilogue =
            directConv1dKernelEpilogue(epilogue, has_bias ? DirectConv1dBias{dtype} : DirectConv1dBias{0.0});
        return directConvNdForwardCovers(x_dims, filter_dims, spatial, groups, dtype, dtype, dtype) &&
               directConvNdBackwardCovers(x_dims, filter_dims, spatial, groups, dtype, dtype, dtype, kernel_epilogue, input_gradient);
    } catch (const std::exception&) {
        return false;
    }
}

ConvNdLayerChoice directConvNdLayerChoice(const std::vector<uint64_t>& input_dims,
                                          const std::vector<uint64_t>& filter_taps,
                                          const ConvolutionSpatial3d& spatial,
                                          uint64_t groups,
                                          uint64_t output_channels,
                                          DataType dtype,
                                          bool has_bias,
                                          const Expression& epilogue,
                                          bool input_gradient) {
    const ConvNdLayerKernels kernels = convNdLayerKernels();
    if (kernels == ConvNdLayerKernels::CUDNN ||
        !directConvNdLayerCovers(input_dims, filter_taps, spatial, groups, output_channels, dtype, has_bias, epilogue,
                                 input_gradient)) {
        return ConvNdLayerChoice::CUDNN;
    }
    if (kernels == ConvNdLayerKernels::MIXED) return ConvNdLayerChoice::MIXED;
    // Depthwise at rank 2 and 3 is the kernels' by the rule (cuDNN's grouped engines are never near them there). At
    // rank 1 the depthwise layers measured are DirectConv1d's, which Convolution1d takes first; what is left of
    // them comes here unmeasured, and is timed as the groups are.
    const bool depthwise = input_gradient && groups == input_dims.back() && output_channels == input_dims.back() && input_dims.size() > 2;
    return kernels == ConvNdLayerKernels::DIRECT || depthwise ? ConvNdLayerChoice::DIRECT : ConvNdLayerChoice::CONTEST;
}

std::shared_ptr<CompiledDirectConvNd> compileDirectConvNdStage(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size() || !isDirectConvNdForwardOp(expr.nodes[expr.output_node].op)) {
        throw std::runtime_error("Direct convNd stage output must be its DIRECT_CONVND node.");
    }
    return compileDirectConvNdNode(expr, expr.nodes[expr.output_node]);
}

StampedDirectConvNd::StampedDirectConvNd(std::shared_ptr<const CompiledDirectConvNd> compiled,
                                         Tensor input,
                                         Tensor filter,
                                         std::optional<Tensor> bias,
                                         Tensor output,
                                         const Stream& stream)
    : compiled_stage(std::move(compiled)),
      input(std::move(input)),
      filter(std::move(filter)),
      bias(std::move(bias)),
      output(std::move(output)),
      stream(stream) {
    if (!compiled_stage) {
        throw std::runtime_error("StampedDirectConvNd requires a compiled stage.");
    }
    const CompiledDirectConvNd& c = *compiled_stage;
    if (c.hasBiasTensor() != this->bias.has_value()) {
        throw std::runtime_error("StampedDirectConvNd: the bias tensor is there exactly where the compiled stage has one.");
    }
    const std::vector<uint64_t> output_dims = c.outputDims(this->input.getDimensions(), this->filter.getDimensions());
    if (this->output.getDimensions() != output_dims || this->output.getDataType() != c.output_dtype) {
        throw std::runtime_error("StampedDirectConvNd: the output tensor is not the convolution's output.");
    }
    DirectConvNd::ForwardSpec spec = c.forwardSpec(this->input.getDimensions(), this->filter.getDimensions());
    if (c.keep_preactivation) {
        // The sums beside y, as y is stored: its dtype and dims, a tensor of the stage's own.
        spec.kept_sums = c.output_dtype;
        preactivation = Tensor(this->output.getPlacement(), TensorDescriptor(c.output_dtype, output_dims));
    }
    forward = std::make_shared<DirectConvNdForward>(spec, static_cast<int>(this->output.getPlacement().getDeviceNum()));
    partial_elements = forward->partialElements(this->input.getDimensions()[0]);
    if (partial_elements > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
        throw std::overflow_error("Direct convNd forward scratch overflows uint64_t.");
    }
    if (partial_elements > 0) {
        workspace = StageScratch::privateBuffer(this->output.getPlacement(), partial_elements * sizeof(float), "direct_convnd_forward");
    }
}

void StampedDirectConvNd::runOn(Stream& run_stream) const {
    const std::vector<Tensor> operands = bias.has_value() ? std::vector<Tensor>{bias.value()} : std::vector<Tensor>{};
    Tensor y = output;
    std::optional<Tensor> kept = preactivation;
    Tensor* const kept_sums = kept.has_value() ? &kept.value() : nullptr;
    if (partial_elements == 0) {
        forward->run(input, filter, operands, y, input.getDimensions()[0], run_stream, nullptr, kept_sums);
        return;
    }
    const std::optional<Tensor> buffer = workspace.tensorFor(run_stream, "DirectConvNd forward");
    if (!buffer.has_value() || buffer->getArraySizeInBytes() < partial_elements * sizeof(float)) {
        throw std::runtime_error("DirectConvNd forward scratch is smaller than the launch needs.");
    }
    Tensor partial = Tensor::startOfAllocation(buffer.value(), TensorDescriptor(DataType::FP32, {partial_elements}));
    forward->run(input, filter, operands, y, input.getDimensions()[0], run_stream, &partial, kept_sums);
}

DataType CompiledDirectConvNdBackward::outputDTypeFor(ExprOp route) const {
    switch (route) {
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
            return forward.input_dtype;
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
            return filter_gradient_dtype;
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            return bias_gradient_dtype;
        default:
            throw std::runtime_error("Direct convNd backward stage asked for the dtype of a route it does not have.");
    }
}

std::vector<uint64_t> CompiledDirectConvNdBackward::outputDimsFor(ExprOp route,
                                                                  const std::vector<std::vector<uint64_t>>& input_dims) const {
    if (input_dims.size() != stageInputCount()) {
        throw std::runtime_error("Direct convNd backward stage input count does not match its compiled binding.");
    }
    if (forward.outputDims(input_dims[0], input_dims[1]) != input_dims[2]) {
        throw std::runtime_error("Direct convNd backward dY does not have the forward output's dimensions.");
    }
    switch (route) {
        case ExprOp::DIRECT_CONVND_BACKWARD_X:
            return input_dims[0];
        case ExprOp::DIRECT_CONVND_BACKWARD_FILTER:
            return input_dims[1];
        case ExprOp::DIRECT_CONVND_BACKWARD_BIAS:
            if (!forward.hasBiasTensor()) {
                throw std::runtime_error("Direct convNd bias gradient asked for without a bias tensor.");
            }
            return input_dims[3];
        default:
            throw std::runtime_error("Direct convNd backward stage asked for the dimensions of a route it does not have.");
    }
}

uint64_t CompiledDirectConvNdBackward::flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const {
    const uint64_t pass = forward.flopsPerOutputElement(filter_dims);
    uint64_t passes = 0;
    if (input_gradient) passes += 1;
    if (filter_gradient || bias_gradient) passes += 1;
    if (hasDerivative() && !reads_result) passes += 1;
    if (pass > (std::numeric_limits<uint64_t>::max() - 1) / 3) throw std::overflow_error("Direct convNd FLOPs overflow uint64_t.");
    return passes * pass + (bias_gradient ? 1u : 0u);
}

std::shared_ptr<CompiledDirectConvNdBackward> compileDirectConvNdBackwardStage(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size() || !isDirectConvNdBackwardOp(expr.nodes[expr.output_node].op)) {
        throw std::runtime_error("Direct convNd backward stage output must be one of its gradient routes.");
    }
    const ExprNode& root = expr.nodes[expr.output_node];
    const ExprNode& grad_output = stageInput(expr, root.aux, "dY");
    if (root.alpha_node >= expr.nodes.size()) {
        throw std::runtime_error("Direct convNd backward stage is missing the forward's bias.");
    }
    // The forward as it ran: its bias in aux, its output dtype dY's.
    ExprNode forward = root;
    forward.op = ExprOp::DIRECT_CONVND;
    forward.aux = root.alpha_node;
    forward.alpha_node = UINT32_MAX;
    forward.beta_node = UINT32_MAX;
    // On a route the flag says what its beta is; the forward as a gradient's keeps nothing.
    forward.direct_conv1d_fold_preactivation = false;
    forward.direct_conv1d_fold_preactivation_node = UINT32_MAX;
    forward.output_dtype = grad_output.input_tensor_dtype.value();

    auto compiled = std::make_shared<CompiledDirectConvNdBackward>();
    compiled->forward = *compileDirectConvNdNode(expr, forward);
    for (const ExprNode& route : expr.nodes) {
        if (!isDirectConvNdBackwardOp(route.op)) continue;
        if (!sameConvolution(route, root) || !route.output_dtype.has_value()) {
            throw std::runtime_error("Direct convNd backward stage holds routes of different convolutions or unresolved dtypes.");
        }
        const DataType dtype = route.output_dtype.value();
        if (route.op == ExprOp::DIRECT_CONVND_BACKWARD_X) {
            if (compiled->input_gradient || dtype != compiled->forward.input_dtype) {
                throw std::runtime_error("Direct convNd dX must appear once and have x's storage dtype.");
            }
            compiled->input_gradient = true;
        } else if (route.op == ExprOp::DIRECT_CONVND_BACKWARD_FILTER) {
            if (compiled->filter_gradient) throw std::runtime_error("Direct convNd dW must appear once.");
            requireValueDType(dtype, "filter gradient");
            compiled->filter_gradient = true;
            compiled->filter_gradient_dtype = dtype;
        } else {
            if (compiled->bias_gradient || !compiled->forward.hasBiasTensor()) {
                throw std::runtime_error("Direct convNd dBias must appear once and needs a bias tensor.");
            }
            requireValueDType(dtype, "bias gradient");
            compiled->bias_gradient = true;
            compiled->bias_gradient_dtype = dtype;
        }
    }
    if (!compiled->bias_gradient) {
        compiled->forward.epilogue.bias_operand = -1;  // the gradient kernel then reduces no dBias
    }
    // The forward's stored value where the routes have one, its result or the sums it kept: the derivative is taken
    // there, by the kernel that sums dW.
    if (root.beta_node != UINT32_MAX) {
        const ExprNode& stored = stageInput(expr, root.beta_node, "the forward's stored value");
        if (stored.input_tensor_dtype.value() != compiled->forward.output_dtype) {
            throw std::runtime_error("Direct convNd backward stage's stored forward value must have dY's dtype.");
        }
        const DirectConvNd::Epilogue& epilogue = compiled->forward.epilogue;
        const bool at_kept_sums = root.direct_conv1d_fold_preactivation;
        if (epilogue.derivative.empty() || (!at_kept_sums && epilogue.result_derivative.empty()) ||
            !(compiled->filter_gradient || compiled->bias_gradient)) {
            throw std::runtime_error("Direct convNd backward stage has a stored forward value but no derivative its kernel takes there.");
        }
        compiled->reads_result = true;
        compiled->at_kept_sums = at_kept_sums;
    } else if (root.direct_conv1d_fold_preactivation) {
        throw std::runtime_error("Direct convNd backward stage's routes are at a kept pre-activation they were not given.");
    }
    return compiled;
}

StampedDirectConvNdBackward::StampedDirectConvNdBackward(std::shared_ptr<const CompiledDirectConvNdBackward> compiled,
                                                         Tensor input,
                                                         Tensor filter,
                                                         Tensor grad_output,
                                                         std::optional<Tensor> bias,
                                                         std::optional<Tensor> input_grad,
                                                         std::optional<Tensor> filter_grad,
                                                         std::optional<Tensor> bias_grad,
                                                         const Stream& stream,
                                                         std::optional<Tensor> result)
    : compiled_stage(std::move(compiled)),
      input(std::move(input)),
      filter(std::move(filter)),
      grad_output(std::move(grad_output)),
      bias(std::move(bias)),
      result(std::move(result)),
      input_grad(std::move(input_grad)),
      filter_grad(std::move(filter_grad)),
      bias_grad(std::move(bias_grad)),
      stream(stream) {
    if (!compiled_stage) {
        throw std::runtime_error("StampedDirectConvNdBackward requires a compiled stage.");
    }
    const CompiledDirectConvNdBackward& c = *compiled_stage;
    const CompiledDirectConvNd& f = c.forward;
    if (this->input.getDataType() != f.input_dtype || this->filter.getDataType() != f.filter_dtype ||
        this->grad_output.getDataType() != f.output_dtype) {
        throw std::runtime_error("StampedDirectConvNdBackward tensor dtypes do not match the compiled stage.");
    }
    if (this->result.has_value() != c.reads_result ||
        (this->result.has_value() && (this->result->getDataType() != f.output_dtype || this->result->getDimensions() != this->grad_output.getDimensions()))) {
        throw std::runtime_error("StampedDirectConvNdBackward takes the forward's result, of dY's dtype and dims, where its compiled stage reads it.");
    }
    if (this->bias.has_value() != f.hasBiasTensor() || (this->bias.has_value() && this->bias->getDataType() != std::get<DataType>(f.bias))) {
        throw std::runtime_error("StampedDirectConvNdBackward bias does not match the compiled stage.");
    }
    const std::vector<uint64_t> input_dims = this->input.getDimensions();
    const std::vector<uint64_t> filter_dims = this->filter.getDimensions();
    if (this->grad_output.getDimensions() != f.outputDims(input_dims, filter_dims)) {
        throw std::runtime_error("StampedDirectConvNdBackward dY does not have the forward output's dimensions.");
    }
    const TensorPlacement placement = this->grad_output.getPlacement();
    if (this->input.getPlacement() != placement || this->filter.getPlacement() != placement ||
        (this->bias.has_value() && this->bias->getPlacement() != placement)) {
        throw std::runtime_error("StampedDirectConvNdBackward tensors must be on the same GPU.");
    }
    const auto requireGradient = [&](const std::optional<Tensor>& gradient_tensor, bool asked, DataType dtype,
                                     const std::vector<uint64_t>& dims, const char* what) {
        if (gradient_tensor.has_value() != asked ||
            (asked && (gradient_tensor->getDataType() != dtype || gradient_tensor->getDimensions() != dims ||
                       gradient_tensor->getPlacement() != placement))) {
            throw std::runtime_error(std::string("StampedDirectConvNdBackward ") + what + " does not match the compiled stage.");
        }
    };
    requireGradient(this->input_grad, c.input_gradient, f.input_dtype, input_dims, "dX");
    requireGradient(this->filter_grad, c.filter_gradient, c.filter_gradient_dtype, filter_dims, "dW");
    requireGradient(this->bias_grad, c.bias_gradient, c.bias_gradient_dtype,
                    this->bias.has_value() ? this->bias->getDimensions() : std::vector<uint64_t>{}, "dBias");
    if (!c.input_gradient && !c.filter_gradient && !c.bias_gradient) {
        throw std::runtime_error("StampedDirectConvNdBackward has no gradient to write.");
    }
    if (!c.filter_gradient && c.bias_gradient) {
        filter_grad_unused = Tensor(placement, TensorDescriptor(c.filter_gradient_dtype, filter_dims));
    }

    const int device = static_cast<int>(gpuNum());
    const uint64_t rows = input_dims[0];
    if (c.hasDerivative() || c.filter_gradient || c.bias_gradient) {
        gradient = std::make_shared<DirectConvNdGradient>(gradientSpecOf(c, input_dims, filter_dims), device);
        float_elements = gradient->scratchElements(rows);
        if (gradient->storesDz()) {
            dz_bytes = this->grad_output.getArraySizeInBytes();
        }
    }
    if (c.input_gradient) {
        input_gradient = std::make_shared<DirectConvNdInputGradient>(f.forwardSpec(input_dims, filter_dims), device);
        // dX's kernels run after the gradient's, in the same floats.
        float_elements = std::max(float_elements, input_gradient->partialElements(rows));
    }
    if (float_elements > (std::numeric_limits<uint64_t>::max() - kTensorEndPaddingBytes - kTensorAlignmentBytes) / sizeof(float)) {
        throw std::overflow_error("Direct convNd backward scratch overflows uint64_t.");
    }
    const uint64_t float_bytes = float_elements * sizeof(float);
    if (dz_bytes != 0 && float_bytes != 0) {
        // dZ after the floats, as a tensor of its own: on a tensor's alignment, a tensor's end padding past them.
        dz_offset = (float_bytes + kTensorEndPaddingBytes + kTensorAlignmentBytes - 1) / kTensorAlignmentBytes * kTensorAlignmentBytes;
    }
    if (dz_bytes > std::numeric_limits<uint64_t>::max() - dz_offset) {
        throw std::overflow_error("Direct convNd backward scratch overflows uint64_t.");
    }
    const uint64_t scratch_bytes = dz_bytes != 0 ? dz_offset + dz_bytes : float_bytes;
    if (scratch_bytes > 0) {
        workspace = StageScratch::privateBuffer(placement, scratch_bytes, "direct_convnd_backward");
    }
}

void StampedDirectConvNdBackward::launchOn(Stream& run_stream, bool with_input_gradient) const {
    const CompiledDirectConvNdBackward& c = *compiled_stage;
    const uint64_t rows = input.getDimensions()[0];
    Tensor floats;  // the sums' sets and the partial sums of a filter taken in parts, one after another
    Tensor dz;
    if (!workspace.empty()) {
        const std::optional<Tensor> buffer = workspace.tensorFor(run_stream, "DirectConvNd backward");
        const uint64_t scratch_bytes = dz_bytes != 0 ? dz_offset + dz_bytes : float_elements * sizeof(float);
        if (!buffer.has_value() || buffer->getArraySizeInBytes() < scratch_bytes) {
            throw std::runtime_error("DirectConvNd backward scratch is smaller than the launch needs.");
        }
        if (float_elements != 0) {
            floats = Tensor::startOfAllocation(buffer.value(), TensorDescriptor(DataType::FP32, {float_elements}));
        }
        if (dz_bytes != 0) {
            const TensorDescriptor dz_descriptor(c.forward.output_dtype, grad_output.getDimensions());
            if (dz_offset == 0) {
                dz = Tensor::startOfAllocation(buffer.value(), dz_descriptor);
            } else {
                // Past the floats, in the same buffer, which the tensor keeps alive: aligned and padded as a tensor is
                // (the constructor's dz_offset; the buffer's own end padding is past dZ's end).
                Tensor allocation = buffer.value();
                dz = Tensor::onBorrowedMemory(allocation.getPlacement(), dz_descriptor,
                                              static_cast<uint8_t*>(allocation.getMemPtr<void>()) + dz_offset,
                                              std::make_shared<Tensor>(allocation));
            }
        }
    }
    if (gradient) {
        const std::vector<Tensor> operands = bias.has_value() ? std::vector<Tensor>{bias.value()} : std::vector<Tensor>{};
        // Left uninitialized where the kernel does not write them.
        Tensor dw;
        if (filter_grad.has_value()) {
            dw = filter_grad.value();
        } else if (filter_grad_unused.has_value()) {
            dw = filter_grad_unused.value();
        }
        Tensor dbias;
        if (bias_grad.has_value()) {
            dbias = bias_grad.value();
        }
        gradient->run(input, filter, operands, grad_output, dz, dw, dbias, floats, rows, run_stream, result.has_value() ? &result.value() : nullptr);
    }
    if (input_gradient && with_input_gradient) {
        // dZ where the gradient kernel stored it; dY is dZ where the epilogue has no derivative.
        Tensor dx = input_grad.value();
        input_gradient->run(dz_bytes != 0 ? dz : grad_output, filter, dx, rows, run_stream, float_elements != 0 ? &floats : nullptr);
    }
}

// The payloads' answers to the plan (output dtype and dims, FLOPs, logical bytes, arity, parameter fans) and their
// StampContext stamp functions.

// DIRECT_CONVND's stage: x, the filter and, where it is a tensor, the bias; one output.
DataType CompiledDirectConvNd::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

void CompiledDirectConvNd::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != (hasBiasTensor() ? 3u : 2u) || stage.outputs.size() != 1) {
        throw std::runtime_error("DirectConvNd stage expected input, filter, its bias tensor where it has one, and one output.");
    }
}

std::vector<uint64_t> CompiledDirectConvNd::stageOutputDims(const CompiledExecutionStage& stage,
                                                            size_t output_idx,
                                                            const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("resolveOutputDimsForStageOutput DirectConvNd stage missing its inputs.");
    }
    return outputDims(stage_input_dims[0], stage_input_dims[1]);
}

uint64_t CompiledDirectConvNd::stageFlops(const CompiledExecutionStage& stage, const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.size() < 2) {
        throw std::runtime_error("DirectConvNd stage missing input dims while computing FLOPs.");
    }
    const std::vector<uint64_t> output_dims = outputDims(stage_input_dims[0], stage_input_dims[1]);
    return checkedMulU64(numelFromDims(output_dims), flopsPerOutputElement(stage_input_dims[1]), "computeDirectConvNdStageFlops");
}

uint64_t CompiledDirectConvNd::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // x + filter (+ bias) -> y.
    tally.addInput(0);
    tally.addInput(1);
    if (hasBiasTensor()) {
        tally.addInput(2);
    }
    tally.addAllOutputs();
    return tally.total;
}

StageFusion CompiledDirectConvNd::stageFusion(const CompiledExecutionStage& stage,
                                              const std::vector<StageFusionTensor>& inputs,
                                              const std::vector<StageFusionTensor>& outputs) const {
    checkStageArity(stage);
    if (inputs.size() != stage.input_value_ids.size() || outputs.size() != 1) {
        throw std::invalid_argument("A DirectConvNd stage's fusion takes a tensor for each of its inputs and its output.");
    }
    if (keep_preactivation) return StageFusion::no("it stores its pre-activation beside its output");
    const DirectConvNd::ForwardSpec spec = forwardSpec(inputs[0].dims, inputs[1].dims);
    if (!DirectConvNd::isFusableForward(spec)) return StageFusion::no("its filter takes several kernels");
    std::map<std::string, std::string> tensors = {{"x", inputs[0].tensor}, {"filter", inputs[1].tensor}, {"y", outputs[0].tensor}};
    if (hasBiasTensor()) tensors.emplace("e0", inputs[2].tensor);
    return {{DirectConvNdForward::fusable(spec, inputs[0].dims[0], tensors)}, {}};
}

// The initializer fans of a filter [K, taps..., C / groups]: its taps times a group's input channels in, and times a
// group's output channels out (depthwise: its taps both ways); and of the bias, as the 1-d convolution's.
void CompiledDirectConvNd::addStageParameterFans(StageParameterFanContext& context) const {
    const CompiledExecutionStage& stage = context.stage;
    const std::vector<std::vector<uint64_t>>& stage_input_dims = context.stage_input_dims;
    const size_t expected_inputs = hasBiasTensor() ? 3u : 2u;
    if (stage_input_dims.size() != expected_inputs || stage.input_value_ids.size() != expected_inputs) {
        throw std::runtime_error("Direct convNd parameter fan override inference stage input count mismatch.");
    }
    auto maybe_add = [&](uint32_t value_id, uint64_t fan_in, uint64_t fan_out) {
        auto name_it = context.root_input_name_by_slot.find(value_id);
        if (name_it == context.root_input_name_by_slot.end() || !context.parameter_names.contains(name_it->second)) {
            return;
        }
        mergeParameterFanOverride(context.result,
                                  ParameterFanOverride{
                                      .input_name = name_it->second,
                                      .fan_in = std::max<uint64_t>(1, fan_in),
                                      .fan_out = std::max<uint64_t>(1, fan_out),
                                  });
    };
    const std::vector<uint64_t>& filter_dims = stage_input_dims[1];
    const uint64_t fan_in = flopsPerOutputElement(filter_dims) / 2;
    const uint64_t outputs_per_group = filter_dims.front() / groupsOf(stage_input_dims[0], filter_dims);
    maybe_add(stage.input_value_ids[1], fan_in, checkedMulU64(fan_in / filter_dims.back(), outputs_per_group, "direct convNd fan out"));
    if (hasBiasTensor()) {
        const uint64_t bias_numel = numelFromDims(stage_input_dims[2]);
        const uint64_t output_numel_per_example = computeNumelPerExample(outputDims(stage_input_dims[0], filter_dims));
        maybe_add(stage.input_value_ids[2], 1, bias_numel == 0 ? 1 : output_numel_per_example / bias_numel);
    }
}

void FusedEquation::StampContext::stampDirectConvNdStage(const CompiledExecutionStage& stage,
                                                         std::vector<RuntimeInputValue>& stageInputs,
                                                         std::vector<uint32_t>& dependency_stage_indices,
                                                         uint64_t stage_flops,
                                                         uint64_t logical_stage_bytes) {
    if (!stage.direct_convnd) {
        throw std::runtime_error("DirectConvNd stage missing compiled payload.");
    }
    const CompiledDirectConvNd& conv = *stage.direct_convnd;
    if (stageInputs.size() != (conv.hasBiasTensor() ? 3u : 2u) || stage.outputs.size() != 1) {
        throw std::runtime_error("DirectConvNd stage input count does not match its compiled binding.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor filterTensor = runtimeInputTensor(stageInputs[1]);
    std::optional<Tensor> biasTensor;
    if (conv.hasBiasTensor()) {
        biasTensor = runtimeInputTensor(stageInputs[2]);
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = conv.outputDims(inputTensor.getDimensions(), filterTensor.getDimensions());
    std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor = preallocated.has_value()
                              ? preallocated.value()
                              : Tensor(inputTensor.getPlacement(), TensorDescriptor(conv.output_dtype, output_dims));
    std::shared_ptr<StampedDirectConvNd> stampedConv =
        std::make_shared<StampedDirectConvNd>(stage.direct_convnd, inputTensor, filterTensor, biasTensor, outputTensor, stream);
    if (conv.keep_preactivation) {
        // The convolution's pre-activation, retained for its backward: the stage's own tensor, which the plan hands
        // out for the node the forward was compiled to keep it for (as a direct Conv1D fold's is).
        const std::optional<Tensor> preactivationTensor = stampedConv->getPreactivationTensor();
        const bool requested =
            std::find(equation.retained_forward_preactivation_node_indices.begin(),
                      equation.retained_forward_preactivation_node_indices.end(),
                      conv.preactivation_node) != equation.retained_forward_preactivation_node_indices.end();
        if (!preactivationTensor.has_value() || !requested) {
            throw std::runtime_error("A direct convNd keeps its pre-activation for a node this forward was not asked to retain it for.");
        }
        auto [existing_it, inserted] = retained_forward_preactivation_values.emplace(conv.preactivation_node, preactivationTensor.value());
        if (!inserted && !(existing_it->second == preactivationTensor.value())) {
            throw std::runtime_error("One retained direct convNd pre-activation resolved to multiple physical tensors.");
        }
    }
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedConv, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledDirectConvNd::stampStage(StageStampRequest& request) const {
    request.context.stampDirectConvNdStage(request.stage,
                                           request.stage_inputs,
                                           request.dependency_stage_indices,
                                           request.stage_flops,
                                           request.logical_stage_bytes);
}

// DIRECT_CONVND's gradient routes in one stage: x, the filter, dY and, where it is a tensor, the bias; an output a route.
DataType CompiledDirectConvNdBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    if (stage.outputs.at(output_idx).local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("CompiledExecutionStage::outputDType missing direct convNd backward route.");
    }
    return outputDTypeFor(stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
}

void CompiledDirectConvNdBackward::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != stageInputCount() || stage.outputs.empty() || stage.outputs.size() > 3) {
        throw std::runtime_error("DirectConvNdBackward stage expected x, the filter, dY, its bias tensor where it has one, the forward's result where it reads it, and one to three outputs.");
    }
}

std::vector<uint64_t> CompiledDirectConvNdBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                    size_t output_idx,
                                                                    const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput DirectConvNdBackward route missing.");
    }
    return outputDimsFor(stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op, stage_input_dims);
}

uint64_t CompiledDirectConvNdBackward::stageFlops(const CompiledExecutionStage& stage,
                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.size() < 3) {
        throw std::runtime_error("DirectConvNdBackward stage missing input dims while computing FLOPs.");
    }
    return checkedMulU64(numelFromDims(stage_input_dims[2]), flopsPerOutputElement(stage_input_dims[1]), "computeDirectConvNdBackwardStageFlops");
}

uint64_t CompiledDirectConvNdBackward::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // x, filter, dY (and the bias, and the forward's result) -> the gradients asked for.
    for (size_t input_idx = 0; input_idx < stageInputCount(); ++input_idx) {
        tally.addInput(input_idx);
    }
    tally.addAllOutputs();
    return tally.total;
}

void FusedEquation::StampContext::stampDirectConvNdBackwardStage(const CompiledExecutionStage& stage,
                                                                 std::vector<RuntimeInputValue>& stageInputs,
                                                                 std::vector<uint32_t>& dependency_stage_indices,
                                                                 uint64_t stage_flops,
                                                                 uint64_t logical_stage_bytes) {
    if (!stage.direct_convnd_backward) {
        throw std::runtime_error("DirectConvNdBackward stage missing compiled payload.");
    }
    const CompiledDirectConvNdBackward& conv = *stage.direct_convnd_backward;
    if (stageInputs.size() != conv.stageInputCount() || stage.outputs.empty() || stage.outputs.size() > 3) {
        throw std::runtime_error("DirectConvNdBackward stage input or output count does not match its compiled binding.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor filterTensor = runtimeInputTensor(stageInputs[1]);
    Tensor gradOutputTensor = runtimeInputTensor(stageInputs[2]);
    std::optional<Tensor> biasTensor;
    if (conv.forward.hasBiasTensor()) {
        biasTensor = runtimeInputTensor(stageInputs[3]);
    }
    std::optional<Tensor> resultTensor;  // the stage's last input
    if (conv.reads_result) {
        resultTensor = runtimeInputTensor(stageInputs[conv.stageInputCount() - 1]);
    }
    const auto slotOf = [](ExprOp route) -> size_t {
        return route == ExprOp::DIRECT_CONVND_BACKWARD_X        ? 0u
               : route == ExprOp::DIRECT_CONVND_BACKWARD_FILTER ? 1u
               : route == ExprOp::DIRECT_CONVND_BACKWARD_BIAS   ? 2u
                                                                : 3u;
    };
    std::array<std::optional<Tensor>, 3> gradients;  // dX, dW, dBias
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        const CompiledStageOutput& output = stage.outputs[i];
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw std::runtime_error("DirectConvNdBackward output route index out of range.");
        }
        const ExprOp route = stage.expr.nodes[output.local_node_idx].op;
        const size_t slot = slotOf(route);
        if (slot == 3u || gradients[slot].has_value()) {
            throw std::runtime_error("DirectConvNdBackward stage contains a duplicate or invalid output route.");
        }
        const std::vector<uint64_t> dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
        std::optional<Tensor> preallocated = preallocatedForStageOutput(output, dims);
        gradients[slot] = preallocated.has_value()
                              ? preallocated.value()
                              : Tensor(gradOutputTensor.getPlacement(), TensorDescriptor(conv.outputDTypeFor(route), dims));
    }
    std::shared_ptr<StampedDirectConvNdBackward> stampedBackward =
        std::make_shared<StampedDirectConvNdBackward>(stage.direct_convnd_backward,
                                                      inputTensor,
                                                      filterTensor,
                                                      gradOutputTensor,
                                                      biasTensor,
                                                      gradients[0],
                                                      gradients[1],
                                                      gradients[2],
                                                      stream,
                                                      resultTensor);
    for (const CompiledStageOutput& output : stage.outputs) {
        values[output.value_id] = gradients[slotOf(stage.expr.nodes[output.local_node_idx].op)].value();
        producer_stage_by_value_id[output.value_id] = static_cast<uint32_t>(stampedStages.size());
    }
    stampedStages.emplace_back(stampedBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

std::optional<size_t> CompiledDirectConvNdBackward::onlyFusedOutput(const CompiledExecutionStage& stage) const {
    for (size_t output = 0; output < stage.outputs.size() && stage.outputs.size() > 1; ++output)
        if (stage.expr.nodes.at(stage.outputs[output].local_node_idx).op == ExprOp::DIRECT_CONVND_BACKWARD_X) return output;
    return std::nullopt;
}

StageFusion CompiledDirectConvNdBackward::stageFusion(const CompiledExecutionStage& stage,
                                                      const std::vector<StageFusionTensor>& inputs,
                                                      const std::vector<StageFusionTensor>& outputs) const {
    checkStageArity(stage);
    if (inputs.size() != stage.input_value_ids.size() || outputs.size() != stage.outputs.size()) {
        throw std::invalid_argument("A DirectConvNdBackward stage's fusion takes a tensor for each of its inputs and outputs.");
    }
    if (!input_gradient) return StageFusion::no("it has no gradient of x");
    if (hasDerivative()) return StageFusion::no("its activation's gradient is an intermediate of the stage");
    const std::vector<DirectConvNd::ForwardSpec> specs = DirectConvNd::inputGradientSpecs(forward.forwardSpec(inputs[0].dims, inputs[1].dims));
    if (specs.size() != 1 || !DirectConvNd::isFusableForward(specs.front())) return StageFusion::no("its gradient of x takes several kernels");
    const std::string& dx = outputs[onlyFusedOutput(stage).value_or(0)].tensor;
    return {{DirectConvNdForward::fusable(specs.front(), inputs[0].dims[0], {{"x", inputs[2].tensor}, {"filter", inputs[1].tensor}, {"y", dx}})}, {}};
}

void CompiledDirectConvNdBackward::stampStage(StageStampRequest& request) const {
    request.context.stampDirectConvNdBackwardStage(request.stage,
                                                   request.stage_inputs,
                                                   request.dependency_stage_indices,
                                                   request.stage_flops,
                                                   request.logical_stage_bytes);
}

}  // namespace ThorImplementation

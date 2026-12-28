#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose2d.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "Utilities/Expression/Expression.h"
#include "bindings/python/src/core/cast.h"
#include "bindings/python/src/core/layers/convolution_transpose_common.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;

using namespace Thor;
namespace shared = Thor::PythonBindings::ConvolutionTranspose;

using DataType = ThorImplementation::DataType;

namespace {
constexpr const char *kName = "ConvolutionTranspose2d";

ThorImplementation::Expression makePythonEpilogueInput(const nb::object &outputDTypeObj, const nb::object &computeDTypeObj) {
    std::optional<DataType> outputDType = shared::optionalDataType(outputDTypeObj, "ConvolutionTranspose2d.epilogue_input", "output_dtype");
    std::optional<DataType> computeDType = shared::optionalDataType(computeDTypeObj, "ConvolutionTranspose2d.epilogue_input", "compute_dtype");
    return ConvolutionTranspose2d::epilogueInput(computeDType, outputDType);
}

ThorImplementation::Expression makePythonEpilogueAuxInput(const std::string &inputName,
                                                          const nb::object &outputDTypeObj,
                                                          const nb::object &computeDTypeObj) {
    std::optional<DataType> outputDType = shared::optionalDataType(outputDTypeObj, "ConvolutionTranspose2d.epilogue_aux_input", "output_dtype");
    std::optional<DataType> computeDType =
        shared::optionalDataType(computeDTypeObj, "ConvolutionTranspose2d.epilogue_aux_input", "compute_dtype");
    return ConvolutionTranspose2d::epilogueAuxInput(inputName, computeDType, outputDType);
}
}  // namespace

void bind_convolution_transpose_2d(nb::module_ &m) {
    auto convolution_transpose_2d = nb::class_<ConvolutionTranspose2d, TrainableLayer>(m, "ConvolutionTranspose2d");
    convolution_transpose_2d.attr("__module__") = "thor.layers";

    convolution_transpose_2d.def(
        "__init__",
        [](ConvolutionTranspose2d *self,
           Network &network,
           Tensor featureInput,
           uint32_t numOutputChannels,
           uint32_t filterHeight,
           uint32_t filterWidth,
           uint32_t verticalStride,
           uint32_t horizontalStride,
           nb::object padding,
           nb::object output_padding,
           std::optional<bool> hasBias,
           nb::object activation,
           shared_ptr<Initializer> weights_initializer,
           shared_ptr<Initializer> biases_initializer,
           nb::object epilogue,
           nb::object epilogue_inputs,
           nb::object dilation,
           uint32_t groups,
           DataType computeDataType,
           bool batchNormalization,
           std::optional<double> batchNormalizationExponentialRunningAverageFactor,
           std::optional<double> batchNormalizationEpsilon,
           float dropOut) {
            if (filterHeight == 0 || filterWidth == 0) {
                string msg = "ConvolutionTranspose2d instance: filter_height and filter_width must be >= 1. filter_height=" +
                             to_string(filterHeight) + " filter_width=" + to_string(filterWidth);
                throw nb::value_error(msg.c_str());
            }
            if (verticalStride == 0 || horizontalStride == 0) {
                string msg = "ConvolutionTranspose2d instance: vertical_stride and horizontal_stride must be >= 1. vertical_stride=" +
                             to_string(verticalStride) + " horizontal_stride=" + to_string(horizontalStride);
                throw nb::value_error(msg.c_str());
            }
            std::vector<ConvolutionTransposeNd::Axis> axes(2);
            axes[0].filter = filterHeight;
            axes[1].filter = filterWidth;
            axes[0].stride = verticalStride;
            axes[1].stride = horizontalStride;
            ConvolutionTranspose2d built = shared::construct<ConvolutionTranspose2d>(
                kName, network, featureInput, numOutputChannels, axes, padding, output_padding, dilation, hasBias, activation,
                weights_initializer, biases_initializer, epilogue, epilogue_inputs, groups, computeDataType, batchNormalization,
                batchNormalizationExponentialRunningAverageFactor, batchNormalizationEpsilon, dropOut,
                [](ConvolutionTranspose2d::Builder &builder, const std::vector<ConvolutionTransposeNd::Axis> &a, ConvolutionPaddingMode mode) {
                    builder.filterHeight(a[0].filter)
                        .filterWidth(a[1].filter)
                        .verticalStride(a[0].stride)
                        .horizontalStride(a[1].stride)
                        .verticalDilation(a[0].dilation)
                        .horizontalDilation(a[1].dilation);
                    if (mode == ConvolutionPaddingMode::EXPLICIT)
                        builder.padding(a[0].prePadding, a[0].postPadding, a[1].prePadding, a[1].postPadding);
                    if (mode != ConvolutionPaddingMode::SAME_UPPER)
                        builder.verticalOutputPadding(a[0].outputPadding).horizontalOutputPadding(a[1].outputPadding);
                });

            new (self) ConvolutionTranspose2d(std::move(built));
        },
        "network"_a,
        "feature_input"_a,
        "num_output_channels"_a,
        "filter_height"_a,
        "filter_width"_a,
        "vertical_stride"_a = 1,
        "horizontal_stride"_a = 1,
        "padding"_a = nb::str("valid"),
        "output_padding"_a = nb::int_(0),
        "has_bias"_a.none() = nb::none(),
        "activation"_a.none() = nb::str(shared::kDefaultActivationSentinel),
        "weights_initializer"_a = nb::none(),
        "biases_initializer"_a = nb::none(),
        "epilogue"_a.none() = nb::none(),
        "epilogue_inputs"_a.none() = nb::none(),
        "dilation"_a = nb::int_(1),
        "groups"_a = 1,
        "compute_data_type"_a = DataType::FP32,
        "batch_normalization"_a = false,
        "batch_normalization_exponential_running_average_factor"_a.none() = nb::none(),
        "batch_normalization_epsilon"_a.none() = nb::none(),
        "drop_out"_a = 0.0f);

    convolution_transpose_2d.def_static(
        "epilogue_input",
        &makePythonEpilogueInput,
        "output_dtype"_a.none() = nb::none(),
        "compute_dtype"_a.none() = nb::none(),
        R"nbdoc(
            Return the primary tensor input expression expected by a ConvolutionTranspose2d epilogue.
            )nbdoc");

    convolution_transpose_2d.def_static(
        "epilogue_aux_input",
        &makePythonEpilogueAuxInput,
        "name"_a,
        "output_dtype"_a.none() = nb::none(),
        "compute_dtype"_a.none() = nb::none(),
        R"nbdoc(
            Return a named auxiliary tensor input expression for a ConvolutionTranspose2d epilogue.
            Bind the same name to a tensor with the ``epilogue_inputs`` constructor argument.
            )nbdoc");

    convolution_transpose_2d.def(
        "get_feature_output",
        [](ConvolutionTranspose2d &self) -> Tensor {
            std::optional<Tensor> maybeFeatureOutput = self.getFeatureOutput();
            return maybeFeatureOutput.value();
        },
        R"nbdoc(
            Return the output tensor produced by this layer.

            Returns
            -------
            thor.Tensor
                The feature output tensor handle.
            )nbdoc");

    convolution_transpose_2d.def("get_compute_data_type", &ConvolutionTranspose2d::getComputeDataType);

    convolution_transpose_2d.attr("__doc__") = R"nbdoc(
        2D transposed convolution layer.

        The layer that undoes a ``Convolution2d``'s change of shape: where a convolution with these
        weights, strides, dilations and paddings takes ``[H_out, W_out, num_output_channels]`` to
        ``[H, W, C]``, this layer takes ``[H, W, C]`` to ``[H_out, W_out, num_output_channels]``. It is
        the learned upsampling of image decoders, generators and segmentation heads. Along an axis

        ``out = (in - 1) * stride + dilation * (filter - 1) + 1 - padding_before - padding_after + output_padding``

        so padding here shortens the output and a stride lengthens it. The layer computes that
        convolution's input gradient as its value, and trains through it.

        Parameters
        ----------
        network : thor.Network
            The network that the layer should be added to. The network
            owns the layer and manages its lifetime.
        feature_input : thor.Tensor
            Input feature tensor for this layer, channels-last: [H, W, C]
            per example (the batch dimension is added when the network is
            placed, giving [N, H, W, C]). The output is [H_out, W_out,
            num_output_channels] and the weights are
            [C, filter_height, filter_width, num_output_channels / groups].
        num_output_channels : int
            Number of output channels produced by the layer.
        filter_height : int
            Height of each filter (kernel size in the vertical dimension).
        filter_width : int
            Width of each filter (kernel size in the horizontal dimension).
        vertical_stride : int, default 1
            How many output rows apart neighbouring input rows land.
        horizontal_stride : int, default 1
            How many output columns apart neighbouring input columns land.
        padding : {"valid", "same"} or tuple[int, int, int, int], default "valid"
            ``"valid"`` pads nothing: the output is the longest the filter gives.
            ``"same"`` gives an output of exactly ``stride * input`` along each axis: it
            is the transpose of a ``Convolution2d`` with ``padding="same"``. A length-4
            tuple gives explicit ``(top, bottom, left, right)`` padding: what the
            convolution this layer transposes would pad its input with, each amount
            shortening this layer's output by as much.
        output_padding : int or tuple[int, int], default 0
            Extra rows (and columns) after the last of the output. A convolution of
            stride ``s`` maps ``s`` different input extents to the same output extent;
            this chooses among them, so it must be less than the stride. A 3 x 3 filter
            at stride 2 with padding 1 and output padding 1 doubles an extent exactly.
            An integer applies to both axes; a length-2 sequence is ``(vertical,
            horizontal)``. Not taken with ``padding="same"``, which works it out.
        has_bias : bool or None, default None
            Whether to learn an additive bias per output channel. ``None`` is a bias, unless
            ``batch_normalization`` is set: the normalization removes a bias in front of it and its
            shift is the bias, so a bias asked for with it is refused.
        activation : thor.Activation or None, default thor.activations.Swish()
            Activation to apply after the transposed convolution and its bias.
            Pass ``None`` to not use any activation and keep the layer
            purely linear.
        weights_initializer : thor.initializers.Initializer, default thor.initializers.Glorot()
            Initializer for the weights.
        biases_initializer : thor.initializers.Initializer, default thor.initializers.UniformRandom(0.0, 0.0)
            Initializer for the bias vector. The default is zeros.
        epilogue : thor.physical.Expression or None, default None
            Optional expression applied after the transposed convolution, bias, and
            activation. Build it from ``ConvolutionTranspose2d.epilogue_input()`` and,
            when needed, ``ConvolutionTranspose2d.epilogue_aux_input(name)``.
        epilogue_inputs : dict[str, thor.Tensor] or None, default None
            Named auxiliary input tensors of the output's shape consumed by the
            epilogue expression, such as a decoder's skip connection:
            ``ConvolutionTranspose2d.epilogue_input() + ConvolutionTranspose2d.epilogue_aux_input("skip")``.
        dilation : int or tuple[int, int], default 1
            Spacing between filter taps. An integer applies the same dilation
            vertically and horizontally; a length-2 sequence specifies
            ``(vertical_dilation, horizontal_dilation)``.
        groups : int, default 1
            Splits the input and output channels into this many groups, each input
            group reaching only its own output group. Must divide both.
        compute_data_type : thor.DataType, default thor.DataType.fp32
            ``fp32`` requests strict FP32 convolution math. ``tf32`` explicitly
            permits TensorFloat-32 execution for FP32 input, weight, and output storage.
        batch_normalization : bool, default False
            Follow the layer with a ``BatchNormalization``, and run the layer's activation after the
            normalization (in its kernels where they can run it): layer, normalization, activation.
            The layer then has no bias and takes no epilogue.
        batch_normalization_exponential_running_average_factor : float or None, default None
            The normalization's running-average factor, in (0, 1]; ``None`` is its default.
        batch_normalization_epsilon : float or None, default None
            The normalization's epsilon, above 0; ``None`` is its default.
        drop_out : float, default 0.0
            Follow the layer's output (after the activation, and the normalization before it) with
            a ``DropOut`` of this proportion. 0 adds none.
        )nbdoc";
}

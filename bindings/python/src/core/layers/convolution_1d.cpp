#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <memory>
#include <optional>
#include <string>

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/TrainableLayer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "Utilities/Expression/Expression.h"
#include "bindings/python/src/core/cast.h"
#include "bindings/python/src/core/layers/learning_layer_options.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;
using namespace Thor;
namespace pybind = Thor::PythonBindings;
using DataType = ThorImplementation::DataType;

namespace {
constexpr const char *DEFAULT_ACTIVATION_SENTINEL = "__thor_default_activation__";

bool isDefaultActivationSentinel(const nb::object &activation) {
    if (!nb::isinstance<nb::str>(activation))
        return false;
    return pybind::castOrTypeError<string>(
               activation, "Convolution1d() argument 'activation'", "thor.activations.Activation, str sentinel, or None", false) ==
           DEFAULT_ACTIVATION_SENTINEL;
}

void applyPythonActivation(Convolution1d::Builder &builder, const nb::object &activation) {
    if (isDefaultActivationSentinel(activation))
        return;
    if (activation.is_none()) {
        builder.noActivation();
        return;
    }
    shared_ptr<Activation> activationPtr = pybind::castArgument<shared_ptr<Activation>>(
        activation, "Convolution1d", "activation", "thor.activations.Activation or None", false);
    if (activationPtr == nullptr)
        builder.noActivation();
    else
        builder.activation(activationPtr);
}

optional<DataType> optionalDataTypeFromPython(const nb::object &obj, const char *functionName, const char *argumentName) {
    if (obj.is_none())
        return nullopt;
    return pybind::castArgument<DataType>(obj, functionName, argumentName, "thor.DataType or None", false);
}

ThorImplementation::Expression makePythonEpilogueInput(const nb::object &outputDTypeObj, const nb::object &computeDTypeObj) {
    return Convolution1d::epilogueInput(optionalDataTypeFromPython(computeDTypeObj, "Convolution1d.epilogue_input", "compute_dtype"),
                                        optionalDataTypeFromPython(outputDTypeObj, "Convolution1d.epilogue_input", "output_dtype"));
}

ThorImplementation::Expression makePythonEpilogueAuxInput(const string &inputName,
                                                          const nb::object &outputDTypeObj,
                                                          const nb::object &computeDTypeObj) {
    return Convolution1d::epilogueAuxInput(
        inputName,
        optionalDataTypeFromPython(computeDTypeObj, "Convolution1d.epilogue_aux_input", "compute_dtype"),
        optionalDataTypeFromPython(outputDTypeObj, "Convolution1d.epilogue_aux_input", "output_dtype"));
}

void applyPythonEpilogueInputs(Convolution1d::Builder &builder, const nb::object &epilogueInputs) {
    if (epilogueInputs.is_none())
        return;
    nb::dict inputsDict = pybind::castOrTypeError<nb::dict>(
        epilogueInputs, "Convolution1d() argument 'epilogue_inputs'", "dict[str, thor.Tensor] or None", false);
    size_t index = 0;
    for (auto item : inputsDict) {
        const string keyContext = "Convolution1d() argument 'epilogue_inputs' key[" + to_string(index) + "]";
        string name = pybind::castOrTypeError<string>(item.first, keyContext, "str", false);
        const string valueContext = "Convolution1d() argument 'epilogue_inputs'[" + name + "]";
        Tensor tensor = pybind::castOrTypeError<Tensor>(item.second, valueContext, "thor.Tensor", false);
        builder.epilogueInput(name, tensor);
        ++index;
    }
}

void applyPythonEpilogue(Convolution1d::Builder &builder, const nb::object &epilogue) {
    if (!epilogue.is_none()) {
        builder.epilogue(pybind::castArgument<ThorImplementation::Expression>(
            epilogue, "Convolution1d", "epilogue", "thor.physical.Expression or None", false));
    }
}

struct PythonPaddingSpec {
    Convolution1dPaddingMode mode = Convolution1dPaddingMode::VALID;
    array<uint32_t, 2> explicitPadding = {0, 0};
};

PythonPaddingSpec paddingFromPython(const nb::object &padding) {
    if (nb::isinstance<nb::str>(padding)) {
        string mode = pybind::castOrTypeError<string>(
            padding, "Convolution1d() argument 'padding'", "'valid', 'same', 'causal', or length-2 sequence[int]", false);
        transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return static_cast<char>(tolower(c)); });
        if (mode == "valid")
            return {Convolution1dPaddingMode::VALID, {0, 0}};
        if (mode == "same" || mode == "same_upper")
            return {Convolution1dPaddingMode::SAME_UPPER, {0, 0}};
        if (mode == "causal")
            return {Convolution1dPaddingMode::CAUSAL, {0, 0}};
        throw nb::value_error(
            "Convolution1d() argument 'padding' must be 'valid', 'same', 'causal', or a length-2 sequence[int].");
    }
    if (!nb::isinstance<nb::sequence>(padding))
        throw nb::type_error("Convolution1d() argument 'padding': expected string or length-2 sequence[int] (left, right).");
    nb::sequence seq = pybind::castOrTypeError<nb::sequence>(
        padding, "Convolution1d() argument 'padding'", "length-2 sequence[int]", false);
    if (nb::len(seq) != 2)
        throw nb::value_error("Convolution1d explicit padding must contain exactly two values ordered as (left, right).");
    return {Convolution1dPaddingMode::EXPLICIT,
            {pybind::castOrTypeError<uint32_t>(seq[0], "Convolution1d() argument 'padding'[0]", "non-negative int", false),
             pybind::castOrTypeError<uint32_t>(seq[1], "Convolution1d() argument 'padding'[1]", "non-negative int", false)}};
}
}  // namespace

void bind_convolution_1d(nb::module_ &m) {
    auto convolution_1d = nb::class_<Convolution1d, TrainableLayer>(m, "Convolution1d");
    convolution_1d.attr("__module__") = "thor.layers";

    convolution_1d.def(
        "__init__",
        [](Convolution1d *self,
           Network &network,
           nb::object featureInput,
           uint32_t numOutputChannels,
           uint32_t filterWidth,
           uint32_t stride,
           nb::object padding,
           std::optional<bool> hasBias,
           nb::object activation,
           shared_ptr<Initializer> weightsInitializer,
           shared_ptr<Initializer> biasesInitializer,
           nb::object epilogue,
           nb::object epilogueInputs,
           uint32_t dilation,
           uint32_t groups,
           DataType computeDataType,
           bool batchNormalization,
           std::optional<double> batchNormalizationExponentialRunningAverageFactor,
           std::optional<double> batchNormalizationEpsilon,
           float dropOut) {
            const bool useRagged = nb::isinstance<RaggedTensor>(featureInput);
            if (!useRagged && !nb::isinstance<Tensor>(featureInput))
                throw nb::type_error("Convolution1d feature_input must be thor.Tensor or thor.RaggedTensor.");
            const PythonPaddingSpec paddingSpec = paddingFromPython(padding);

            Convolution1d::Builder builder;
            builder.network(network);
            if (useRagged)
                builder.featureInput(nb::cast<RaggedTensor>(featureInput));
            else
                builder.featureInput(nb::cast<Tensor>(featureInput));
            builder.numOutputChannels(numOutputChannels)
                .filterWidth(filterWidth)
                .groups(groups)
                .stride(stride)
                .dilation(dilation)
                .computeDataType(computeDataType)
                .hasBias(Thor::PythonBindings::resolveHasBias(hasBias, batchNormalization, "Convolution1d"));
            switch (paddingSpec.mode) {
                case Convolution1dPaddingMode::VALID:
                    builder.validPadding();
                    break;
                case Convolution1dPaddingMode::SAME_UPPER:
                    builder.samePadding();
                    break;
                case Convolution1dPaddingMode::CAUSAL:
                    builder.causalPadding();
                    break;
                case Convolution1dPaddingMode::EXPLICIT:
                    builder.padding(paddingSpec.explicitPadding[0], paddingSpec.explicitPadding[1]);
                    break;
            }
            applyPythonActivation(builder, activation);
            applyPythonEpilogueInputs(builder, epilogueInputs);
            applyPythonEpilogue(builder, epilogue);
            if (weightsInitializer != nullptr)
                builder.weightsInitializer(weightsInitializer);
            if (biasesInitializer != nullptr)
                builder.biasInitializer(biasesInitializer);

            Thor::PythonBindings::applyBatchNormalizationAndDropOut(
                builder, batchNormalization, batchNormalizationExponentialRunningAverageFactor, batchNormalizationEpsilon, dropOut, "Convolution1d",
                !useRagged);

            Convolution1d built = builder.build();
            new (self) Convolution1d(std::move(built));
        },
        "network"_a,
        "feature_input"_a,
        "num_output_channels"_a,
        "filter_width"_a,
        "stride"_a = 1,
        "padding"_a = nb::str("valid"),
        "has_bias"_a.none() = nb::none(),
        "activation"_a.none() = nb::str(DEFAULT_ACTIVATION_SENTINEL),
        "weights_initializer"_a = nb::none(),
        "biases_initializer"_a = nb::none(),
        "epilogue"_a.none() = nb::none(),
        "epilogue_inputs"_a.none() = nb::none(),
        "dilation"_a = 1,
        "groups"_a = 1,
        "compute_data_type"_a = DataType::FP32,
        "batch_normalization"_a = false,
        "batch_normalization_exponential_running_average_factor"_a.none() = nb::none(),
        "batch_normalization_epsilon"_a.none() = nb::none(),
        "drop_out"_a = 0.0f);

    convolution_1d.def_static("epilogue_input",
                              &makePythonEpilogueInput,
                              "output_dtype"_a.none() = nb::none(),
                              "compute_dtype"_a.none() = nb::none());
    convolution_1d.def_static("epilogue_aux_input",
                              &makePythonEpilogueAuxInput,
                              "name"_a,
                              "output_dtype"_a.none() = nb::none(),
                              "compute_dtype"_a.none() = nb::none());
    convolution_1d.def(
        "get_feature_output",
        [](Convolution1d &self) -> nb::object {
            if (std::optional<RaggedTensor> raggedOutput = self.getRaggedFeatureOutput(); raggedOutput.has_value())
                return nb::cast(raggedOutput.value());
            return nb::cast(self.getFeatureOutput().value());
        });
    convolution_1d.def("get_use_ragged", &Convolution1d::getUseRagged);
    convolution_1d.def("get_uses_direct_kernel", &Convolution1d::usesDirectKernel);
    convolution_1d.def("get_contests_direct_kernel", &Convolution1d::contestsDirectKernel);
    convolution_1d.def("get_uses_mixing_gemm", &Convolution1d::usesMixingGemm);
    convolution_1d.def("get_compute_data_type", &Convolution1d::getComputeDataType);

    convolution_1d.attr("__doc__") = R"nbdoc(
        Trainable 1D convolution over a dense ``thor.Tensor`` or a logical ``thor.RaggedTensor``.

        The layer is channels last: a dense input is ``[width, channels]`` per example and
        its output ``[output_width, num_output_channels]``; a ragged input's values are
        ``[max_values_per_row, channels]``.

        Dense inputs retain the existing padding surface: ``"valid"``, ``"same"``
        (SAME_UPPER), ``"causal"``, or an explicit ``(left, right)`` pair. Ragged
        inputs support stride-1 ``"causal"`` convolution, and ``"same"`` for
        channel-mixing (every group count but depthwise) and depthwise convolutions;
        both preserve the exact input row partition while changing the trailing
        channel count.
        Depthwise convolutions (``groups`` equal to the input and output channels) on
        ragged inputs, and on dense inputs at stride 1 with ``"causal"`` or ``"same"``
        padding or, up to 32 taps, at any stride that shares no factor with the
        dilation and any padding of at most the dilated filter's reach, in fp16, bf16
        or fp32 with a pointwise
        activation and epilogue, run on Thor's direct kernels: one launch per
        direction, the bias and activation in the same launch, and no library plan
        selection at placement (``get_uses_direct_kernel()``).
        Ragged channel-mixing convolutions (every group count but depthwise) in fp16,
        bf16 or fp32 run as one GEMM on the packed values and a fold along each row,
        with the bias and a pointwise activation in the fold
        (``get_uses_mixing_gemm()``): the cost follows the active values, there is no
        padded batch and no library plan selection at placement, and fp32 storage
        computes on TensorFloat-32. With groups the GEMM is by group, each group's
        input channels into its own outputs. Such a layer holds its weights as the GEMM
        reads them, ``[input_channels, filter_width * m]`` with ``m =
        num_output_channels / groups``: element ``[ci, k * m + c]`` is tap ``k`` from
        input channel ``ci`` to output channel ``c`` of its group (with one group,
        ``[ci, k * num_output_channels + co]``). A dense layer's weights are channels
        last, ``[num_output_channels, filter_width, input_channels / groups]``; a ragged
        depthwise layer's are ``[channels, 1, filter_width]``.
        The other dense convolutions Thor's kernels hold (groups of up to 16 input and
        16 output channels, a dense convolution of that few among them, and the
        depthwise ones not named above) run each direction on whichever of those
        kernels and cuDNN is the faster on the layer's own shapes, timed once when the
        layer is placed (``get_contests_direct_kernel()``): a training layer may run
        cuDNN's forward with the kernels' backward. Every other convolution runs on
        cuDNN.
        ``compute_data_type=thor.DataType.fp32`` requests strict FP32 convolution
        math. ``thor.DataType.tf32`` explicitly permits TensorFloat-32 execution
        for FP32 input, weight, and output storage.

        ``has_bias`` defaults to a bias, unless ``batch_normalization`` is set.
        ``batch_normalization=True`` follows the layer with a ``BatchNormalization`` and runs the
        layer's activation after the normalization (in its kernels where they can run it): layer,
        normalization, activation. The layer then has no bias (the normalization's shift is the
        bias; ``has_bias=True`` is refused) and takes no epilogue.
        ``batch_normalization_exponential_running_average_factor`` (in (0, 1]) and
        ``batch_normalization_epsilon`` (above 0) are the normalization's; ``None`` is its default.
        ``drop_out`` (0 to 1, default 0: none) follows the layer's output, after the activation and
        the normalization, with a ``DropOut`` of that proportion.
        )nbdoc";
}

#pragma once
// What the transposed convolutions' bindings share (ConvolutionTranspose1d, ConvolutionTranspose2d and
// ConvolutionTranspose3d): the arguments every rank takes the same way, read from Python for the layer `name`.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionTransposeNd.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "Utilities/Expression/Expression.h"
#include "bindings/python/src/core/cast.h"
#include "bindings/python/src/core/layers/learning_layer_options.h"

namespace Thor::PythonBindings::ConvolutionTranspose {

namespace nb = nanobind;

constexpr const char *kDefaultActivationSentinel = "__thor_default_activation__";

inline bool isDefaultActivationSentinel(const nb::object &activation, const std::string &name) {
    if (!nb::isinstance<nb::str>(activation)) {
        return false;
    }
    return castOrTypeError<std::string>(
               activation, name + "() argument 'activation'", "thor.activations.Activation, str sentinel, or None", false) ==
           kDefaultActivationSentinel;
}

template <typename BuilderT>
void applyActivation(BuilderT &builder, const nb::object &activation, const std::string &name) {
    if (isDefaultActivationSentinel(activation, name)) {
        // Leave activation unset so the C++ builder applies the learning-layer default.
        return;
    }
    if (activation.is_none()) {
        builder.noActivation();
        return;
    }
    std::shared_ptr<Activation> activationPtr = castArgument<std::shared_ptr<Activation>>(
        activation, name.c_str(), "activation", "thor.activations.Activation or None", false);
    if (activationPtr == nullptr) {
        builder.noActivation();
    } else {
        builder.activation(activationPtr);
    }
}

inline std::optional<ThorImplementation::DataType> optionalDataType(const nb::object &obj, const char *functionName, const char *argumentName) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    return castArgument<ThorImplementation::DataType>(obj, functionName, argumentName, "thor.DataType or None", false);
}

template <typename BuilderT>
void applyEpilogueInputs(BuilderT &builder, const nb::object &epilogueInputs, const std::string &name) {
    if (epilogueInputs.is_none()) {
        return;
    }
    nb::dict inputsDict =
        castOrTypeError<nb::dict>(epilogueInputs, name + "() argument 'epilogue_inputs'", "dict[str, thor.Tensor] or None", false);
    size_t index = 0;
    for (auto item : inputsDict) {
        const std::string keyContext = name + "() argument 'epilogue_inputs' key[" + std::to_string(index) + "]";
        std::string inputName = castOrTypeError<std::string>(item.first, keyContext, "str", false);
        const std::string valueContext = name + "() argument 'epilogue_inputs'[" + inputName + "]";
        Tensor tensor = castOrTypeError<Tensor>(item.second, valueContext, "thor.Tensor", false);
        builder.epilogueInput(inputName, tensor);
        ++index;
    }
}

template <typename BuilderT>
void applyEpilogue(BuilderT &builder, const nb::object &epilogue, const std::string &name) {
    if (epilogue.is_none()) {
        return;
    }
    builder.epilogue(
        castArgument<ThorImplementation::Expression>(epilogue, name.c_str(), "epilogue", "thor.physical.Expression or None", false));
}

// An int for every axis, or one int an axis (the layer's outermost first): `argument` of at least `minimum`.
inline std::vector<uint32_t> perAxis(const nb::object &value, uint32_t rank, const std::string &name, const std::string &argument, uint32_t minimum) {
    const std::string context = name + "() argument '" + argument + "'";
    const std::string expected = "int or length-" + std::to_string(rank) + " sequence[int]";
    std::vector<uint32_t> values;
    if (nb::isinstance<nb::int_>(value)) {
        values.assign(rank, castOrTypeError<uint32_t>(value, context, expected, false));
    } else {
        if (!nb::isinstance<nb::sequence>(value) || nb::isinstance<nb::str>(value)) {
            throw nb::type_error((context + ": expected " + expected + ".").c_str());
        }
        nb::sequence seq = castOrTypeError<nb::sequence>(value, context, expected, false);
        if (nb::len(seq) != rank) {
            throw nb::value_error((name + " instance: " + argument + " sequence must contain exactly " + std::to_string(rank) + " values.").c_str());
        }
        for (uint32_t axis = 0; axis < rank; ++axis) {
            values.push_back(castOrTypeError<uint32_t>(seq[axis], context + "[" + std::to_string(axis) + "]", "int", false));
        }
    }
    for (uint32_t v : values) {
        if (v < minimum) {
            throw nb::value_error((name + " instance: " + argument + " must be >= " + std::to_string(minimum) + ".").c_str());
        }
    }
    return values;
}

struct PaddingSpec {
    ConvolutionPaddingMode mode = ConvolutionPaddingMode::VALID;
    // (pre, post) an axis, the layer's outermost first.
    std::vector<std::pair<uint32_t, uint32_t>> explicitPadding;
};

// 'valid', 'same', or 2 * rank ints: each axis's pre then post, the layer's outermost axis first (top, bottom, left,
// right at rank 2).
inline PaddingSpec readPadding(const nb::object &value, uint32_t rank, const std::string &name) {
    const std::string context = name + "() argument 'padding'";
    const std::string expected = "'valid', 'same', or length-" + std::to_string(2 * rank) + " sequence[int]";
    PaddingSpec spec;
    spec.explicitPadding.assign(rank, {0u, 0u});
    if (nb::isinstance<nb::str>(value)) {
        std::string mode = castOrTypeError<std::string>(value, context, expected, false);
        std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (mode == "valid") {
            return spec;
        }
        if (mode == "same" || mode == "same_upper") {
            spec.mode = ConvolutionPaddingMode::SAME_UPPER;
            return spec;
        }
        if (mode == "explicit") {
            throw nb::value_error((name + "() padding='explicit' requires concrete padding; pass each axis's (before, after) instead.").c_str());
        }
        throw nb::value_error((context + " must be " + expected + ".").c_str());
    }
    if (!nb::isinstance<nb::sequence>(value)) {
        throw nb::type_error((context + ": expected " + expected + ".").c_str());
    }
    nb::sequence seq = castOrTypeError<nb::sequence>(value, context, expected, false);
    if (nb::len(seq) != 2 * rank) {
        throw nb::value_error(
            (name + " instance: explicit padding must contain exactly " + std::to_string(2 * rank) + " values, each axis's before then after.")
                .c_str());
    }
    spec.mode = ConvolutionPaddingMode::EXPLICIT;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        spec.explicitPadding[axis].first =
            castOrTypeError<uint32_t>(seq[2 * axis], context + "[" + std::to_string(2 * axis) + "]", "non-negative int", false);
        spec.explicitPadding[axis].second =
            castOrTypeError<uint32_t>(seq[2 * axis + 1], context + "[" + std::to_string(2 * axis + 1) + "]", "non-negative int", false);
    }
    return spec;
}

// The checks every rank makes before building, as ValueError: the layer's geometry on this input. `axes` holds each
// axis's filter, stride, dilation and output padding, and the explicit padding where the mode is EXPLICIT.
inline void requireGeometry(const Tensor &featureInput,
                            uint32_t numOutputChannels,
                            uint32_t groups,
                            ThorImplementation::DataType computeDataType,
                            ConvolutionPaddingMode mode,
                            const std::vector<ConvolutionTransposeNd::Axis> &axes,
                            const std::string &name) {
    using DataType = ThorImplementation::DataType;
    const std::vector<uint64_t> dims = featureInput.getDimensions();
    const uint64_t rank = axes.size();
    if (dims.size() != rank + 1) {
        throw nb::value_error((name + " instance: feature_input must be a channels-last tensor of " + std::to_string(rank) +
                               " spatial dimensions and channels (no batch) but tensor format is " + featureInput.getDescriptorString())
                                  .c_str());
    }
    for (uint64_t d : dims) {
        if (d == 0) {
            throw nb::value_error(
                (name + " instance: feature_input dimensions must all be > 0 but tensor format is " + featureInput.getDescriptorString()).c_str());
        }
    }
    if (numOutputChannels == 0) {
        throw nb::value_error((name + " instance: num_output_channels must be > 0.").c_str());
    }
    if (groups == 0 || dims.back() % groups != 0 || numOutputChannels % groups != 0) {
        throw nb::value_error((name + " instance: groups must divide both input and output channels.").c_str());
    }
    if (computeDataType != DataType::FP32 && computeDataType != DataType::TF32) {
        throw nb::value_error((name + " instance: compute_data_type must be thor.DataType.fp32 or thor.DataType.tf32.").c_str());
    }
    if (computeDataType == DataType::TF32 && featureInput.getDataType() != DataType::FP32) {
        throw nb::value_error((name + " instance: TF32 compute requires FP32 input/weights/output storage.").c_str());
    }
    for (uint64_t axis = 0; axis < rank; ++axis) {
        ConvolutionTransposeNd::Axis a = axes[axis];
        if (mode == ConvolutionPaddingMode::SAME_UPPER) {
            if (a.outputPadding != 0) {
                throw nb::value_error((name + " instance: padding='same' takes no output_padding: its output is stride times its input.").c_str());
            }
            ConvolutionTransposeNd::resolveSamePadding(a);
        }
        if (a.outputPadding >= a.stride) {
            throw nb::value_error((name + " instance: output_padding must be less than the stride along its axis.").c_str());
        }
        if (ConvolutionTransposeNd::computeOutputDimension(dims[axis], a) == 0) {
            throw nb::value_error((name + " instance: padding leaves no output along axis " + std::to_string(axis) + ". Input tensor is " +
                                   featureInput.getDescriptorString())
                                      .c_str());
        }
    }
}

// A constructor's work once its rank's own arguments are read: `axes` holds each axis's filter and stride (the layer's
// outermost first). Reads the arguments every rank takes the same way, checks the geometry, and builds the layer.
// applyAxes(builder, axes, mode) calls the rank's builder by its axes' names: filter, stride and dilation; the explicit
// padding where mode is EXPLICIT; the output padding except where mode is SAME_UPPER (which works its own out).
template <typename LayerT, typename ApplyAxes>
LayerT construct(const std::string &name,
                 Network &network,
                 const Tensor &featureInput,
                 uint32_t numOutputChannels,
                 std::vector<ConvolutionTransposeNd::Axis> axes,
                 const nb::object &padding,
                 const nb::object &outputPadding,
                 const nb::object &dilation,
                 std::optional<bool> hasBias,
                 const nb::object &activation,
                 const std::shared_ptr<Initializer> &weightsInitializer,
                 const std::shared_ptr<Initializer> &biasesInitializer,
                 const nb::object &epilogue,
                 const nb::object &epilogueInputs,
                 uint32_t groups,
                 ThorImplementation::DataType computeDataType,
                 bool batchNormalization,
                 std::optional<double> batchNormalizationExponentialRunningAverageFactor,
                 std::optional<double> batchNormalizationEpsilon,
                 float dropOut,
                 ApplyAxes applyAxes) {
    const uint32_t rank = static_cast<uint32_t>(axes.size());
    const std::vector<uint32_t> dilations = perAxis(dilation, rank, name, "dilation", 1);
    const std::vector<uint32_t> outputPaddings = perAxis(outputPadding, rank, name, "output_padding", 0);
    const PaddingSpec paddingSpec = readPadding(padding, rank, name);
    for (uint32_t axis = 0; axis < rank; ++axis) {
        axes[axis].dilation = dilations[axis];
        axes[axis].outputPadding = outputPaddings[axis];
        axes[axis].prePadding = paddingSpec.explicitPadding[axis].first;
        axes[axis].postPadding = paddingSpec.explicitPadding[axis].second;
    }
    requireGeometry(featureInput, numOutputChannels, groups, computeDataType, paddingSpec.mode, axes, name);

    typename LayerT::Builder builder;
    builder.network(network)
        .featureInput(featureInput)
        .numOutputChannels(numOutputChannels)
        .groups(groups)
        .computeDataType(computeDataType)
        .hasBias(resolveHasBias(hasBias, batchNormalization, name));
    applyAxes(builder, axes, paddingSpec.mode);
    if (paddingSpec.mode == ConvolutionPaddingMode::VALID) {
        builder.validPadding();
    } else if (paddingSpec.mode == ConvolutionPaddingMode::SAME_UPPER) {
        builder.samePadding();
    }

    applyActivation(builder, activation, name);
    applyEpilogueInputs(builder, epilogueInputs, name);
    applyEpilogue(builder, epilogue, name);
    if (weightsInitializer != nullptr)
        builder.weightsInitializer(weightsInitializer);
    if (biasesInitializer != nullptr)
        builder.biasInitializer(biasesInitializer);
    applyBatchNormalizationAndDropOut(
        builder, batchNormalization, batchNormalizationExponentialRunningAverageFactor, batchNormalizationEpsilon, dropOut, name);
    return builder.build();
}

}  // namespace Thor::PythonBindings::ConvolutionTranspose

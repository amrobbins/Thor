#pragma once
// The options the convolution bindings share (Convolution1d, Convolution2d, Convolution3d and the transposed
// convolutions): the builders' batchNormalization() and dropOut(), and the bias default that goes with them.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include <optional>
#include <string>

namespace Thor::PythonBindings {

// has_bias as the layer is built: None is the binding's default, a bias unless batch_normalization (the normalization
// removes a bias in front of it, and its shift is the bias). A bias asked for with batch_normalization is refused.
inline bool resolveHasBias(std::optional<bool> hasBias, bool batchNormalization, const std::string &name) {
    if (!hasBias.has_value()) {
        return !batchNormalization;
    }
    if (hasBias.value() && batchNormalization) {
        throw nanobind::value_error(
            (name + " instance: batch_normalization=True takes no bias (has_bias=True): the normalization removes it, and its shift is the bias.")
                .c_str());
    }
    return hasBias.value();
}

// batch_normalization and drop_out onto a builder: the layer, then BatchNormalization, then the layer's activation,
// then DropOut. `denseInput`: the layer's input is a thor.Tensor (a ragged one takes neither).
template <typename BuilderT>
void applyBatchNormalizationAndDropOut(BuilderT &builder,
                                       bool batchNormalization,
                                       std::optional<double> exponentialRunningAverageFactor,
                                       std::optional<double> epsilon,
                                       float dropOut,
                                       const std::string &name,
                                       bool denseInput = true) {
    if (!batchNormalization && (exponentialRunningAverageFactor.has_value() || epsilon.has_value())) {
        throw nanobind::value_error(
            (name + " instance: batch_normalization_exponential_running_average_factor and batch_normalization_epsilon require "
                    "batch_normalization=True.")
                .c_str());
    }
    if (exponentialRunningAverageFactor.has_value() &&
        !(exponentialRunningAverageFactor.value() > 0.0 && exponentialRunningAverageFactor.value() <= 1.0)) {
        throw nanobind::value_error(
            (name + " instance: batch_normalization_exponential_running_average_factor must satisfy 0 < factor <= 1. factor: " +
             std::to_string(exponentialRunningAverageFactor.value()))
                .c_str());
    }
    if (epsilon.has_value() && !(epsilon.value() > 0.0)) {
        throw nanobind::value_error(
            (name + " instance: batch_normalization_epsilon must be > 0. epsilon: " + std::to_string(epsilon.value())).c_str());
    }
    if (!(dropOut >= 0.0f && dropOut <= 1.0f)) {
        throw nanobind::value_error((name + " instance: you must pass 0 <= drop_out <= 1. drop_out: " + std::to_string(dropOut)).c_str());
    }
    if (!denseInput && (batchNormalization || dropOut > 0.0f)) {
        throw nanobind::value_error((name + " instance: batch_normalization and drop_out take a dense thor.Tensor feature_input.").c_str());
    }
    if (batchNormalization) {
        builder.batchNormalization(exponentialRunningAverageFactor, epsilon);
    }
    if (dropOut > 0.0f) {
        builder.dropOut(dropOut);
    }
}

}  // namespace Thor::PythonBindings

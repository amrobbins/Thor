#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <memory>
#include <optional>

#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"

#include "core/binding_types.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;

using namespace Thor;

void bind_batch_normalization(nb::module_ &m) {
    auto batch_normalization = nb::class_<BatchNormalization, TrainableLayer>(m, "BatchNormalization");
    batch_normalization.attr("__module__") = "thor.layers";

    batch_normalization.def(
        "__init__",
        [](BatchNormalization *self,
           Network &network,
           Tensor feature_input,
           float exponential_running_average_factor,
           float epsilon,
           std::shared_ptr<Activation> activation) {
            // EMA factor bounds: (0, 1]
            if (!(exponential_running_average_factor > 0.0f && exponential_running_average_factor <= 1.0f)) {
                string msg =
                    "BatchNormalization instance: exponential_running_average_factor must satisfy "
                    "0 < factor <= 1. factor: " +
                    to_string(exponential_running_average_factor);
                throw nb::value_error(msg.c_str());
            }

            // Epsilon must be positive
            if (!(epsilon > 0.0f)) {
                string msg = "BatchNormalization instance: epsilon must be > 0. epsilon: " + to_string(epsilon);
                throw nb::value_error(msg.c_str());
            }

            BatchNormalization::Builder builder;
            builder.network(network).exponentialRunningAverageFactor(exponential_running_average_factor).epsilon(epsilon);

            builder.featureInput(feature_input);
            if (activation != nullptr)
                builder.activation(activation);  // a non-pointwise activation raises ValueError

            // Move the batchNormalization layer into the pre-allocated but uninitialized memory at self
            new (self) BatchNormalization(std::move(builder.build()));
        },
        "network"_a,
        "feature_input"_a,
        "exponential_running_average_factor"_a = 0.05,
        "epsilon"_a = 0.0001f,
        "activation"_a.none() = nb::none());

    batch_normalization.def(
        "get_feature_output",
        [](BatchNormalization &self) -> Tensor {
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

    batch_normalization.def("get_exponential_running_average_factor", [](BatchNormalization &self) -> std::optional<float> {
        std::optional<double> maybe_eraf = self.getExponentialRunningAverageFactor();
        if (maybe_eraf.has_value())
            return maybe_eraf.value();
        return std::nullopt;
    });

    batch_normalization.def(
        "get_activation",
        [](BatchNormalization &self) -> std::shared_ptr<Activation> { return self.getActivation(); },
        "The activation the layer applies after the normalization, or None.");

    batch_normalization.def("get_epsilon", [](BatchNormalization &self) -> std::optional<float> {
        std::optional<double> maybe_epsilon = self.getEpsilon();
        if (maybe_epsilon.has_value())
            return maybe_epsilon.value();
        return std::nullopt;
    });

    batch_normalization.attr("__doc__") = R"nbdoc(
            Create and attach a BatchNormalization layer to a Network.

            Parameters
            ----------
            network : thor.Network
                Network the layer should be added to.
            feature_input : thor.Tensor
                Input feature tensor for this layer, channels-last: [C], [H, W, C] or
                [D, H, W, C] per example. Each channel (the last axis) is normalized over
                the batch and every spatial position.
            exponential_running_average_factor : float
                Steady-state factor for updating the running mean and variance:
                running = running * (1 - factor) + batch_statistic * factor. Training starts
                with an exact cumulative average (factor 1 / batches seen) until that falls
                below this value. Default 0.05.
            epsilon : float
                Added to the variance before the square root in the normalization; at least
                1e-5. Default 1e-4.
            activation : thor.activations.Activation or None
                Applied to the normalized value in the normalization's own kernels, so the
                layer's output is activation(BN(x)) and no separate activation layer runs.
                Pointwise activations only (Relu, Relu6, Gelu, Swish, Tanh, ...); Softmax
                and the gated linear units raise ValueError. Default None.

            Notes
            -----
            A network placed for inference only folds a BatchNormalization into the
            Convolution1d, Convolution2d or Convolution3d in front of it, where nothing
            else reads the convolution's output and the convolution has no activation
            of its own: the convolution
            computes with a filter and a bias that carry the normalization and runs
            this layer's activation, and this layer runs nothing. The parameters of
            both layers stay as trained; the folded filter and bias are the
            placement's own, recomputed whenever a parameter is loaded or copied in.
            )nbdoc";
}

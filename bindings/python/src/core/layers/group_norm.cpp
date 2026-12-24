#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>
#include <optional>

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;
using namespace Thor;

using DataType = ThorImplementation::DataType;

void bind_group_norm(nb::module_& m) {
    auto group_norm = nb::class_<GroupNorm, TrainableLayer>(m, "GroupNorm");
    group_norm.attr("__module__") = "thor.layers";

    group_norm.def(
        "__init__",
        [](GroupNorm* self,
           Network& network,
           Tensor feature_input,
           uint64_t groups,
           double epsilon,
           DataType parameter_data_type,
           shared_ptr<Initializer> weights_initializer,
           shared_ptr<Initializer> biases_initializer,
           shared_ptr<Optimizer> weights_optimizer,
           shared_ptr<Optimizer> biases_optimizer) {
            if (!(epsilon > 0.0)) {
                throw nb::value_error("GroupNorm: epsilon must be > 0.");
            }
            if (groups == 0) {
                throw nb::value_error("GroupNorm: groups must be >= 1.");
            }

            GroupNorm::Builder builder;
            builder.network(network).featureInput(feature_input).groups(groups).epsilon(epsilon).parameterDataType(parameter_data_type);
            if (weights_initializer != nullptr)
                builder.weightsInitializer(weights_initializer);
            if (biases_initializer != nullptr)
                builder.biasesInitializer(biases_initializer);
            builder.weightsOptimizer(weights_optimizer);
            builder.biasesOptimizer(biases_optimizer);

            new (self) GroupNorm(std::move(builder.build()));
        },
        "network"_a,
        "feature_input"_a,
        "groups"_a,
        "epsilon"_a = 1.0e-5,
        "parameter_data_type"_a = DataType::FP32,
        "weights_initializer"_a.none() = nb::none(),
        "biases_initializer"_a.none() = nb::none(),
        "weights_optimizer"_a.none() = nb::none(),
        "biases_optimizer"_a.none() = nb::none());

    group_norm.def(
        "get_feature_output",
        [](GroupNorm& self) -> Tensor {
            optional<Tensor> maybeFeatureOutput = self.getFeatureOutput();
            return maybeFeatureOutput.value();
        },
        R"nbdoc(Return the output tensor produced by this layer.)nbdoc");

    group_norm.def("get_channel_count", [](GroupNorm& self) { return self.getChannelCount(); });
    group_norm.def("get_group_count", [](GroupNorm& self) { return self.getGroupCount(); });
    group_norm.def("get_epsilon", [](GroupNorm& self) { return self.getEpsilon(); });
    group_norm.def("get_parameter_data_type", [](GroupNorm& self) { return self.getParameterDataType(); });

    group_norm.attr("__doc__") = R"nbdoc(
        Group normalization: each sample's channels are split into ``groups`` groups of neighbouring channels, and
        every group is normalized by its own mean and variance over its channels and all spatial positions, followed
        by a learned per-channel scale and bias. It uses no batch statistics, so training and inference compute the
        same thing at any batch size. ``groups == C`` is instance normalization; ``groups == 1`` normalizes each sample
        over all of its channels and positions.

        Parameters
        ----------
        network : thor.Network
            Network the layer should be added to.
        feature_input : thor.Tensor
            Input feature tensor with channels-last API dimensions [spatial..., C] (fp16, bf16 or fp32). The runtime
            batch dimension is added by stamping. The spatial dimensions may be absent ([C]).
        groups : int
            Number of groups. Must be between 1 and C and divide C.
        epsilon : float, default 1e-5
            Positive numerical-stability epsilon.
        parameter_data_type : thor.DataType, default thor.DataType.fp32
            Data type for scale and bias. Thor requires fp32.
        )nbdoc";
}

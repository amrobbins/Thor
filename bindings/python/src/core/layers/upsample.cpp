#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <utility>
#include <vector>

#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Utility/Upsample.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"

#include "core/binding_types.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;

using namespace Thor;

void bind_upsample(nb::module_ &layers) {
    auto upsample = nb::class_<Upsample, Layer>(layers, "Upsample");
    upsample.attr("__module__") = "thor.layers";

    auto mode_type = nb::enum_<Upsample::Mode>(upsample, "Mode").value("nearest", Upsample::Mode::NEAREST).value("linear", Upsample::Mode::LINEAR);
    mode_type.attr("__qualname__") = "Upsample.Mode";
    upsample.attr("Mode") = mode_type;

    upsample
        .def(
            "__init__",
            [](Upsample *self,
               Network &network,
               Tensor feature_input,
               const std::optional<vector<uint32_t>> &scale,
               const std::optional<vector<uint32_t>> &outputSize,
               Upsample::Mode mode,
               bool alignCorners) {
                if (scale.has_value() == outputSize.has_value()) {
                    throw nb::value_error("Upsample instance: give either scale, a whole factor for each spatial axis, or output_size.");
                }
                Upsample::Builder builder;
                builder.network(network).featureInput(feature_input).mode(mode).alignCorners(alignCorners);
                if (scale.has_value()) {
                    builder.scale(scale.value());
                } else {
                    builder.outputSize(outputSize.value());
                }
                Upsample built = builder.build();
                // Move the layer into the pre-allocated but uninitialized memory at self
                new (self) Upsample(std::move(built));
            },
            "network"_a,
            "feature_input"_a,
            "scale"_a.none() = nb::none(),
            "output_size"_a.none() = nb::none(),
            "mode"_a = Upsample::Mode::NEAREST,
            "align_corners"_a = false,
            R"nbdoc(
Upsampling of a channels-last feature tensor over its spatial axes.

The layer takes its rank from its input: one spatial axis for ``[W, C]``, two
for ``[H, W, C]``, three for ``[D, H, W, C]``. Give one of ``scale`` and
``output_size``.

Parameters
----------
network : thor.Network
    The network to add this layer into.
feature_input : thor.Tensor
    The tensor to upsample, channels-last without the batch: fp32, fp16 or
    bf16.
scale : list[int], optional
    A whole factor for each spatial axis, outermost first.
output_size : list[int], optional
    The output's length along each spatial axis, outermost first. Any, shorter
    than the input's too.
mode : thor.layers.Upsample.Mode, optional
    ``Upsample.Mode.nearest`` (the default) or ``Upsample.Mode.linear``.
align_corners : bool, optional
    With ``Upsample.Mode.linear``, put the first and last output positions on
    the first and last input positions. Defaults to False, half-pixel centres.

Notes
-----
The output is ``[spatial_out..., C]`` (``[N, spatial_out..., C]`` once placed),
of the input's dtype. Nearest repeats the input at
``floor(output * input_size / output_size)``. Linear interpolates between the
two inputs around each output along every axis: bilinear over two axes,
trilinear over three.
)nbdoc")
        .def(
            "get_feature_output",
            [](Upsample &self) -> Tensor {
                std::optional<Tensor> maybeFeatureOutput = self.getFeatureOutput();
                return maybeFeatureOutput.value();
            },
            R"nbdoc(
            Return the output tensor produced by this layer.
            )nbdoc")
        .def("get_output_dimensions", &Upsample::getOutputDimensions)
        .def("get_mode", &Upsample::getMode)
        .def("get_align_corners", &Upsample::getAlignCorners)
        .def("get_spatial_rank", &Upsample::getSpatialRank)
        .def(
            "get_scale", [](const Upsample &self) { return self.getScale(); }, "The factors, of a layer given them; None of one given a size.")
        .def("get_output_size", &Upsample::getOutputSize);
}

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <string>
#include <vector>

#include "DeepLearning/Api/Layers/Layer.h"
#include "DeepLearning/Api/Layers/Utility/Pooling.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"

#include "core/binding_types.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;

using namespace Thor;

namespace {

// The arguments' refusals, by their Python names: an entry for each spatial axis.
void check_pooling_arguments(const Tensor &feature_input,
                             Pooling::Type type,
                             const vector<uint32_t> &window,
                             const vector<uint32_t> &stride,
                             const vector<uint32_t> &paddingBefore,
                             const vector<uint32_t> &paddingAfter) {
    const auto &dims = feature_input.getDimensions();
    const size_t rank = window.size();
    for (const uint64_t d : dims) {
        if (d == 0) {
            string msg = "Pooling instance: feature_input dimensions must all be > 0 but tensor format is " + feature_input.getDescriptorString();
            throw nb::value_error(msg.c_str());
        }
    }
    const DataType dataType = feature_input.getDataType();
    if (dataType != DataType::FP32 && dataType != DataType::FP16 && dataType != DataType::BF16) {
        string msg = "Pooling instance: feature_input must be fp32, fp16 or bf16 but tensor format is " + feature_input.getDescriptorString();
        throw nb::value_error(msg.c_str());
    }
    const auto listed = [&](const char *name, const vector<uint32_t> &values) {
        string msg = string(name) + "=[";
        for (size_t a = 0; a < values.size(); ++a)
            msg += (a == 0 ? "" : ", ") + to_string(values[a]);
        return msg + "]";
    };
    for (size_t a = 0; a < rank; ++a) {
        if (window[a] == 0) {
            string msg = "Pooling instance: every entry of window must be >= 1. " + listed("window", window);
            throw nb::value_error(msg.c_str());
        }
        if (stride[a] == 0) {
            string msg = "Pooling instance: every entry of stride must be >= 1. " + listed("stride", stride);
            throw nb::value_error(msg.c_str());
        }
    }
    if (type != Pooling::Type::AVERAGE && type != Pooling::Type::MAX) {
        string msg = "Pooling instance: invalid pooling type value " + to_string((int)type);
        throw nb::value_error(msg.c_str());
    }
    for (size_t a = 0; a < rank; ++a) {
        // The window fits in the padded input, and none is of padding alone.
        const uint64_t padded = dims[a] + uint64_t(paddingBefore[a]) + uint64_t(paddingAfter[a]);
        if (uint64_t(window[a]) > padded) {
            string msg = "Pooling instance: window[" + to_string(a) + "] " + to_string(window[a]) + " is larger than padded input axis " +
                         to_string(a) + " " + to_string(padded) + ". Input tensor is " + feature_input.getDescriptorString();
            throw nb::value_error(msg.c_str());
        }
        if (paddingBefore[a] >= window[a] || paddingAfter[a] >= window[a]) {
            string msg = "Pooling instance: the padding along axis " + to_string(a) + " (" + to_string(paddingBefore[a]) + " before, " +
                         to_string(paddingAfter[a]) + " after) must be less than window[" + to_string(a) + "] " + to_string(window[a]) +
                         ": a window of padding alone has nothing to pool.";
            throw nb::value_error(msg.c_str());
        }
    }
}

}  // namespace

void bind_pooling(nb::module_ &layers) {
    auto pooling = nb::class_<Pooling, Layer>(layers, "Pooling");
    pooling.attr("__module__") = "thor.layers";

    auto pooling_type = nb::enum_<Pooling::Type>(pooling, "Type").value("average", Pooling::Type::AVERAGE).value("max", Pooling::Type::MAX);
    pooling_type.attr("__qualname__") = "Pooling.Type";
    pooling.attr("Type") = pooling_type;

    pooling
        .def(
            "__init__",
            [](Pooling *self,
               Network &network,
               Tensor feature_input,
               Pooling::Type type,
               const vector<uint32_t> &window,
               const std::optional<vector<uint32_t>> &stride,
               const std::optional<vector<uint32_t>> &padding,
               const std::optional<vector<uint32_t>> &paddingAfter,
               bool samePadding) {
                const size_t rank = window.size();
                if (rank < 1 || rank > 3 || feature_input.getDimensions().size() != rank + 1) {
                    string msg =
                        "Pooling instance: window has an entry for each spatial axis of a channels-last feature_input without batch "
                        "([W, C], [H, W, C] or [D, H, W, C]). window has " +
                        to_string(rank) + " and the tensor format is " + feature_input.getDescriptorString();
                    throw nb::value_error(msg.c_str());
                }
                if ((stride.has_value() && stride->size() != rank) || (padding.has_value() && padding->size() != rank) ||
                    (paddingAfter.has_value() && paddingAfter->size() != rank)) {
                    throw nb::value_error("Pooling instance: stride, padding and padding_after have an entry for each entry of window.");
                }
                if (samePadding && (padding.has_value() || paddingAfter.has_value())) {
                    throw nb::value_error("Pooling instance: same_padding is given without padding and padding_after.");
                }
                if (paddingAfter.has_value() && !padding.has_value()) {
                    throw nb::value_error("Pooling instance: padding_after is given with padding, which is then the padding before.");
                }
                const vector<uint32_t> strides = stride.value_or(vector<uint32_t>(rank, 1));
                vector<uint32_t> before = padding.value_or(vector<uint32_t>(rank, 0));
                vector<uint32_t> after = paddingAfter.value_or(before);
                if (samePadding) {
                    for (size_t a = 0; a < rank; ++a) {
                        if (window[a] == 0 || strides[a] == 0 || feature_input.getDimensions()[a] == 0) continue;  // Refused by name below.
                        Pooling::computeSamePadding(static_cast<uint32_t>(feature_input.getDimensions()[a]), strides[a], window[a], before[a], after[a]);
                    }
                }
                check_pooling_arguments(feature_input, type, window, strides, before, after);

                Pooling::Builder builder;
                builder.network(network).featureInput(feature_input).type(type).window(window).stride(strides).padding(before, after);
                Pooling built = builder.build();
                // Move the pooling layer into the pre-allocated but uninitialized memory at self
                new (self) Pooling(std::move(built));
            },
            "network"_a,
            "feature_input"_a,
            "type"_a,
            "window"_a,
            "stride"_a.none() = nb::none(),
            "padding"_a.none() = nb::none(),
            "padding_after"_a.none() = nb::none(),
            "same_padding"_a = false,

            R"nbdoc(
Max or average pooling of a channels-last feature tensor over its spatial axes.

The layer takes its rank from its input: one spatial axis for ``[W, C]``, two
for ``[H, W, C]``, three for ``[D, H, W, C]``.

Parameters
----------
network : thor.Network
    The network to add this layer into.
feature_input : thor.Tensor
    The tensor to pool, channels-last without the batch.
type : thor.layers.Pooling.Type
    ``Pooling.Type.max`` or ``Pooling.Type.average``.
window : list[int]
    The window along each spatial axis, outermost first. Its length is the
    layer's rank and is one less than the rank of ``feature_input``.
stride : list[int], optional
    The stride along each spatial axis. Defaults to 1 along each.
padding : list[int], optional
    The padding along each spatial axis, on both of its sides unless
    ``padding_after`` is given. Defaults to 0 along each.
padding_after : list[int], optional
    The padding after each spatial axis, ``padding`` then being the padding
    before it.
same_padding : bool, optional
    Pad each axis for ``ceil(input / stride)`` outputs, the odd position of an
    uneven padding after the input. Not with ``padding``.

Notes
-----
The output is ``[spatial_out..., C]`` (``[N, spatial_out..., C]`` once placed),
an axis having the windows that fit in its padded input. Padding is not part of
a window: a maximum is of the input positions inside it, and an average divides
by how many are inside it. Of equal maxima the first in row order takes the
gradient.
)nbdoc")
        .def(
            "get_feature_output",
            [](Pooling &self) -> Tensor {
                std::optional<Tensor> maybeFeatureOutput = self.getFeatureOutput();
                return maybeFeatureOutput.value();
            },
            R"nbdoc(
            Return the output tensor produced by this layer.
            )nbdoc")
        .def("get_output_dimensions", &Pooling::getOutputDimensions)
        .def("get_pooling_type", &Pooling::getPoolingType)
        .def("get_spatial_rank", &Pooling::getSpatialRank)
        .def("get_window", &Pooling::getWindow)
        .def("get_stride", &Pooling::getStride)
        .def("get_padding_before", &Pooling::getPaddingBefore)
        .def("get_padding_after", &Pooling::getPaddingAfter);
}

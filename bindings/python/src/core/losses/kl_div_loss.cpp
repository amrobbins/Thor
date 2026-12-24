#include <nanobind/nanobind.h>
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include <nanobind/stl/optional.h>
#include <optional>

#include "DeepLearning/Api/Layers/Loss/KLDivLoss.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;

using namespace Thor;

using DataType = ThorImplementation::DataType;
using LossShape = Loss::LossShape;

namespace {
void validateReportedLossShape(LossShape reported_loss_shape, const string &loss_name) {
    if (reported_loss_shape != LossShape::NONE && reported_loss_shape != LossShape::BATCH && reported_loss_shape != LossShape::PER_OUTPUT &&
        reported_loss_shape != LossShape::PER_EXAMPLE && reported_loss_shape != LossShape::RAW) {
        string error_message =
            "Invalid value " + to_string((int)reported_loss_shape) + " passed for enum reported_loss_shape to " + loss_name + ".";
        throw nb::value_error(error_message.c_str());
    }
}

void setReportedLossShape(KLDivLoss::Builder &builder, LossShape reported_loss_shape) {
    if (reported_loss_shape == LossShape::NONE) {
        builder.reportsNoLoss();
    } else if (reported_loss_shape == LossShape::BATCH) {
        builder.reportsBatchLoss();
    } else if (reported_loss_shape == LossShape::PER_OUTPUT) {
        builder.reportsPerOutputLoss();
    } else if (reported_loss_shape == LossShape::PER_EXAMPLE) {
        builder.reportsPerExampleLoss();
    } else {
        THOR_THROW_IF_FALSE(reported_loss_shape == LossShape::RAW);
        builder.reportsRawLoss();
    }
}

void validateDistributionLossArguments(const string &loss_name,
                                       Tensor predictions,
                                       Tensor labels,
                                       LossShape reported_loss_shape) {
    if (predictions.getDimensions().size() != 1) {
        string error_message = loss_name + ": predictions must be a 1 dimensional logits tensor but predictions is " +
                               predictions.getDescriptorString();
        throw nb::value_error(error_message.c_str());
    }
    if (labels.getDimensions() != predictions.getDimensions()) {
        string error_message = loss_name + ": labels dimensions " + labels.getDescriptorString() +
                               " must match predictions dimensions " + predictions.getDescriptorString();
        throw nb::value_error(error_message.c_str());
    }
    if (!ThorImplementation::LossDType::isFloatingDType(predictions.getDataType())) {
        string error_message = loss_name + ": predictions must use fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32 dtype";
        throw nb::value_error(error_message.c_str());
    }
    if (!ThorImplementation::LossDType::isFloatingDType(labels.getDataType())) {
        string error_message = loss_name + ": labels must use fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32 dtype";
        throw nb::value_error(error_message.c_str());
    }
    validateReportedLossShape(reported_loss_shape, loss_name);
}
}  // namespace

void bind_kl_div_loss(nb::module_ &losses) {
    auto kl_div_loss = nb::class_<KLDivLoss, Loss>(losses, "KLDivLoss");
    kl_div_loss.attr("__module__") = "thor.losses";

    kl_div_loss.def(
        "__init__",
        [](KLDivLoss *self,
           Network &network,
           Tensor predictions,
           Tensor labels,
           LossShape reported_loss_shape,
           std::optional<float> loss_weight) {
            const string loss_name = "KLDivLoss instance";
            validateDistributionLossArguments(loss_name, predictions, labels, reported_loss_shape);

            KLDivLoss::Builder builder;
            builder.network(network).predictions(predictions).labels(labels)
                .lossWeight(loss_weight.value_or(1.0f));
            setReportedLossShape(builder, reported_loss_shape);
            KLDivLoss built = builder.build();

            new (self) KLDivLoss(std::move(built));
        },
        "network"_a,
        "predictions"_a,
        "labels"_a,
        "reported_loss_shape"_a = LossShape::BATCH,
        nb::kw_only(),
        "loss_weight"_a.none() = nb::none(),
        R"nbdoc(Construct a KL divergence loss.)nbdoc");

    kl_div_loss.attr("__doc__") = R"nbdoc(
KL divergence from target distribution to model distribution.

The predictions tensor contains unnormalized logits and the labels tensor contains
a dense target distribution with the same class dimension. The raw loss is:

    target * (log(target) - log_softmax(logits))

Zero target entries contribute zero to the loss. The gradient assumes targets are
normalized distributions.
)nbdoc";
}

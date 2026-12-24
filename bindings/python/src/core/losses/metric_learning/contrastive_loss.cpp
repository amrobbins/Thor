#include <nanobind/nanobind.h>
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"
#include <nanobind/stl/optional.h>
#include <optional>

#include "DeepLearning/Api/Layers/Loss/ContrastiveLoss.h"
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

void setReportedLossShape(ContrastiveLoss::Builder &builder, LossShape reported_loss_shape) {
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

bool isBinaryLabelDType(DataType dtype) {
    return dtype == DataType::BOOLEAN || dtype == DataType::UINT8 || dtype == DataType::UINT16 || dtype == DataType::UINT32 ||
           ThorImplementation::LossDType::isFloatingDType(dtype);
}

void validateContrastiveLossArguments(const string &loss_name,
                                      Tensor predictions,
                                      Tensor labels,
                                      float margin,
                                      LossShape reported_loss_shape) {
    if (predictions.getDimensions().empty()) {
        string error_message = loss_name + ": predictions must have at least one non-batch dimension";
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
    if (!isBinaryLabelDType(labels.getDataType())) {
        string error_message = loss_name + ": labels must use bool, uint8, uint16, uint32, fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32 dtype";
        throw nb::value_error(error_message.c_str());
    }
    if (margin <= 0.0f) {
        string error_message = loss_name + ": margin must be greater than zero";
        throw nb::value_error(error_message.c_str());
    }
    validateReportedLossShape(reported_loss_shape, loss_name);
}
}  // namespace

void bind_contrastive_loss(nb::module_ &losses) {
    auto contrastive_loss = nb::class_<ContrastiveLoss, Loss>(losses, "ContrastiveLoss");
    contrastive_loss.attr("__module__") = "thor.losses.metric_learning";

    contrastive_loss.def(
        "__init__",
        [](ContrastiveLoss *self,
           Network &network,
           Tensor predictions,
           Tensor labels,
           float margin,
           LossShape reported_loss_shape,
           std::optional<float> loss_weight) {
            const string loss_name = "ContrastiveLoss instance";
            validateContrastiveLossArguments(loss_name, predictions, labels, margin, reported_loss_shape);

            ContrastiveLoss::Builder builder;
            builder.network(network).predictions(predictions).labels(labels).margin(margin)
                .lossWeight(loss_weight.value_or(1.0f));
            setReportedLossShape(builder, reported_loss_shape);
            ContrastiveLoss built = builder.build();

            new (self) ContrastiveLoss(std::move(built));
        },
        "network"_a,
        "predictions"_a,
        "labels"_a,
        "margin"_a = 1.0f,
        "reported_loss_shape"_a = LossShape::BATCH,
        nb::kw_only(),
        "loss_weight"_a.none() = nb::none(),
        R"nbdoc(Construct a distance-based contrastive loss.)nbdoc");

    contrastive_loss.def_prop_ro("margin", &ContrastiveLoss::getMargin);

    contrastive_loss.attr("__doc__") = R"nbdoc(
Distance-based contrastive loss.

The predictions tensor contains pair distances and the labels tensor contains binary pair labels.
Labels greater than 0.5 are treated as positive/similar pairs. The raw loss is:

    distance ** 2                         if label > 0.5
    max(margin - distance, 0) ** 2        otherwise

The predictions tensor is expected to contain non-negative distances; Thor does not clamp it.
)nbdoc";
}

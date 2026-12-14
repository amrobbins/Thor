#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>

#include <utility>

#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "Utilities/Expression/DynamicExpression.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;

using namespace Thor;
using DataType = ThorImplementation::DataType;
using DynamicExpression = ThorImplementation::DynamicExpression;

void bind_custom_loss(nb::module_& losses) {
    auto custom_loss = nb::class_<CustomLoss, Loss>(losses, "CustomLoss");
    custom_loss.attr("__module__") = "thor.losses";

    custom_loss.def(
        "__init__",
        [](CustomLoss* self,
           Network& network,
           DynamicExpression loss_expression,
           Tensor predictions,
           Tensor labels,
           DataType loss_data_type,
           Loss::LossShape reported_loss_shape,
           const std::string& predictions_name,
           const std::string& labels_name,
           const std::string& loss_name,
           std::optional<DynamicExpression> gradient_expression,
           std::optional<float> loss_weight,
           bool uses_batch_validity,
           bool requires_full_batch) {
            CustomLoss::Builder builder;
            builder.network(network)
                .lossExpression(std::move(loss_expression))
                .predictions(std::move(predictions))
                .labels(std::move(labels))
                .predictionsName(predictions_name)
                .labelsName(labels_name)
                .lossName(loss_name)
                .lossDataType(loss_data_type)
                .lossWeight(loss_weight.value_or(1.0f));
            if (gradient_expression.has_value())
                builder.gradientExpression(std::move(gradient_expression.value()));
            if (uses_batch_validity)
                builder.usesBatchValidity();
            if (requires_full_batch)
                builder.requiresFullBatch();

            switch (reported_loss_shape) {
                case Loss::LossShape::NONE:
                    builder.reportsNoLoss();
                    break;
                case Loss::LossShape::BATCH:
                    builder.reportsBatchLoss();
                    break;
                case Loss::LossShape::PER_EXAMPLE:
                    builder.reportsPerExampleLoss();
                    break;
                case Loss::LossShape::PER_OUTPUT:
                    builder.reportsPerOutputLoss();
                    break;
                case Loss::LossShape::RAW:
                    builder.reportsRawLoss();
                    break;
                default:
                    throw nb::value_error("CustomLoss instance: unsupported reported_loss_shape");
            }

            CustomLoss built = builder.build();
            new (self) CustomLoss(std::move(built));
        },
        "network"_a,
        "loss_expression"_a,
        "predictions"_a,
        "labels"_a,
        "loss_data_type"_a = DataType::FP32,
        "reported_loss_shape"_a = Loss::LossShape::BATCH,
        "predictions_name"_a = "predictions",
        "labels_name"_a = "labels",
        "loss_name"_a = "loss",
        nb::kw_only(),
        "gradient_expression"_a.none() = nb::none(),
        "loss_weight"_a.none() = nb::none(),
        "uses_batch_validity"_a = false,
        "requires_full_batch"_a = false,
        R"nbdoc(Construct an expression-backed CustomLoss.)nbdoc");

    custom_loss.def_prop_ro("predictions_name", &CustomLoss::getPredictionsName);
    custom_loss.def_prop_ro("labels_name", &CustomLoss::getLabelsName);
    custom_loss.def_prop_ro("loss_name", &CustomLoss::getLossName);
    custom_loss.def_prop_ro("uses_batch_validity", &CustomLoss::usesBatchValidity);
    custom_loss.def_prop_ro("requires_full_batch", &CustomLoss::requiresFullBatch);

    custom_loss.attr("__doc__") = R"nbdoc(
Expression-backed custom loss.

The gradient is derived by autodiff from the loss expression. Pass ``gradient_expression`` only for a loss whose
intended gradient is not the derivative of its loss expression, or whose ops autodiff cannot differentiate (for
example a CudaKernelExpression without a backward kernel).

A CUDA-backed loss does not need a separate CudaKernelLoss type. Build a CudaKernelExpression for the raw loss (and, if
its kernel has no backward, another for dLoss/dPredictions), convert with ``as_dynamic_expression()``, and pass them
here. The same Network-level CUDA-kernel source inspection and save/load key policy applies.

Parameters
----------
network : thor.Network
loss_expression : thor.physical.DynamicExpression
    Expression that maps predictions and labels to a raw per-example loss tensor.
predictions : thor.Tensor
labels : thor.Tensor
loss_data_type : thor.DataType, default thor.DataType.FP32
reported_loss_shape : thor.losses.Loss.LossShape, default LossShape.batch
    Use ``LossShape.none`` to keep the raw training objective without exposing a report tensor.
predictions_name : str, default "predictions"
labels_name : str, default "labels"
loss_name : str, default "loss"
gradient_expression : thor.physical.DynamicExpression or None, default None
    Replaces the derived gradient: maps predictions and labels to dLoss/dPredictions as the output
    ``<predictions_name>_grad``, whose descriptor must match predictions. Thor applies the loss weight and loss scaling.
loss_weight : float or None, default None
uses_batch_validity : bool, default False
    Declares that the loss expression (and a supplied gradient expression) consume runtime batch validity. Thor currently supplies it through
    ``thor.BATCH_VALIDITY_MASK_NAME`` as an FP32 prefix mask.
requires_full_batch : bool, default False
    Rejects partial-tail submissions for a batch-coupled loss that does not implement masked semantics.
)nbdoc";
}

#include "DeepLearning/Implementation/Layers/Loss/BoxIouLossExpression.h"

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ThorImplementation {
namespace {

// The kernel's constant, computed in float as it is there.
constexpr float kPi = 3.141592653589793238462643383279502884f;
constexpr float kCiouScale = 4.0f / (kPi * kPi);

// The kernel's dmin / dmax: the first operand on a tie, with the whole derivative.
Expression firstOnTieMin(const Expression& a, const Expression& b) { return Expression::where(a <= b, a, b); }
Expression firstOnTieMax(const Expression& a, const Expression& b) { return Expression::where(a >= b, a, b); }
Expression positiveLength(const Expression& hi, const Expression& lo) { return firstOnTieMax(hi - lo, Expression(0.0)); }
Expression square(const Expression& value) { return value * value; }

struct Box {
    Expression x1;
    Expression y1;
    Expression x2;
    Expression y2;
};

// Coordinate c of every box: a view of the [..., 4] tensor with the box axis dropped ([batch, 1] for [batch, 4]).
Box columns(const Expression& boxes, const std::vector<uint64_t>& boxDims) {
    std::vector<uint64_t> viewDims;
    std::vector<uint64_t> viewStrides;
    if (boxDims.size() == 2) {
        viewDims = {boxDims[0], 1};
        viewStrides = {4, 4};
    } else if (boxDims.size() == 3) {
        viewDims = {boxDims[0], boxDims[1]};
        viewStrides = {4 * boxDims[1], 4};
    } else {
        throw std::runtime_error("BoxIouLoss boxes must have physical dimensions [batch, 4] or [batch, boxes, 4].");
    }
    if (boxDims.back() != 4)
        throw std::runtime_error("BoxIouLoss boxes must have physical dimensions [batch, 4] or [batch, boxes, 4].");
    return Box{boxes.stridedView(viewDims, viewStrides, 0),
               boxes.stridedView(viewDims, viewStrides, 1),
               boxes.stridedView(viewDims, viewStrides, 2),
               boxes.stridedView(viewDims, viewStrides, 3)};
}

Expression boxIouLoss(BoxIouExpressionKind kind, const Box& p, const Box& t, double eps) {
    const Expression e(eps);
    const Expression pW = positiveLength(p.x2, p.x1);
    const Expression pH = positiveLength(p.y2, p.y1);
    const Expression tW = positiveLength(t.x2, t.x1);
    const Expression tH = positiveLength(t.y2, t.y1);
    const Expression pArea = pW * pH;
    const Expression tArea = tW * tH;

    const Expression interW = positiveLength(firstOnTieMin(p.x2, t.x2), firstOnTieMax(p.x1, t.x1));
    const Expression interH = positiveLength(firstOnTieMin(p.y2, t.y2), firstOnTieMax(p.y1, t.y1));
    const Expression interArea = interW * interH;
    const Expression unionArea = firstOnTieMax(pArea + tArea - interArea, e);
    const Expression iou = interArea / (unionArea + e);

    Expression loss = Expression(1.0) - iou;
    if (kind == BoxIouExpressionKind::IOU)
        return loss;

    const Expression enclosingW = positiveLength(firstOnTieMax(p.x2, t.x2), firstOnTieMin(p.x1, t.x1));
    const Expression enclosingH = positiveLength(firstOnTieMax(p.y2, t.y2), firstOnTieMin(p.y1, t.y1));
    if (kind == BoxIouExpressionKind::GIOU) {
        const Expression enclosingArea = firstOnTieMax(enclosingW * enclosingH, e);
        return loss + (enclosingArea - unionArea) / (enclosingArea + e);
    }

    const Expression enclosingDiagSq = firstOnTieMax(square(enclosingW) + square(enclosingH) + e, e);
    const Expression centerDistanceSq =
        (square((p.x1 + p.x2) - (t.x1 + t.x2)) + square((p.y1 + p.y2) - (t.y1 + t.y2))) * Expression(0.25);
    loss = loss + centerDistanceSq / enclosingDiagSq;
    if (kind == BoxIouExpressionKind::DIOU)
        return loss;

    const Expression v = square((tW / (tH + e)).atan() - (pW / (pH + e)).atan()) * Expression(static_cast<double>(kCiouScale));
    const Expression alpha = v / ((Expression(1.0) - iou) + v + e);
    return loss + alpha * v;
}

}  // namespace

DynamicExpression boxIouLossExpression(BoxIouExpressionKind kind,
                                       float eps,
                                       std::string predictionsName,
                                       std::string labelsName,
                                       std::string lossName,
                                       DataType lossDataType) {
    if (!(eps > 0.0f))
        throw std::invalid_argument("BoxIouLoss eps must be positive.");
    std::vector<std::string> inputNames{predictionsName, labelsName};
    std::vector<std::string> outputNames{lossName};
    return DynamicExpression(
        std::move(inputNames),
        std::move(outputNames),
        [kind, eps, predictionsName, labelsName, lossName, lossDataType](
            const DynamicExpression::TensorMap& inputs, const DynamicExpression::TensorMap& outputs, Stream& stream) {
            const Tensor& predictions = inputs.at(predictionsName);
            const Tensor& labels = inputs.at(labelsName);
            const std::vector<uint64_t> boxDims = predictions.getDimensions();
            if (labels.getDimensions() != boxDims)
                throw std::runtime_error("BoxIouLoss labels dimensions must match predictions dimensions.");

            // The inputs keep their storage dtype: the coordinate views then read the box tensors themselves. Declared
            // FP32, a 16-bit input is a promoted value, which a view cannot alias, so each input was first converted
            // to an FP32 copy in a stage of its own (zip 2333: three stages, 3-5x the kernel's time for FP16 / BF16).
            // The arithmetic is FP32 either way (the pointwise compute policy, and the loss's compute dtype below).
            const Expression p = Expression::input(predictionsName);
            const Expression t = Expression::input(labelsName);
            // eps is a float in the kernel: the same value here.
            const Expression loss = boxIouLoss(kind, columns(p, boxDims), columns(t, boxDims), static_cast<double>(eps))
                                        .withComputeDType(DataType::FP32)
                                        .withOutputDType(lossDataType);
            const PhysicalOutputs physical = Expression::outputs({{lossName, loss}}).physicalOutputs();
            return DynamicExpressionBuild{
                .equation = std::make_shared<FusedEquation>(FusedEquation::compile(physical, stream.getGpuNum())),
                .stamp_inputs = {{predictionsName, predictions}, {labelsName, labels}},
                .tensor_scalar_inputs = {},
                .preallocated_outputs = outputs,
            };
        });
}

}  // namespace ThorImplementation

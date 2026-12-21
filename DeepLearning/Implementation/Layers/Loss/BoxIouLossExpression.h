#pragma once

#include "Utilities/Expression/DynamicExpression.h"

#include <string>

namespace ThorImplementation {

enum class BoxIouExpressionKind { IOU = 0, GIOU = 1, DIOU = 2, CIOU = 3 };

// The box IoU losses as an expression: one loss a box, for predictions and labels of physical dimensions [batch, 4]
// (loss [batch, 1]) or [batch, boxes, 4] (loss [batch, boxes]), boxes as [x1, y1, x2, y2], stored in any floating dtype
// (FP32, FP16, BF16, FP8). Every value is computed in FP32; the loss is stored in lossDataType. The gradient is
// AutoDiff's (CustomLoss derives it). The API IoULoss / GIoULoss / DIoULoss / CIoULoss stamp a CustomLoss with it.
//
// It is the formula of the BoxIoU kernel it replaced (BoxIouLoss.cu, deleted in patch 2339), step for step, including
// that kernel's ties: its min and max returned their first operand on a tie, so the first operand took the whole
// derivative. They are written here as where(a <= b, a, b) and where(a >= b, a, b), whose gradient goes to the branch
// taken, not min / max (which split a tie's gradient).
DynamicExpression boxIouLossExpression(BoxIouExpressionKind kind,
                                       float eps,
                                       std::string predictionsName = "predictions",
                                       std::string labelsName = "labels",
                                       std::string lossName = "loss",
                                       DataType lossDataType = DataType::FP32);

}  // namespace ThorImplementation

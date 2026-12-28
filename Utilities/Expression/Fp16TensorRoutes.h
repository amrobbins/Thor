#pragma once

// Which quantizations and routes are tensor-scaled FP16's (Fp16TensorScale.h) rather than block-scaled FP8's. They share
// FP8_QUANTIZE_BLOCKS and its routes (ExprOp.h) and are told apart by their element type: a quantization and its copy
// of FP16, and a copy's scale of UINT32 (a Fp16TensorScale::Scale) where an FP8 copy's block scales are UINT8.

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// Expression::quantizeFp16TensorScaled.
[[nodiscard]] inline bool isFp16TensorQuantization(const ExprNode& node) {
    return isFp8QuantizeBlocksOp(node.op) && node.output_dtype == DataType::FP16;
}
// A quantization of FP8 blocks (Expression::quantizeFp8Blocks).
[[nodiscard]] inline bool isFp8BlockQuantization(const ExprNode& node) { return isFp8QuantizeBlocksOp(node.op) && !isFp16TensorQuantization(node); }

// The copy of a tensor-scaled FP16 quantization, or its scale.
[[nodiscard]] inline bool isFp16TensorCopyRoute(const ExprNode& node) {
    return isFp8BlockRouteOp(node.op) && !isFp8BlockScalesRouteOp(node.op) && node.output_dtype == DataType::FP16;
}
[[nodiscard]] inline bool isFp16TensorScaleRoute(const ExprNode& node) {
    return isFp8BlockScalesRouteOp(node.op) && node.output_dtype == DataType::UINT32;
}
[[nodiscard]] inline bool isFp16TensorRoute(const ExprNode& node) { return isFp16TensorCopyRoute(node) || isFp16TensorScaleRoute(node); }

}  // namespace ThorImplementation

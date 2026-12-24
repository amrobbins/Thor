#pragma once

#include "Utilities/Expression/DynamicExpression.h"

#include <cstdint>
#include <string>

namespace Thor {

// feature_output = LayerNorm(feature_input) * scale + bias on dense tensors: every element of the input but its trailing
// `hidden` picks a row to normalize. The scale and bias inputs are FP32: [hidden], one row for all (LayerNorm's parameters), or
// [batch, ...] with `hidden` values a sample (AdaptiveLayerNorm's). One stage forward, and one backward.
[[nodiscard]] ThorImplementation::DynamicExpression denseLayerNormExpression(const std::string& scale, const std::string& bias, uint64_t hidden, double epsilon);

}  // namespace Thor

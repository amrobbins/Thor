#pragma once

#include "DeepLearning/Api/Layers/Layer.h"
#include "Utilities/Expression/Expression.h"

#include <memory>

namespace Thor {

// The input an expression of one feature input names it by: the placed tensor, batch first.
inline constexpr const char* kFeatureInputName = "feature_input";

// The physical layer of an API layer that is an expression of its one feature input (kFeatureInputName), with no
// parameters: `output` is its one output.
std::shared_ptr<ThorImplementation::Layer> stampFeatureExpression(const Layer& layer,
                                                                 const ThorImplementation::Expression& output,
                                                                 const ThorImplementation::TensorPlacement& placement,
                                                                 bool inferenceOnly);

}  // namespace Thor

#pragma once

// AutoDiff's forward dims pass: every forward node's dims from the forward inputs' dims, for a shape-specialized
// backward. The leaves are its own (tensor inputs by name, scalars {1}); every other op takes the shared rule
// (inferNodeOutputDims, ExprShapeRules.h). Also used by inferOutputDims (ExprShapeRules.h) and
// sinkReshapesBelowPointwiseOps (ReshapeSinking.h); not part of Thor's API.

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation::autodiff_detail {

// Each forward node's dims, indexed by node; empty when forward_input_dims is absent (a shape-deferred backward).
[[nodiscard]] std::vector<std::vector<uint64_t>> inferForwardNodeDims(
    const PhysicalExpression& forward_expr,
    const std::optional<std::unordered_map<std::string, std::vector<uint64_t>>>& forward_input_dims);

}  // namespace ThorImplementation::autodiff_detail

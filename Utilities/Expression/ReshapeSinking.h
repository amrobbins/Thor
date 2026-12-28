#pragma once

// Moves reshapes below pointwise ops: op(reshape(a), b) becomes reshape(op(a, reshape(b))), where every non-scalar
// operand has the reshape's shape. A layer that computes its output folded to [rows, features] and reshapes it to the
// public shape can then write its epilogue against the public shape: a pointwise epilogue ends up on the fold again,
// where an add of a tensor of the output's shape lowers into the GEMM's beta path, while an epilogue that uses axes
// stops the move and runs on the public shape. Shapes are needed, so this runs where a layer builds its expression,
// with its stamp inputs, before the expression is compiled: the forward compile and the backward autodiff builds both
// see the moved reshapes.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// outputs with the reshapes moved, or outputs itself when nothing moves. input_dims names every tensor input's dims
// (scalars need none). Unchanged too when they can't be inferred (an input missing from input_dims), for a conditional
// expression, or for one that names a retained forward node (direct_conv1d_fold_preactivation_node, pool_places_node).
[[nodiscard]] PhysicalOutputs sinkReshapesBelowPointwiseOps(
    const PhysicalOutputs& outputs, const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims);

// The same, with each input's dims taken from a layer's stamp input tensors.
[[nodiscard]] PhysicalOutputs sinkReshapesBelowPointwiseOps(const PhysicalOutputs& outputs,
                                                            const std::unordered_map<std::string, Tensor>& stamp_inputs);

// For an expression a user wrote that Thor compiles itself (DynamicExpression::fromExpressionDefinition, a Python
// CustomLayer whose build() returns expressions): sinkReshapesBelowPointwiseOps where the move can pay, that is when the
// expression has a matmul (MATMUL or GEMM), whose GEMM can then take a pointwise op the move brings back onto its
// output, such as `+ residual` or an activation. Otherwise outputs itself, and so for a ragged expression (one with a
// RAGGED_VALUEWISE_EXTENT): no ragged user graph has been run through the move, so it is compiled as written.
[[nodiscard]] PhysicalOutputs sinkReshapesInUserExpression(
    const PhysicalOutputs& outputs, const std::unordered_map<std::string, std::vector<uint64_t>>& input_dims);

// The same, with each input's dims taken from the stamp input tensors.
[[nodiscard]] PhysicalOutputs sinkReshapesInUserExpression(const PhysicalOutputs& outputs,
                                                           const std::unordered_map<std::string, Tensor>& stamp_inputs);

}  // namespace ThorImplementation

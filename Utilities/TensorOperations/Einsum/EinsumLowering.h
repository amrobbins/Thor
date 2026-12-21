#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumPlanner.h"

#include <cstdint>
#include <vector>

namespace ThorImplementation {

// An einsum plan lowered into Expression primitives: Expression::matmul for GEMM and batched GEMM contractions,
// reduce_sum for independent sums, FP32 pair products, stridedView for permutations and repeated-label diagonals,
// unsqueeze / reshape for axis alignment.
struct EinsumLowering {
    Expression expression;
    EinsumExecutionPath execution_path = EinsumExecutionPath::GENERIC;
    EinsumGenericExecutionReason generic_execution_reason = EinsumGenericExecutionReason::NONE;
    bool uses_strided_batched_gemm = false;
};

// Lowers a planned einsum over operand Expressions of the given dimensions (one per plan input, in order) to an
// Expression whose value is the einsum's result in outputDType. Einsum::stamp calls it with Expression::input operands;
// the Expression::einsum expansion will call it with the einsum node's operand subexpressions. Each operand is taken as
// a dense row-major value of its dimensions: the lowering's strided views (permutations, repeated-label diagonals)
// are strides into that layout.
// forceGenericReference selects the whole-equation broadcast product and sum (Einsum::stampGenericReference).
[[nodiscard]] EinsumLowering lowerEinsumPlan(const EinsumPlan& plan,
                                             const std::vector<Expression>& operands,
                                             const std::vector<std::vector<uint64_t>>& operandDimensions,
                                             DataType outputDType,
                                             bool forceGenericReference = false);

}  // namespace ThorImplementation

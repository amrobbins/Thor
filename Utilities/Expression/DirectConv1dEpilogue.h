#pragma once

#include <optional>
#include <string>
#include <variant>

#include "Utilities/Expression/DirectConv1dSource.h"
#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// The epilogue of a DIRECT_CONV1D node is an expression of one input, named kDirectConv1dEpilogueInput: z, the
// convolution plus the bias, in FP32. It runs in the convolution's kernel, so it must be pointwise: arithmetic,
// comparisons, logic, where, min / max, casts and the unary math functions, of z and constants only (no other inputs,
// no shapes, no reductions or other stages, no stochastic rounding). Its value is converted to the output dtype by the
// kernel's store.
inline constexpr const char* kDirectConv1dEpilogueInput = "z";

// Whether op may be part of an epilogue a direct kernel runs (above): pointwise arithmetic, comparisons, logic, where,
// min / max, casts and the unary math functions, an input and a constant. The FP8 block store's producer
// (Fp8BlockStoreStage.h) is held to the same list.
[[nodiscard]] bool isDirectKernelEpilogueOp(ExprOp op);

// What ExprNode::direct_conv1d_epilogue stores for `epilogue`: the JSON of its ExpressionDefinition (one output, "y").
// Empty when the epilogue is z itself. Throws std::invalid_argument for an epilogue the kernel cannot run.
[[nodiscard]] std::string directConv1dEpilogueJson(const Expression& epilogue);

// The bias of a DIRECT_CONV1D node: a tensor of the given dtype, read per output channel, or a constant (0: none).
using DirectConv1dBias = std::variant<DataType, double>;

// The kernel epilogue for a stored epilogue (empty: none) and a bias: z = {acc} + bias, then the epilogue's statements
// and result, written by the fused-kernel emitter. A bias tensor is channel operand 0 and the epilogue's bias operand.
// For the backward kernels, the derivative d result / d z comes from AutoDiff of the epilogue, written the same way
// (empty without an epilogue: the derivative is 1). result_derivative, the same from the stored result, is set where
// that derivative reads the result and not z (tanh), for max(z, 0), which then takes 0 at z == 0 (AutoDiff: 0.5), and for
// the activations whose result gives it (AutoDiff.h, GradientAtResult: ReLU6, hard tanh, ELU) where every dtype the result
// may be stored in holds their constants exactly (6, 1; not a hard tanh's 0.3).
[[nodiscard]] DirectConv1d::Epilogue directConv1dKernelEpilogue(const std::string& epilogue_json, const DirectConv1dBias& bias);
// The same from the epilogue expression itself.
[[nodiscard]] DirectConv1d::Epilogue directConv1dKernelEpilogue(const Expression& epilogue, const DirectConv1dBias& bias);

// Whether a fold with this epilogue must keep its pre-activation for its backward: the epilogue has a derivative that its
// result does not give (GELU, swish, ...). Where this is false the backward reads the fold's output, or nothing.
[[nodiscard]] bool directConv1dFoldBackwardNeedsPreactivation(const std::string& epilogue_json, const DirectConv1dBias& bias);

}  // namespace ThorImplementation

#pragma once

#include "Utilities/Expression/DynamicExpression.h"

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ThorImplementation {

// A loss's gradient with respect to its input `inputName` is the output `<inputName>_grad`, whether autodiff derives it
// from the loss expression or a gradient expression supplied in its place computes it.
inline std::string lossGradientName(const std::string& inputName) { return inputName + "_grad"; }

// The gradient of a loss expression's output, summed over its elements, with respect to each of `wrtInputNames`, derived
// by autodiff: outputs `<input>_grad`, each stored in gradientDTypes.at(<input>_grad) and scaled by the loss scaling
// factor. Every computed value the derivative reads (a reduction, a softmax, ...) is recomputed from the loss's inputs in
// the same graph, so the gradient runs on its own, without the loss's forward plan. A conditional loss gives a conditional
// gradient that evaluates the same predicate.
//
// Throws, naming the op, when the loss uses an op whose derivative needs state that only a separate forward execution
// keeps (reduce min/max, RMSNorm, LayerNorm, attention, fused GEMM epilogues) or that autodiff does not differentiate;
// such a loss supplies its gradient expression instead.
DynamicExpression autodiffLossGradientExpression(DynamicExpression lossExpression,
                                                 std::vector<std::string> wrtInputNames,
                                                 std::unordered_map<std::string, DataType> gradientDTypes,
                                                 std::string what);

// The loss expression's outputs together with those gradients, as one expression: values both use are computed once, and
// outputs of the same shape come out of one kernel.
DynamicExpression autodiffLossAndGradientExpression(DynamicExpression lossExpression,
                                                    std::vector<std::string> wrtInputNames,
                                                    std::unordered_map<std::string, DataType> gradientDTypes,
                                                    std::string what);

// A supplied gradient expression (d loss / d input, output `<input>_grad`) scaled by the loss scaling factor, each output
// stored in gradientDTypes.at(name), the same contract as a derived gradient.
DynamicExpression scaledSuppliedLossGradientExpression(DynamicExpression gradientExpression,
                                                       std::unordered_map<std::string, DataType> gradientDTypes,
                                                       std::string what);

// `loss` and `gradient`, built from the same inputs, as one build whose equation computes both outputs, or nullopt when
// they can't share a graph: alternate execution variants, conditional outputs, or the two builds binding the same name to
// different tensors or tensor scalars.
std::optional<DynamicExpressionBuild> combineLossAndGradientBuilds(DynamicExpressionBuild loss,
                                                                    DynamicExpressionBuild gradient,
                                                                    const DynamicExpression::TensorMap& outputs,
                                                                    int gpuNum);

}  // namespace ThorImplementation

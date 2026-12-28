#include "DeepLearning/Implementation/Layers/Loss/LossGradientExpression.h"

#include "DeepLearning/Implementation/Layers/Loss/WeightedLossExpression.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>

using namespace std;

namespace ThorImplementation {
namespace {

using ShapeMap = unordered_map<string, vector<uint64_t>>;

set<string> tensorInputNames(const PhysicalExpression& expr) {
    set<string> names;
    for (const NamedInput& input : expr.inputs) {
        if (input.kind == NamedInput::Kind::Tensor)
            names.insert(input.name);
    }
    return names;
}

// Each of these backward ops reads state that its forward op keeps in a separate forward execution (reduce min/max
// winners, normalization statistics, attention softmax state), which a self-contained gradient graph cannot link.
void requireSelfContainedBackward(const PhysicalExpression& backward, const string& what) {
    for (const ExprNode& node : backward.nodes) {
        switch (node.op) {
            case ExprOp::REDUCE_MIN_BACKWARD:
            case ExprOp::REDUCE_MAX_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            case ExprOp::SCAN_MIN_BACKWARD:
            case ExprOp::SCAN_MAX_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            case ExprOp::RMSNORM_BACKWARD_X:
            case ExprOp::RMSNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_X:
            case ExprOp::LAYERNORM_BACKWARD_SCALE:
            case ExprOp::LAYERNORM_BACKWARD_BIAS:
            case ExprOp::ATTENTION_BACKWARD_Q:
            case ExprOp::ATTENTION_BACKWARD_K:
            case ExprOp::ATTENTION_BACKWARD_V:
            case ExprOp::ATTENTION_BACKWARD_BIAS:
                throw runtime_error(what + " cannot derive its gradient by autodiff: the derivative uses " + opName(node.op) +
                                    ", which needs state kept by a separate forward execution. Supply a gradient expression.");
            default:
                break;
        }
    }
}

// The loss outputs (when includeLoss) and the gradients, for one graph without a graph-level conditional.
Outputs deriveFlat(const PhysicalOutputs& loss,
                   const vector<string>& lossOutputNames,
                   const vector<string>& wrtInputNames,
                   const ShapeMap& inputDims,
                   const unordered_map<string, DataType>& gradientDTypes,
                   bool includeLoss,
                   const string& what) {
    if (!loss.expr)
        throw runtime_error(what + " loss expression has no graph to differentiate.");
    const set<string> inputs = tensorInputNames(*loss.expr);
    vector<string> active;
    for (const string& name : wrtInputNames) {
        if (inputs.contains(name))
            active.push_back(name);
    }

    BackwardBuildResult backward;
    if (!active.empty()) {
        ShapeMap dims;
        for (const string& name : inputs) {
            auto it = inputDims.find(name);
            if (it != inputDims.end())
                dims.emplace(it->first, it->second);
        }
        backward = buildBackwardOutputsWithForwardValueRequirements(loss, active, nullopt, dims);
        if (!backward.outputs.expr)
            throw runtime_error(what + " autodiff produced no gradient graph.");
        requireSelfContainedBackward(*backward.outputs.expr, what);
    }

    // The forward values the derivative reads, named by the backward inputs that stand for them, imported together with
    // the loss outputs so a value both use is one node.
    PhysicalOutputs forward = loss;
    for (const ForwardValueRequirement& requirement : backward.forward_value_requirements) {
        if (requirement.kind != ForwardValueRequirementKind::NodeOutput || !requirement.conditional_branch_path.empty() ||
            requirement.forward_node_index >= loss.expr->nodes.size()) {
            throw runtime_error(what + " cannot derive its gradient by autodiff: the derivative needs state kept by a separate "
                                       "forward execution. Supply a gradient expression.");
        }
        forward.outputs.push_back(NamedOutput{.name = requirement.backward_input_name,
                                              .node_idx = requirement.forward_node_index,
                                              .materialization = {}});
    }
    const Outputs forwardValues = Outputs::fromPhysicalOutputs(forward);
    optional<Outputs> gradients;
    if (!active.empty())
        gradients = Outputs::fromPhysicalOutputs(backward.outputs);

    vector<pair<string, Expression>> named;
    if (includeLoss) {
        for (const string& name : lossOutputNames)
            named.emplace_back(name, forwardValues.outputExpression(name));
    }
    for (const string& wrtName : wrtInputNames) {
        const string gradientName = lossGradientName(wrtName);
        auto dtypeIt = gradientDTypes.find(gradientName);
        if (dtypeIt == gradientDTypes.end())
            throw runtime_error(what + " has no storage dtype for gradient '" + gradientName + "'.");

        const Expression gradient = [&]() {
            if (find(active.begin(), active.end(), wrtName) == active.end()) {
                // The loss (or this branch of it) does not read the input: its gradient is zero, as autodiff writes it.
                return Expression::input(wrtName) * Expression(0.0);
            }
            Expression derived = gradients->outputExpression(gradientName);
            for (const ForwardValueRequirement& requirement : backward.forward_value_requirements) {
                if (derived.getInputNames().contains(requirement.backward_input_name)) {
                    derived = derived.substituteInput(requirement.backward_input_name,
                                                      forwardValues.outputExpression(requirement.backward_input_name));
                }
            }
            // A loss linear in the input has a constant gradient, which reads nothing. Reading the input ties the
            // gradient's shape to the input's at every batch size (and a non-finite input still gives a non-finite
            // gradient).
            if (!derived.getInputNames().contains(wrtName))
                derived = derived + Expression::input(wrtName) * Expression(0.0);
            return derived;
        }();
        named.emplace_back(gradientName, gradient.withOutputDType(dtypeIt->second));
    }
    return Expression::outputs(named);
}

Outputs derive(const PhysicalOutputs& loss,
               const vector<string>& lossOutputNames,
               const vector<string>& wrtInputNames,
               const ShapeMap& inputDims,
               const unordered_map<string, DataType>& gradientDTypes,
               bool includeLoss,
               const string& what) {
    if (!loss.isConditional())
        return deriveFlat(loss, lossOutputNames, wrtInputNames, inputDims, gradientDTypes, includeLoss, what);
    if (!loss.conditional)
        throw runtime_error(what + " conditional loss is missing its conditional payload.");
    // Each branch's gradient, under the same predicate, evaluated again from the inputs.
    const PhysicalConditionalOutputs& conditional = *loss.conditional;
    if (conditional.predicate.outputs.size() != 1)
        throw runtime_error(what + " conditional loss must have exactly one predicate output.");
    const Expression predicate = Outputs::fromPhysicalOutputs(conditional.predicate).outputExpression(0);
    return Outputs::conditional(
        predicate,
        derive(conditional.then_branch, lossOutputNames, wrtInputNames, inputDims, gradientDTypes, includeLoss, what),
        derive(conditional.else_branch, lossOutputNames, wrtInputNames, inputDims, gradientDTypes, includeLoss, what));
}

DynamicExpression derivedExpression(DynamicExpression lossExpression,
                                    vector<string> wrtInputNames,
                                    unordered_map<string, DataType> gradientDTypes,
                                    string what,
                                    bool includeLoss) {
    if (wrtInputNames.empty())
        throw invalid_argument(what + " autodiff requires at least one differentiable input.");
    set<string> seen;
    vector<string> expectedOutputs;
    if (includeLoss)
        expectedOutputs = lossExpression.getExpectedOutputNames();
    for (const string& name : wrtInputNames) {
        if (!seen.insert(name).second)
            throw invalid_argument(what + " differentiable input '" + name + "' is listed twice.");
        if (!gradientDTypes.contains(lossGradientName(name)))
            throw invalid_argument(what + " has no storage dtype for gradient '" + lossGradientName(name) + "'.");
        expectedOutputs.push_back(lossGradientName(name));
    }
    if (includeLoss && lossExpression.getExpectedOutputNames().empty())
        expectedOutputs.clear();  // The loss does not declare its outputs, so neither does the combined expression.

    vector<string> expectedInputs = lossExpression.getExpectedInputNames();
    return DynamicExpression(
        std::move(expectedInputs),
        std::move(expectedOutputs),
        [lossExpression = std::move(lossExpression),
         wrtInputNames = std::move(wrtInputNames),
         gradientDTypes = std::move(gradientDTypes),
         what = std::move(what),
         includeLoss](const DynamicExpression::TensorMap& inputs, const DynamicExpression::TensorMap& outputs, Stream& stream) {
            DynamicExpressionBuild loss = lossExpression.build(inputs, {}, stream);
            if (!loss.equation)
                throw runtime_error(what + " loss expression built no equation.");
            if (!loss.execution_variants.empty() || loss.evaluation_variant_id.has_value()) {
                throw runtime_error(what + " cannot derive its gradient by autodiff from a loss expression with alternate "
                                           "execution variants. Supply a gradient expression.");
            }

            ShapeMap inputDims;
            for (const auto& [name, tensor] : loss.stamp_inputs)
                inputDims.emplace(name, tensor.getDimensions());
            // The forward graph with every dtype resolved for these inputs: what a training backward differentiates.
            const PhysicalOutputs resolved =
                loss.equation->physicalOutputsForTrainingBackward(loss.stamp_inputs, loss.tensor_scalar_inputs);
            vector<string> lossOutputNames;
            for (const NamedOutput& output : resolved.outputs)
                lossOutputNames.push_back(output.name);

            const PhysicalOutputs derived =
                derive(resolved, lossOutputNames, wrtInputNames, inputDims, gradientDTypes, includeLoss, what).physicalOutputs();
            if (!derived.expr)
                throw runtime_error(what + " autodiff produced an empty graph.");

            // A gradient need not read every loss input (a linear loss's gradient is a constant), and an equation takes
            // only the inputs it reads.
            const set<string> readInputs = tensorInputNames(*derived.expr);
            DynamicExpression::TensorMap stampInputs;
            for (auto& [name, tensor] : loss.stamp_inputs) {
                if (readInputs.contains(name))
                    stampInputs.emplace(name, tensor);
            }
            set<string> readScalars;
            for (const NamedInput& input : derived.expr->inputs) {
                if (input.kind != NamedInput::Kind::Tensor)
                    readScalars.insert(input.name);
            }
            unordered_map<string, TensorScalarBinding> tensorScalarInputs;
            for (auto& [name, binding] : loss.tensor_scalar_inputs) {
                if (readScalars.contains(name))
                    tensorScalarInputs.emplace(name, binding);
            }

            return DynamicExpressionBuild{
                .equation = make_shared<FusedEquation>(FusedEquation::compile(derived, stream.getGpuNum())),
                .stamp_inputs = std::move(stampInputs),
                .tensor_scalar_inputs = std::move(tensorScalarInputs),
                .preallocated_outputs = outputs,
                .requested_output_shapes = includeLoss ? std::move(loss.requested_output_shapes) : ShapeMap{},
                .pre_forward_hook = std::move(loss.pre_forward_hook),
                .pre_forward_only_inputs = std::move(loss.pre_forward_only_inputs),
            };
        });
}

}  // namespace

DynamicExpression autodiffLossGradientExpression(DynamicExpression lossExpression,
                                                 vector<string> wrtInputNames,
                                                 unordered_map<string, DataType> gradientDTypes,
                                                 string what) {
    return derivedExpression(
        std::move(lossExpression), std::move(wrtInputNames), std::move(gradientDTypes), std::move(what), false);
}

DynamicExpression autodiffLossAndGradientExpression(DynamicExpression lossExpression,
                                                    vector<string> wrtInputNames,
                                                    unordered_map<string, DataType> gradientDTypes,
                                                    string what) {
    return derivedExpression(
        std::move(lossExpression), std::move(wrtInputNames), std::move(gradientDTypes), std::move(what), true);
}

DynamicExpression suppliedLossGradientExpression(DynamicExpression gradientExpression,
                                                       unordered_map<string, DataType> gradientDTypes,
                                                       string what) {
    // A supplied expression is used as it is, but where it writes an output in another dtype than the gradient's:
    // a loss's own gradient expression is written in its predictions' dtype, and an FP8 prediction's gradient is BF16
    // (gradientDataTypeOf). That output is stored in the gradient's dtype, once.
    return DynamicExpression(
        gradientExpression.getExpectedInputNames(),
        gradientExpression.getExpectedOutputNames(),
        [gradientExpression, gradientDTypes = std::move(gradientDTypes), what = std::move(what)](
            const DynamicExpression::TensorMap& inputs, const DynamicExpression::TensorMap& outputs, Stream& stream) {
            DynamicExpressionBuild build = gradientExpression.build(inputs, outputs, stream);
            const PhysicalOutputs& raw = build.equation->physicalOutputs();
            bool differs = raw.isConditional();
            for (const NamedOutput& output : raw.outputs) {
                const auto wanted = gradientDTypes.find(output.name);
                if (differs || wanted == gradientDTypes.end() || raw.expr == nullptr || output.node_idx >= raw.expr->nodes.size()) continue;
                const std::optional<DataType>& has = raw.expr->nodes[output.node_idx].output_dtype;
                differs = has.has_value() && has.value() != wanted->second;
            }
            if (!differs) return build;
            const PhysicalOutputs cast = detail::transformDynamicExpressionOutputsRecursively(
                raw,
                [&](const string& outputName, const Expression& value) {
                    const auto wanted = gradientDTypes.find(outputName);
                    return wanted == gradientDTypes.end() ? value : value.withOutputDType(wanted->second);
                },
                what);
            return DynamicExpressionBuild{
                .equation = std::make_shared<FusedEquation>(FusedEquation::compile(cast, stream.getGpuNum())),
                .stamp_inputs = std::move(build.stamp_inputs),
                .tensor_scalar_inputs = std::move(build.tensor_scalar_inputs),
                .preallocated_outputs = outputs,
                .requested_output_shapes = std::move(build.requested_output_shapes),
                .pre_forward_hook = std::move(build.pre_forward_hook),
                .pre_forward_only_inputs = std::move(build.pre_forward_only_inputs),
            };
        });
}

optional<DynamicExpressionBuild> combineLossAndGradientBuilds(DynamicExpressionBuild loss,
                                                               DynamicExpressionBuild gradient,
                                                               const DynamicExpression::TensorMap& outputs,
                                                               int gpuNum) {
    for (const DynamicExpressionBuild* build : {&loss, &gradient}) {
        if (!build->equation || !build->execution_variants.empty() || build->evaluation_variant_id.has_value() ||
            build->equation->physicalOutputs().isConditional())
            return nullopt;
    }

    auto mergeTensors = [](DynamicExpression::TensorMap& into, const DynamicExpression::TensorMap& from) {
        for (const auto& [name, tensor] : from) {
            auto [it, inserted] = into.emplace(name, tensor);
            if (!inserted && !(it->second == tensor))
                return false;
        }
        return true;
    };
    DynamicExpression::TensorMap stampInputs = std::move(loss.stamp_inputs);
    DynamicExpression::TensorMap preForwardOnlyInputs = std::move(loss.pre_forward_only_inputs);
    if (!mergeTensors(stampInputs, gradient.stamp_inputs) ||
        !mergeTensors(preForwardOnlyInputs, gradient.pre_forward_only_inputs))
        return nullopt;
    for (const auto& [name, tensor] : preForwardOnlyInputs) {
        (void)tensor;
        if (stampInputs.contains(name))
            return nullopt;
    }

    unordered_map<string, TensorScalarBinding> tensorScalarInputs = std::move(loss.tensor_scalar_inputs);
    for (auto& [name, binding] : gradient.tensor_scalar_inputs) {
        if (!tensorScalarInputs.emplace(name, binding).second)
            return nullopt;
    }

    ShapeMap requestedOutputShapes = std::move(loss.requested_output_shapes);
    for (auto& [name, shape] : gradient.requested_output_shapes)
        requestedOutputShapes.emplace(name, shape);

    function<void(Stream&)> preForwardHook;
    if (loss.pre_forward_hook && gradient.pre_forward_hook) {
        preForwardHook = [lossHook = std::move(loss.pre_forward_hook),
                          gradientHook = std::move(gradient.pre_forward_hook)](Stream& stream) {
            lossHook(stream);
            gradientHook(stream);
        };
    } else {
        preForwardHook = loss.pre_forward_hook ? std::move(loss.pre_forward_hook) : std::move(gradient.pre_forward_hook);
    }

    const PhysicalOutputs combined = Outputs::combine({Outputs::fromPhysicalOutputs(loss.equation->physicalOutputs()),
                                                       Outputs::fromPhysicalOutputs(gradient.equation->physicalOutputs())})
                                         .physicalOutputs();
    return DynamicExpressionBuild{
        .equation = make_shared<FusedEquation>(FusedEquation::compile(combined, gpuNum)),
        .stamp_inputs = std::move(stampInputs),
        .tensor_scalar_inputs = std::move(tensorScalarInputs),
        .preallocated_outputs = outputs,
        .requested_output_shapes = std::move(requestedOutputShapes),
        .pre_forward_hook = std::move(preForwardHook),
        .pre_forward_only_inputs = std::move(preForwardOnlyInputs),
    };
}

}  // namespace ThorImplementation

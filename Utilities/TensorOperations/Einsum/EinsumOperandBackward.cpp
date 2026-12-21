#include "Utilities/TensorOperations/Einsum/EinsumOperandBackward.h"

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ThorImplementation {
namespace {

void require(bool condition, const char* what) {
    if (!condition) {
        throw std::logic_error(std::string("Einsum operand backward: ") + what);
    }
}

uint64_t checkedMultiply(uint64_t lhs, uint64_t rhs, const char* what) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::overflow_error(std::string("Einsum operand backward ") + what + " overflows uint64_t.");
    }
    return lhs * rhs;
}

uint64_t mergeBroadcastDimension(uint64_t current, uint64_t incoming) {
    if (current == 0 || current == incoming) {
        return incoming;
    }
    if (current == 1) {
        return incoming;
    }
    if (incoming == 1) {
        return current;
    }
    throw std::logic_error("Einsum backward contraction inputs are not broadcast-compatible.");
}

// The layout the stamped tensors have: the equation's axes, after the layer's batch axis when there is one.
struct PhysicalLayout {
    std::optional<uint64_t> batchCapacity;

    [[nodiscard]] uint64_t axisOffset() const { return batchCapacity.has_value() ? 1 : 0; }

    [[nodiscard]] std::vector<uint64_t> dimensions(const std::vector<uint64_t>& featureDimensions) const {
        if (!batchCapacity.has_value()) return featureDimensions;
        return EinsumLayerBatchContract::prependBatchDimension(batchCapacity.value(), featureDimensions);
    }

    [[nodiscard]] std::vector<int32_t> labels(const std::vector<int32_t>& featureLabels) const {
        if (!batchCapacity.has_value()) return featureLabels;
        return EinsumLayerBatchContract::prependImplicitBatchLabel(featureLabels);
    }
};

std::vector<Tensor> contractionInputs(const EinsumOperandBackwardPlan& gradient,
                                      const Tensor& outputGradient,
                                      const std::vector<Tensor>& operands) {
    std::vector<Tensor> inputs;
    inputs.reserve(1 + gradient.contraction.other_operand_indices.size());
    inputs.push_back(outputGradient);
    for (uint32_t operandIndex : gradient.contraction.other_operand_indices) {
        require(operandIndex < operands.size(), "an other operand index is out of range.");
        inputs.push_back(operands[operandIndex]);
    }
    return inputs;
}

ResolvedEinsumEquation contractionEquation(const EinsumLayerBackwardPlan& plan,
                                           const EinsumOperandBackwardPlan& gradient,
                                           const PhysicalLayout& layout,
                                           const std::vector<Tensor>& inputs) {
    std::vector<std::vector<int32_t>> inputLabels;
    inputLabels.reserve(inputs.size());
    inputLabels.push_back(layout.labels(gradient.contraction.upstream_gradient_feature_labels));
    for (const std::vector<int32_t>& labels : gradient.contraction.other_operand_feature_axis_labels) {
        inputLabels.push_back(layout.labels(labels));
    }
    require(inputs.size() == inputLabels.size(), "the contraction's inputs do not match its planned labels.");

    ResolvedEinsumEquation resolved;
    resolved.inputs.reserve(inputs.size());
    if (plan.feature_equation.label_dimensions.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::logic_error("Einsum operand backward cannot allocate an internal batch label id.");
    }
    // The implicit batch label (-1 in the plan) becomes the first id past the equation's labels.
    const int32_t batchLabel = static_cast<int32_t>(plan.feature_equation.label_dimensions.size());
    resolved.label_dimensions.resize(plan.feature_equation.label_dimensions.size() + (layout.batchCapacity.has_value() ? 1 : 0),
                                     0);
    auto physicalLabel = [batchLabel](int32_t label) -> int32_t {
        return EinsumLayerBatchContract::isImplicitBatchLabel(label) ? batchLabel : label;
    };

    for (size_t inputIndex = 0; inputIndex < inputs.size(); ++inputIndex) {
        const std::vector<uint64_t>& dimensions = inputs[inputIndex].getDimensions();
        std::vector<int32_t> plannedLabels = inputLabels[inputIndex];
        // A scalar einsum's result, and so dOutput, is stored as {1} (Einsum::stamp): it has no label, so it gets one of
        // its own, of extent 1, which the contraction sums away.
        if (plannedLabels.empty() && dimensions == std::vector<uint64_t>{1}) {
            plannedLabels.push_back(static_cast<int32_t>(resolved.label_dimensions.size()));
            resolved.label_dimensions.push_back(0);
        }
        require(dimensions.size() == plannedLabels.size(), "a contraction input's rank differs from its labels.");

        ResolvedEinsumOperand operand;
        operand.axis_labels.reserve(plannedLabels.size());
        for (size_t axis = 0; axis < plannedLabels.size(); ++axis) {
            const int32_t label = physicalLabel(plannedLabels[axis]);
            require(label >= 0 && static_cast<size_t>(label) < resolved.label_dimensions.size(), "a label is out of range.");
            operand.axis_labels.push_back(label);
            resolved.label_dimensions[label] = mergeBroadcastDimension(resolved.label_dimensions[label], dimensions[axis]);
        }
        resolved.inputs.push_back(std::move(operand));
    }

    for (int32_t label : layout.labels(gradient.contraction.output_feature_labels)) {
        resolved.output_labels.push_back(physicalLabel(label));
    }
    resolved.output_dimensions = layout.dimensions(gradient.contraction.output_feature_dimensions);
    require(resolved.output_labels.size() == resolved.output_dimensions.size(), "the contraction output's rank differs from its labels.");
    for (size_t axis = 0; axis < resolved.output_labels.size(); ++axis) {
        const int32_t label = resolved.output_labels[axis];
        require(label >= 0 && static_cast<size_t>(label) < resolved.label_dimensions.size(), "an output label is out of range.");
        require(resolved.label_dimensions[label] == resolved.output_dimensions[axis], "an output dimension differs from its label's.");
    }

    std::unordered_set<int32_t> outputLabels(resolved.output_labels.begin(), resolved.output_labels.end());
    std::unordered_set<int32_t> recordedReductions;
    for (const ResolvedEinsumOperand& operand : resolved.inputs) {
        for (int32_t label : operand.axis_labels) {
            if (outputLabels.count(label) == 0 && recordedReductions.insert(label).second) {
                resolved.reduction_labels.push_back(label);
            }
        }
    }
    resolved.explicit_output = true;
    return resolved;
}

std::vector<uint64_t> diagonalViewStrides(const EinsumLayerBackwardPlan& plan,
                                          const EinsumOperandBackwardPlan& gradient,
                                          const PhysicalLayout& layout) {
    require(gradient.operand_index < plan.feature_equation.inputs.size(), "the operand index is out of range.");
    const std::vector<int32_t>& targetAxisLabels = plan.feature_equation.inputs[gradient.operand_index].axis_labels;
    require(targetAxisLabels.size() == gradient.final_feature_dimensions.size(), "the operand's labels differ from its rank.");

    const std::vector<uint64_t> denseDimensions = layout.dimensions(gradient.final_feature_dimensions);
    std::vector<uint64_t> denseStrides(denseDimensions.size(), 1);
    for (int64_t axis = static_cast<int64_t>(denseDimensions.size()) - 2; axis >= 0; --axis) {
        denseStrides[axis] = checkedMultiply(denseStrides[axis + 1], denseDimensions[axis + 1], "dense gradient stride");
    }

    const uint64_t offset = layout.axisOffset();
    std::vector<uint64_t> viewStrides;
    viewStrides.reserve(gradient.target_unique_feature_labels.size() + offset);
    if (offset == 1) {
        viewStrides.push_back(denseStrides[0]);
    }
    for (int32_t label : gradient.target_unique_feature_labels) {
        uint64_t stride = 0;
        for (size_t featureAxis = 0; featureAxis < targetAxisLabels.size(); ++featureAxis) {
            if (targetAxisLabels[featureAxis] != label) {
                continue;
            }
            const uint64_t addend = denseStrides[featureAxis + offset];
            if (stride > std::numeric_limits<uint64_t>::max() - addend) {
                throw std::overflow_error("Einsum operand backward diagonal view stride overflows uint64_t.");
            }
            stride += addend;
        }
        require(stride != 0, "a diagonal label has no axis.");
        viewStrides.push_back(stride);
    }
    return viewStrides;
}

std::shared_ptr<StampedExecutionPlan> stampPostprocess(const EinsumLayerBackwardPlan& plan,
                                                       const EinsumOperandBackwardPlan& gradient,
                                                       const PhysicalLayout& layout,
                                                       const Tensor& rawGradient,
                                                       const Tensor& finalGradient,
                                                       Stream& stream) {
    constexpr const char* kRawGradientName = "raw_gradient";
    constexpr const char* kFinalGradientName = "operand_gradient";
    const uint64_t offset = layout.axisOffset();

    Expression current = Expression::input(kRawGradientName, rawGradient.getDataType(), rawGradient.getDataType());

    if (!gradient.broadcast_reductions.empty()) {
        std::vector<uint64_t> reductionAxes;
        reductionAxes.reserve(gradient.broadcast_reductions.size());
        for (const EinsumBackwardBroadcastReductionPlan& reduction : gradient.broadcast_reductions) {
            reductionAxes.push_back(static_cast<uint64_t>(reduction.contraction_output_feature_axis) + offset);
        }
        current = current.reduce_sum(reductionAxes, {}, DataType::FP32);
    }

    if (!gradient.missing_axis_expansions.empty()) {
        std::vector<uint64_t> unsqueezeAxes;
        unsqueezeAxes.reserve(gradient.missing_axis_expansions.size());
        for (const EinsumBackwardMissingAxisExpansionPlan& expansion : gradient.missing_axis_expansions) {
            unsqueezeAxes.push_back(static_cast<uint64_t>(expansion.target_unique_feature_axis) + offset);
        }
        current = current.unsqueeze(unsqueezeAxes);
    }

    if (!gradient.existing_axis_expansions.empty() || !gradient.missing_axis_expansions.empty()) {
        current = current.broadcastTo(layout.dimensions(gradient.target_unique_feature_dimensions));
    }

    if (!gradient.diagonal_scatters.empty()) {
        current = current.stridedViewBackward(layout.dimensions(gradient.final_feature_dimensions),
                                              layout.dimensions(gradient.target_unique_feature_dimensions),
                                              diagonalViewStrides(plan, gradient, layout),
                                              0);
    }
    current = current.withOutputDType(finalGradient.getDataType());

    FusedEquation equation = FusedEquation::compile(Expression::outputs({{kFinalGradientName, current}}).physicalOutputs(),
                                                    finalGradient.getPlacement().getDeviceNum());
    std::unordered_map<std::string, Tensor> inputs{{kRawGradientName, rawGradient}};
    std::unordered_map<std::string, Tensor> outputs{{kFinalGradientName, finalGradient}};
    StampedExecutionPlan stamped = equation.stamp(inputs, stream, {}, outputs);
    require(stamped.output(kFinalGradientName) == finalGradient, "the post-processing plan did not write the gradient tensor.");
    return std::make_shared<StampedExecutionPlan>(std::move(stamped));
}

}  // namespace

bool StampedEinsumOperandBackward::needsPostprocess(const EinsumOperandBackwardPlan& gradient) {
    return !gradient.broadcast_reductions.empty() || !gradient.existing_axis_expansions.empty() ||
           !gradient.missing_axis_expansions.empty() || !gradient.diagonal_scatters.empty();
}

std::shared_ptr<StampedEinsumOperandBackward> StampedEinsumOperandBackward::stamp(const EinsumLayerBackwardPlan& plan,
                                                                                  uint32_t operandIndex,
                                                                                  std::optional<uint64_t> leadingBatchCapacity,
                                                                                  const Tensor& outputGradient,
                                                                                  const std::vector<Tensor>& operands,
                                                                                  const Tensor& operandGradient,
                                                                                  Stream& stream) {
    require(operandIndex < plan.operand_gradients.size(), "the operand index is out of range.");
    require(operands.size() == plan.operand_gradients.size(), "the operand count differs from the plan's.");
    const EinsumOperandBackwardPlan& gradient = plan.operand_gradients[operandIndex];
    require(gradient.operand_index == operandIndex, "the plan's gradients are out of order.");
    require(operandGradient.getDimensions() == operands[operandIndex].getDimensions(),
            "the gradient tensor's dimensions differ from the operand's.");

    const PhysicalLayout layout{leadingBatchCapacity};
    std::vector<Tensor> inputs = contractionInputs(gradient, outputGradient, operands);
    const ResolvedEinsumEquation equation = contractionEquation(plan, gradient, layout, inputs);

    const bool postprocessRequired = needsPostprocess(gradient);
    Tensor contractionOutput =
        postprocessRequired
            ? Tensor(operandGradient.getPlacement(), TensorDescriptor(operandGradient.getDataType(), equation.output_dimensions))
            : operandGradient;

    std::shared_ptr<StampedEinsum> contraction = Einsum::stampResolvedEquation(equation, inputs, contractionOutput, stream);
    require(contraction != nullptr, "the gradient contraction did not stamp.");
    require(contraction->getOutputTensor() == contractionOutput, "the gradient contraction did not write its output tensor.");

    std::shared_ptr<StampedExecutionPlan> postprocess;
    if (postprocessRequired) {
        postprocess = stampPostprocess(plan, gradient, layout, contractionOutput, operandGradient, stream);
    }
    return std::shared_ptr<StampedEinsumOperandBackward>(
        new StampedEinsumOperandBackward(std::move(contraction), std::move(postprocess)));
}

void StampedEinsumOperandBackward::privatizeScratchForGraphCapture() const {
    contraction->privatizeScratchForGraphCapture();
    if (postprocess != nullptr) {
        postprocess->privatizeScratchForGraphCapture();
    }
}

void StampedEinsumOperandBackward::runOn(Stream& runStream) const {
    contraction->runOn(runStream);
    if (postprocess != nullptr) {
        postprocess->runOn(runStream);
    }
}

}  // namespace ThorImplementation

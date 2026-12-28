#include "Utilities/Expression/EinsumStage.h"

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumBackwardPlanner.h"
#include "Utilities/TensorOperations/Einsum/EinsumOperandBackward.h"
#include "Utilities/TensorOperations/Einsum/EinsumShape.h"

namespace ThorImplementation {
namespace {

bool isEinsumStorageDType(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16; }

std::string dtypeName(DataType dtype) { return TensorDescriptor::getElementTypeName(dtype); }

// A plan that writes source, converted, into destination.
std::shared_ptr<StampedExecutionPlan> stampConversion(const Tensor& source, const Tensor& destination, const Stream& stream) {
    const Expression converted = Expression::input("x", source.getDataType(), source.getDataType()).cast(destination.getDataType());
    FusedEquation equation =
        FusedEquation::compile(Expression::outputs({{"y", converted}}).physicalOutputs(), destination.getPlacement().getDeviceNum());
    StampedExecutionPlan plan = equation.stamp({{"x", source}}, stream, {}, {{"y", destination}});
    if (!(plan.output("y") == destination)) {
        throw std::runtime_error("Einsum stage: a dtype conversion did not write its destination.");
    }
    return std::make_shared<StampedExecutionPlan>(std::move(plan));
}

// tensor in dtype: itself, or a converted copy whose conversion plan joins `plans`.
Tensor inDType(const Tensor& tensor,
               DataType dtype,
               const Stream& stream,
               std::vector<std::shared_ptr<StampedExecutionPlan>>& plans) {
    if (tensor.getDataType() == dtype) {
        return tensor;
    }
    Tensor converted(tensor.getPlacement(), TensorDescriptor(dtype, tensor.getDimensions()));
    plans.push_back(stampConversion(tensor, converted, stream));
    return converted;
}

}  // namespace

std::shared_ptr<CompiledEinsum> compileEinsumStage(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size() || !isAnyEinsumOp(expr.nodes[expr.output_node].op)) {
        throw std::runtime_error("Einsum stage expression does not end in its einsum node.");
    }
    const ExprNode& node = expr.nodes[expr.output_node];
    auto compiled = std::make_shared<CompiledEinsum>();
    compiled->equation = node.einsum_equation;
    compiled->backward = isEinsumBackwardOp(node.op);
    compiled->operand_index = node.einsum_operand_index;

    for (size_t i = 0; i < node.operand_list_nodes.size(); ++i) {
        const uint32_t local = node.operand_list_nodes[i];
        if (local >= expr.nodes.size() || expr.nodes[local].op != ExprOp::INPUT || expr.nodes[local].input_slot != i) {
            throw std::runtime_error("Einsum stage operand " + std::to_string(i) + " is not the stage's input " + std::to_string(i) + ".");
        }
        if (!expr.nodes[local].output_dtype.has_value()) {
            throw std::runtime_error("Einsum stage operand " + std::to_string(i) + " has no resolved dtype.");
        }
        compiled->operand_dtypes.push_back(expr.nodes[local].output_dtype.value());
    }

    // The forward's operands: the stage's, or a backward's after dOutput.
    const size_t first_forward_operand = compiled->backward ? 1 : 0;
    if (compiled->operand_dtypes.size() <= first_forward_operand) {
        throw std::runtime_error("Einsum stage has too few operands.");
    }
    if (compiled->backward && compiled->operand_index >= compiled->operand_dtypes.size() - 1) {
        throw std::runtime_error("Einsum backward stage names an operand the einsum does not have.");
    }
    validateEinsumEquation(compiled->equation, compiled->operand_dtypes.size() - first_forward_operand);

    std::vector<DataType> forward_dtypes;
    for (size_t i = 0; i < compiled->operand_dtypes.size(); ++i) {
        const DataType dtype = compiled->operand_dtypes[i];
        if (!isEinsumStorageDType(dtype)) {
            throw std::runtime_error("Expression::einsum takes FP32, FP16 or BF16 operands; " +
                                     std::string(compiled->backward && i == 0 ? "its upstream gradient" : "an operand") + " is " +
                                     dtypeName(dtype) + ". Cast it first.");
        }
        if (i >= first_forward_operand) {
            forward_dtypes.push_back(dtype);
        }
    }
    compiled->einsum_dtype = promoteTensorValueDTypes(forward_dtypes);
    if (!node.output_dtype.has_value() || !isEinsumStorageDType(node.output_dtype.value())) {
        throw std::runtime_error("Expression::einsum writes FP32, FP16 or BF16; this " +
                                 std::string(compiled->backward ? "gradient" : "result") + " is " +
                                 (node.output_dtype.has_value() ? dtypeName(node.output_dtype.value()) : std::string("unresolved")) +
                                 ".");
    }
    compiled->output_dtype = node.output_dtype.value();
    return compiled;
}

DataType CompiledEinsum::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

std::vector<uint64_t> CompiledEinsum::stageOutputDims(const CompiledExecutionStage& stage,
                                                      size_t output_idx,
                                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.size() != operand_dtypes.size()) {
        throw std::runtime_error("Einsum stage output dims: the stage has " + std::to_string(stage_input_dims.size()) +
                                 " input dims for " + std::to_string(operand_dtypes.size()) + " operands.");
    }
    if (backward) {
        return stage_input_dims.at(operand_index + 1);
    }
    return einsumOutputDimensions(equation, stage_input_dims);
}

void CompiledEinsum::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != operand_dtypes.size() || stage.outputs.size() != 1) {
        throw std::runtime_error("Einsum stage input or output count does not match its compiled binding.");
    }
}

uint64_t CompiledEinsum::stageFlops(const CompiledExecutionStage& stage, const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    // The einsum's own stages count their work where they are diagnosed (StampedEinsum); the plan's fixed-shape
    // telemetry does not plan the einsum to count it.
    (void)stage;
    (void)stage_input_dims;
    return 0;
}

void CompiledEinsum::stampStage(StageStampRequest& request) const {
    request.context.stampEinsumStage(
        request.stage, request.stage_inputs, request.dependency_stage_indices, request.stage_flops, request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampEinsumStage(const CompiledExecutionStage& stage,
                                                   std::vector<RuntimeInputValue>& stageInputs,
                                                   std::vector<uint32_t>& dependency_stage_indices,
                                                   uint64_t stage_flops,
                                                   uint64_t logical_stage_bytes) {
    if (!stage.einsum) {
        throw std::runtime_error("Einsum stage missing compiled payload.");
    }
    const CompiledEinsum& compiled = *stage.einsum;
    compiled.checkStageArity(stage);
    if (stageInputs.size() != compiled.operand_dtypes.size()) {
        throw std::runtime_error("Einsum stage received " + std::to_string(stageInputs.size()) + " inputs for " +
                                 std::to_string(compiled.operand_dtypes.size()) + " operands.");
    }
    std::vector<Tensor> tensors;
    tensors.reserve(stageInputs.size());
    for (const RuntimeInputValue& input : stageInputs) {
        tensors.push_back(runtimeInputTensor(input));
    }

    const CompiledStageOutput& stage_output = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stage_output, output_dims);
    const Tensor output_tensor = preallocated.has_value()
                                     ? preallocated.value()
                                     : Tensor(tensors.front().getPlacement(), TensorDescriptor(compiled.output_dtype, output_dims));
    if (output_tensor.getDataType() != compiled.output_dtype || output_tensor.getDimensions() != output_dims) {
        throw std::runtime_error("Einsum stage output tensor does not have the stage's dtype and dims.");
    }

    // The einsum runs in einsum_dtype: what is not in it is converted before, and a result asked for in another dtype
    // after.
    std::vector<std::shared_ptr<StampedExecutionPlan>> before;
    std::vector<std::shared_ptr<StampedExecutionPlan>> after;
    std::vector<Tensor> converted;
    converted.reserve(tensors.size());
    for (const Tensor& tensor : tensors) {
        converted.push_back(inDType(tensor, compiled.einsum_dtype, stream, before));
    }
    const Tensor einsum_output = compiled.output_dtype == compiled.einsum_dtype
                                     ? output_tensor
                                     : Tensor(output_tensor.getPlacement(), TensorDescriptor(compiled.einsum_dtype, output_dims));

    std::shared_ptr<StampedStage> stamped;
    if (!compiled.backward) {
        std::shared_ptr<StampedEinsum> einsum = Einsum(compiled.equation).stamp(converted, einsum_output, stream);
        if (einsum == nullptr || !(einsum->getOutputTensor() == einsum_output)) {
            throw std::runtime_error("Einsum stage: the einsum did not write its output tensor.");
        }
        if (!(einsum_output == output_tensor)) {
            after.push_back(stampConversion(einsum_output, output_tensor, stream));
        }
        stamped = std::make_shared<StampedEinsumStage>(std::move(einsum), compiled.equation, tensors, std::move(before), std::move(after), output_tensor);
    } else {
        // dOutput, then the forward's operands; the gradient of operand_index, planned as the layer plans it (without
        // the layer's batch axis: the equation describes these tensors as they are).
        const Tensor& output_gradient = converted.front();
        const std::vector<Tensor> operands(converted.begin() + 1, converted.end());
        std::vector<std::vector<uint64_t>> operand_dims;
        operand_dims.reserve(operands.size());
        for (const Tensor& operand : operands) {
            operand_dims.push_back(operand.getDimensions());
        }
        const EinsumLayerBackwardPlan plan = EinsumBackwardPlanner::parseAndPlan(compiled.equation, operand_dims);
        Stream stamp_stream = stream;
        std::shared_ptr<StampedEinsumOperandBackward> backward = StampedEinsumOperandBackward::stamp(
            plan, compiled.operand_index, std::nullopt, output_gradient, operands, einsum_output, stamp_stream);
        if (!(einsum_output == output_tensor)) {
            after.push_back(stampConversion(einsum_output, output_tensor, stream));
        }
        stamped = std::make_shared<StampedEinsumBackwardStage>(std::move(backward), compiled.equation + ", gradient of operand " + std::to_string(compiled.operand_index), tensors, std::move(before), std::move(after), output_tensor);
    }

    values[stage_output.value_id] = output_tensor;
    producer_stage_by_value_id[stage_output.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(std::move(stamped), std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

StampedEinsumStageBase::StampedEinsumStageBase(std::string equation,
                                               std::vector<Tensor> operands,
                                               std::vector<std::shared_ptr<StampedExecutionPlan>> before,
                                               std::vector<std::shared_ptr<StampedExecutionPlan>> after,
                                               Tensor output)
    : equation(std::move(equation)), operands(std::move(operands)), before(std::move(before)), after(std::move(after)), output(std::move(output)) {}

// The plans inside it write memory of their own but for the output.
StageIoDiagnostic StampedEinsumStageBase::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = equation;
    for (const Tensor& operand : operands) diagnostic.reads.push_back(detail::stageTensorDiagnostic("operand", operand));
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
    return diagnostic;
}

void StampedEinsumStageBase::runBefore(Stream& run_stream) const {
    for (const std::shared_ptr<StampedExecutionPlan>& plan : before) {
        plan->runOn(run_stream);
    }
}

void StampedEinsumStageBase::runAfter(Stream& run_stream) const {
    for (const std::shared_ptr<StampedExecutionPlan>& plan : after) {
        plan->runOn(run_stream);
    }
}

void StampedEinsumStageBase::privatizeScratchForGraphCapture() const {
    for (const std::shared_ptr<StampedExecutionPlan>& plan : before) {
        plan->privatizeScratchForGraphCapture();
    }
    privatizeEinsumScratch();
    for (const std::shared_ptr<StampedExecutionPlan>& plan : after) {
        plan->privatizeScratchForGraphCapture();
    }
}

StampedEinsumStage::StampedEinsumStage(std::shared_ptr<StampedEinsum> einsum,
                                       std::string equation,
                                       std::vector<Tensor> operands,
                                       std::vector<std::shared_ptr<StampedExecutionPlan>> before,
                                       std::vector<std::shared_ptr<StampedExecutionPlan>> after,
                                       Tensor output)
    : StampedEinsumStageBase(std::move(equation), std::move(operands), std::move(before), std::move(after), std::move(output)), einsum(std::move(einsum)) {
    if (this->einsum == nullptr) {
        throw std::runtime_error("StampedEinsumStage constructed without its einsum.");
    }
}

void StampedEinsumStage::runOn(Stream& run_stream) const {
    runBefore(run_stream);
    einsum->runOn(run_stream);
    runAfter(run_stream);
}

void StampedEinsumStage::privatizeEinsumScratch() const { einsum->privatizeScratchForGraphCapture(); }

StampedEinsumBackwardStage::StampedEinsumBackwardStage(std::shared_ptr<StampedEinsumOperandBackward> backward,
                                                       std::string equation,
                                                       std::vector<Tensor> operands,
                                                       std::vector<std::shared_ptr<StampedExecutionPlan>> before,
                                                       std::vector<std::shared_ptr<StampedExecutionPlan>> after,
                                                       Tensor output)
    : StampedEinsumStageBase(std::move(equation), std::move(operands), std::move(before), std::move(after), std::move(output)), backward(std::move(backward)) {
    if (this->backward == nullptr) {
        throw std::runtime_error("StampedEinsumBackwardStage constructed without its backward.");
    }
}

void StampedEinsumBackwardStage::runOn(Stream& run_stream) const {
    runBefore(run_stream);
    backward->runOn(run_stream);
    runAfter(run_stream);
}

void StampedEinsumBackwardStage::privatizeEinsumScratch() const { backward->privatizeScratchForGraphCapture(); }

}  // namespace ThorImplementation

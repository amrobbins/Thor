#include "Utilities/Expression/TakeAlongAxisBackwardStage.h"

#include <optional>
#include <stdexcept>

#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageIoDiagnostic.h"

namespace ThorImplementation {

namespace {

// The op's node, for the shared shape rules: they read the gather axis and the source length from a node.
ExprNode takeAlongAxisBackwardShapeNode(const CompiledTakeAlongAxisBackward& compiled) {
    ExprNode node{};
    node.op = ExprOp::TAKE_ALONG_AXIS_BACKWARD;
    node.reduction_axes = compiled.gather_axes;
    node.take_along_axis_source_length = compiled.source_length;
    return node;
}

bool isTakeAlongAxisBackwardFloatDType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return true;
        default:
            return false;
    }
}

}  // namespace

TakeAlongAxisBackwardGeometry CompiledTakeAlongAxisBackward::geometryFor(const std::vector<uint64_t>& indices_dims) const {
    const uint64_t axis = normalizedTakeAlongAxis(takeAlongAxisBackwardShapeNode(*this), static_cast<uint64_t>(indices_dims.size()));
    return takeAlongAxisBackwardGeometry(indices_dims, axis, source_length);
}

StampedTakeAlongAxisBackward::StampedTakeAlongAxisBackward(std::shared_ptr<CompiledTakeAlongAxisBackward> compiled,
                                                           const Tensor& grad,
                                                           const Tensor& indices,
                                                           const Tensor& output,
                                                           const Stream& stream)
    : compiled_take_along_axis_backward(std::move(compiled)), grad(grad), indices(indices), output(output), stream(stream) {
    if (!compiled_take_along_axis_backward) {
        throw std::runtime_error("StampedTakeAlongAxisBackward requires a compiled descriptor.");
    }
    if (grad.getDataType() != compiled_take_along_axis_backward->grad_dtype ||
        indices.getDataType() != compiled_take_along_axis_backward->index_dtype ||
        output.getDataType() != compiled_take_along_axis_backward->output_dtype) {
        throw std::runtime_error("StampedTakeAlongAxisBackward tensor dtypes do not match the compiled descriptor.");
    }
    const std::vector<uint64_t> expected_output_dims = inferTakeAlongAxisBackwardOutputDims(
        takeAlongAxisBackwardShapeNode(*compiled_take_along_axis_backward), grad.getDimensions(), indices.getDimensions());
    if (output.getDimensions() != expected_output_dims) {
        throw std::runtime_error(
            "StampedTakeAlongAxisBackward output shape is not the indices' shape with the gather axis at the source length.");
    }
    // The kernel reads the gradient and the indices while it writes the result.
    if (output.getMemPtr() == grad.getMemPtr() || output.getMemPtr() == indices.getMemPtr()) {
        throw std::runtime_error("StampedTakeAlongAxisBackward output must not share storage with the gradient or the indices.");
    }
    geometry = compiled_take_along_axis_backward->geometryFor(indices.getDimensions());
    const uint64_t scratch_bytes = takeAlongAxisBackwardScratchBytes(geometry, output.getDataType());
    if (scratch_bytes != 0) {
        workspace = StageScratch::privateBuffer(output.getPlacement(), scratch_bytes, "take_along_axis_backward");
    }
}

StageIoDiagnostic StampedTakeAlongAxisBackward::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.executable = reinterpret_cast<uintptr_t>(compiled_take_along_axis_backward.get());
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("dOutput", grad));
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("indices", indices));
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("dInput", output));
    return diagnostic;
}

void StampedTakeAlongAxisBackward::runOn(Stream& run_stream) const {
    std::optional<Tensor> scratch = workspace.tensorFor(run_stream, "take_along_axis backward");
    launchTakeAlongAxisBackward(grad.getMemPtr(),
                                grad.getDataType(),
                                indices.getMemPtr(),
                                indices.getDataType(),
                                (void*)output.getMemPtr(),
                                output.getDataType(),
                                geometry,
                                scratch.has_value() ? (void*)scratch->getMemPtr() : nullptr,
                                run_stream.getStream());
}

DataType CompiledTakeAlongAxisBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

void CompiledTakeAlongAxisBackward::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != 2 || stage.outputs.size() != 1) {
        throw std::runtime_error("take_along_axis_backward stage expected a gradient, indices, and one output.");
    }
}

std::vector<uint64_t> CompiledTakeAlongAxisBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                     size_t output_idx,
                                                                     const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.size() != 2) {
        throw std::runtime_error("resolveOutputDimsForStageOutput take_along_axis_backward stage expected gradient and indices shapes.");
    }
    return inferTakeAlongAxisBackwardOutputDims(takeAlongAxisBackwardShapeNode(*this), stage_input_dims[0], stage_input_dims[1]);
}

// One add per gradient element at most: an index names one element of the result, or none when it is out of range.
uint64_t CompiledTakeAlongAxisBackward::stageFlops(const CompiledExecutionStage& stage,
                                                   const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("take_along_axis_backward stage missing input dims while computing FLOPs.");
    }
    return numelFromDims(stage_input_dims[0]);
}

void FusedEquation::StampContext::stampTakeAlongAxisBackwardStage(const CompiledExecutionStage& stage,
                                                                  std::vector<RuntimeInputValue>& stageInputs,
                                                                  std::vector<uint32_t>& dependency_stage_indices,
                                                                  uint64_t stage_flops,
                                                                  uint64_t logical_stage_bytes) {
    if (!stage.take_along_axis_backward) {
        throw std::runtime_error("take_along_axis_backward stage missing compiled payload.");
    }
    if (stageInputs.size() != 2 || stage.outputs.size() != 1) {
        throw std::runtime_error("take_along_axis_backward stage expects a gradient, indices, and one output.");
    }

    Tensor gradTensor = runtimeInputTensor(stageInputs[0]);
    Tensor indicesTensor = runtimeInputTensor(stageInputs[1]);
    const CompiledStageOutput& stageOutput = stage.outputs[0];

    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor;
    if (preallocated.has_value()) {
        outputTensor = preallocated.value();
    } else {
        outputTensor =
            Tensor(gradTensor.getPlacement(), TensorDescriptor(stage.take_along_axis_backward->output_dtype, output_dims));
    }

    std::shared_ptr<StampedTakeAlongAxisBackward> stampedTakeAlongAxisBackward = std::make_shared<StampedTakeAlongAxisBackward>(
        stage.take_along_axis_backward, gradTensor, indicesTensor, outputTensor, stream);

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedTakeAlongAxisBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledTakeAlongAxisBackward::stampStage(StageStampRequest& request) const {
    request.context.stampTakeAlongAxisBackwardStage(request.stage,
                                                    request.stage_inputs,
                                                    request.dependency_stage_indices,
                                                    request.stage_flops,
                                                    request.logical_stage_bytes);
}

std::shared_ptr<CompiledTakeAlongAxisBackward> EquationCompiler::compileTakeAlongAxisBackward(const PhysicalExpression& expr) {
    if (expr.numInputs() != 2) {
        throw std::runtime_error("take_along_axis_backward stage must have exactly two inputs: the gradient and the indices.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("take_along_axis_backward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isTakeAlongAxisBackwardOp(node.op)) {
        throw std::runtime_error("take_along_axis_backward stage output node is not TAKE_ALONG_AXIS_BACKWARD.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("take_along_axis_backward node is missing its gradient or indices input.");
    }
    if (node.take_along_axis_source_length == 0) {
        throw std::runtime_error("take_along_axis_backward node is missing the input's length on the gather axis.");
    }

    const ExprNode& grad_node = expr.nodes[node.lhs];
    const ExprNode& indices_node = expr.nodes[node.rhs];
    if (grad_node.op != ExprOp::INPUT || indices_node.op != ExprOp::INPUT || grad_node.input_slot != 0 || indices_node.input_slot != 1) {
        throw std::runtime_error("take_along_axis_backward stage inputs must be local INPUT nodes: the gradient, then the indices.");
    }
    if (!grad_node.input_tensor_dtype.has_value() || !indices_node.input_tensor_dtype.has_value() || !node.output_dtype.has_value()) {
        throw std::runtime_error("take_along_axis_backward stage is missing resolved dtypes.");
    }

    auto compiled = std::make_shared<CompiledTakeAlongAxisBackward>();
    compiled->gather_axes = node.reduction_axes;
    compiled->source_length = node.take_along_axis_source_length;
    compiled->grad_dtype = grad_node.input_tensor_dtype.value();
    compiled->index_dtype = indices_node.input_tensor_dtype.value();
    compiled->output_dtype = node.output_dtype.value();

    if (compiled->index_dtype != DataType::UINT32 && compiled->index_dtype != DataType::UINT64) {
        throw std::runtime_error("take_along_axis_backward indices must have UINT32 or UINT64 dtype, received: " +
                                 TensorDescriptor::getElementTypeName(compiled->index_dtype));
    }
    if (!isTakeAlongAxisBackwardFloatDType(compiled->grad_dtype) || !isTakeAlongAxisBackwardFloatDType(compiled->output_dtype)) {
        throw std::runtime_error("take_along_axis_backward takes an FP32, FP16, BF16 or FP8 gradient and result, received: " +
                                 TensorDescriptor::getElementTypeName(compiled->grad_dtype) + " and " +
                                 TensorDescriptor::getElementTypeName(compiled->output_dtype));
    }
    return compiled;
}

}  // namespace ThorImplementation

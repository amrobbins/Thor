#include "Utilities/Expression/UpsamplingStage.h"

#include <stdexcept>
#include <string>

#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/FusedEquationInternal.h"

namespace ThorImplementation {

namespace {

constexpr uint64_t kPacketBytes = 16;

// The op's node, for the shared shape rules: they read the factors or the size (and a backward's input dims) from one.
ExprNode upsampleShapeNode(const CompiledUpsampling& compiled) {
    ExprNode node{};
    node.op = compiled.backward ? ExprOp::UPSAMPLE_BACKWARD : ExprOp::UPSAMPLE;
    node.upsample_linear = compiled.upsampling_kind == UpsamplingKind::Linear;
    node.upsample_align_corners = compiled.align_corners;
    node.upsample_scale = compiled.scale;
    node.upsample_size = compiled.size;
    node.fill_dims = compiled.input_dims;
    return node;
}

}  // namespace

UpsamplingShape CompiledUpsampling::shapeFor(const std::vector<uint64_t>& x_dims, const std::vector<uint64_t>& y_dims, bool aligned) const {
    const uint64_t rank = upsampleSpatialRank(upsampleShapeNode(*this));
    if (x_dims.size() != rank + 2 || y_dims.size() != rank + 2) {
        throw std::runtime_error("Upsampling tensors are [N, spatial..., C] over its spatial axes.");
    }
    UpsamplingShape shape;
    shape.kind = upsampling_kind;
    shape.align_corners = align_corners;
    shape.setDTypes(input_dtype);
    (backward ? shape.dx_dtype : shape.y_dtype) = output_dtype;
    shape.batch = x_dims.front();
    shape.channels = x_dims.back();
    shape.rank = static_cast<uint32_t>(rank);
    shape.aligned = aligned;
    for (uint64_t a = 0; a < rank; ++a) {
        shape.input[a] = x_dims[a + 1];
        shape.output[a] = y_dims[a + 1];
    }
    return shape;
}

StampedUpsampling::StampedUpsampling(std::shared_ptr<CompiledUpsampling> compiled, const Tensor& input, const Tensor& output, const Stream& stream)
    : compiled_upsampling(std::move(compiled)), input(input), output(output), stream(stream) {
    if (!compiled_upsampling) {
        throw std::runtime_error("StampedUpsampling requires a compiled descriptor.");
    }
    const CompiledUpsampling& c = *compiled_upsampling;
    if (input.getDataType() != c.input_dtype || output.getDataType() != c.output_dtype) {
        throw std::runtime_error("StampedUpsampling tensor dtypes do not match the compiled descriptor.");
    }
    const ExprNode shape_node = upsampleShapeNode(c);
    const std::vector<uint64_t> expected_output_dims = c.backward ? inferUpsampleBackwardOutputDims(shape_node, input.getDimensions())
                                                                  : inferUpsampleOutputDims(shape_node, input.getDimensions());
    if (output.getDimensions() != expected_output_dims) {
        throw std::runtime_error("StampedUpsampling output shape is not the upsampling's.");
    }
    // The kernels read their input while they write the result.
    if (output.getMemPtr() == input.getMemPtr()) {
        throw std::runtime_error("StampedUpsampling output must not share storage with its input.");
    }
    const int device = static_cast<int>(output.getPlacement().getDeviceNum());
    const bool aligned = input.isAligned(kPacketBytes) && output.isAligned(kPacketBytes);
    const std::vector<uint64_t>& x_dims = c.backward ? output.getDimensions() : input.getDimensions();
    const std::vector<uint64_t>& y_dims = c.backward ? input.getDimensions() : output.getDimensions();
    // The kernels say what they do not take (upsamplingKernelsCover).
    const UpsamplingShape shape = c.shapeFor(x_dims, y_dims, aligned);
    if (c.backward) {
        backward_kernel = std::make_shared<UpsamplingBackwardKernel>(shape, device);
    } else {
        forward_kernel = std::make_shared<UpsamplingForwardKernel>(shape, device);
    }
}

void StampedUpsampling::runOn(Stream& run_stream) const {
    if (forward_kernel) {
        forward_kernel->launch(input, output, run_stream);
    } else {
        backward_kernel->launch(input, output, run_stream);
    }
}

StageIoDiagnostic StampedUpsampling::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = std::string(compiled_upsampling->upsampling_kind == UpsamplingKind::Linear ? "linear" : "nearest") + " upsampling" +
                        (compiled_upsampling->align_corners ? ", corners aligned" : "") + (compiled_upsampling->backward ? ", backward" : "");
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
    return diagnostic;
}

StageFusion StampedUpsampling::stageFusion(const CompiledExecutionStage& stage,
                                           const std::vector<StageFusionTensor>& inputs,
                                           const std::vector<StageFusionTensor>& outputs) const {
    compiled_upsampling->checkStageArity(stage);
    if (inputs.size() != 1 || outputs.size() != 1) throw std::invalid_argument("An upsampling's fusion takes its input and its output.");
    const std::string &from = inputs.front().tensor, &to = outputs.front().tensor;
    return {{forward_kernel ? UpsamplingForwardKernel::fusable(forward_kernel->shape(), from, to) : UpsamplingBackwardKernel::fusable(backward_kernel->shape(), from, to)}, {}};
}

DataType CompiledUpsampling::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

void CompiledUpsampling::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != 1 || stage.outputs.size() != 1) {
        throw std::runtime_error("An upsampling stage expected one input and one output.");
    }
}

std::vector<uint64_t> CompiledUpsampling::stageOutputDims(const CompiledExecutionStage& stage,
                                                          size_t output_idx,
                                                          const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput upsampling stage expected its input's shape.");
    }
    const ExprNode shape_node = upsampleShapeNode(*this);
    return backward ? inferUpsampleBackwardOutputDims(shape_node, stage_input_dims[0]) : inferUpsampleOutputDims(shape_node, stage_input_dims[0]);
}

// A nearest forward copies. Its backward adds each output's gradient once. A linear pass has a multiply and an add for
// each of the 2 to 8 positions an output is made from, forward and backward.
uint64_t CompiledUpsampling::stageFlops(const CompiledExecutionStage& stage, const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (stage_input_dims.empty()) {
        throw std::runtime_error("Upsampling stage missing input dims while computing FLOPs.");
    }
    const uint64_t outputs = backward ? numelFromDims(stage_input_dims[0]) : numelFromDims(stageOutputDims(stage, 0, stage_input_dims));
    if (upsampling_kind == UpsamplingKind::Nearest) {
        return backward ? outputs : 0;
    }
    return outputs * (uint64_t(2) << upsampleSpatialRank(upsampleShapeNode(*this)));
}

void FusedEquation::StampContext::stampUpsamplingStage(const CompiledExecutionStage& stage,
                                                       std::vector<RuntimeInputValue>& stageInputs,
                                                       std::vector<uint32_t>& dependency_stage_indices,
                                                       uint64_t stage_flops,
                                                       uint64_t logical_stage_bytes) {
    if (!stage.upsampling) {
        throw std::runtime_error("Upsampling stage missing compiled payload.");
    }
    if (stageInputs.size() != 1 || stage.outputs.size() != 1) {
        throw std::runtime_error("Upsampling stage input count does not match its compiled binding.");
    }
    const Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    const CompiledStageOutput& stageOutput = stage.outputs[0];

    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    const Tensor outputTensor = preallocated.has_value()
                                    ? preallocated.value()
                                    : Tensor(inputTensor.getPlacement(), TensorDescriptor(stage.upsampling->output_dtype, output_dims));
    std::shared_ptr<StampedUpsampling> stampedUpsampling =
        std::make_shared<StampedUpsampling>(stage.upsampling, inputTensor, outputTensor, stream);

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedUpsampling, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledUpsampling::stampStage(StageStampRequest& request) const {
    request.context.stampUpsamplingStage(
        request.stage, request.stage_inputs, request.dependency_stage_indices, request.stage_flops, request.logical_stage_bytes);
}

std::shared_ptr<CompiledUpsampling> EquationCompiler::compileUpsampling(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Upsampling stage output_node is out of range.");
    }
    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isAnyUpsampleOp(node.op)) {
        throw std::runtime_error("Upsampling stage output node is not UPSAMPLE or UPSAMPLE_BACKWARD.");
    }
    if (expr.numInputs() != 1 || node.lhs >= expr.nodes.size() || expr.nodes[node.lhs].op != ExprOp::INPUT ||
        expr.nodes[node.lhs].input_slot != 0) {
        throw std::runtime_error("An upsampling stage has one input, a local INPUT node.");
    }
    const ExprNode& input_node = expr.nodes[node.lhs];
    if (!input_node.input_tensor_dtype.has_value() || !node.output_dtype.has_value()) {
        throw std::runtime_error("Upsampling stage is missing resolved dtypes.");
    }
    (void)upsampleSpatialRank(node);

    auto compiled = std::make_shared<CompiledUpsampling>();
    compiled->backward = isUpsampleBackwardOp(node.op);
    compiled->upsampling_kind = node.upsample_linear ? UpsamplingKind::Linear : UpsamplingKind::Nearest;
    compiled->align_corners = node.upsample_align_corners;
    compiled->scale = node.upsample_scale;
    compiled->size = node.upsample_size;
    compiled->input_dims = node.fill_dims;
    compiled->input_dtype = input_node.input_tensor_dtype.value();
    compiled->output_dtype = node.output_dtype.value();

    if (!DirectConvText::isValueDType(compiled->input_dtype) || !DirectConvText::isValueDType(compiled->output_dtype)) {
        throw std::runtime_error("Upsampling takes FP32, FP16 or BF16 values, received: " +
                                 TensorDescriptor::getElementTypeName(compiled->input_dtype) + " and " +
                                 TensorDescriptor::getElementTypeName(compiled->output_dtype));
    }
    if (compiled->backward && compiled->input_dims.empty()) {
        throw std::runtime_error("upsample_backward node is missing the forward input's dims.");
    }
    return compiled;
}

}  // namespace ThorImplementation

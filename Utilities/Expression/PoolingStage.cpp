#include "Utilities/Expression/PoolingStage.h"

#include <algorithm>
#include <stdexcept>

#include "Utilities/Expression/DirectConvSourceText.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageIoDiagnostic.h"

namespace ThorImplementation {

namespace {

constexpr uint64_t kPacketBytes = 16;

// The op's node, for the shared shape rules: they read the windows (and a backward's input dims) from a node.
ExprNode poolShapeNode(const CompiledPooling& compiled) {
    ExprNode node{};
    node.op = compiled.backward ? ExprOp::POOL_BACKWARD : ExprOp::POOL;
    node.pool_average = compiled.average;
    node.pool_window = compiled.window;
    node.pool_stride = compiled.stride;
    node.pool_padding_before = compiled.padding_before;
    node.pool_padding_after = compiled.padding_after;
    node.fill_dims = compiled.input_dims;
    return node;
}

uint64_t windowPositions(const CompiledPooling& compiled) {
    uint64_t positions = 1;
    for (const uint64_t extent : compiled.window) {
        positions *= extent;
    }
    return positions;
}

}  // namespace

bool CompiledPooling::overlappingMaximum() const { return poolKeepsPlaces(poolShapeNode(*this)); }

PoolingShape CompiledPooling::shapeFor(const std::vector<uint64_t>& x_dims, const std::vector<uint64_t>& y_dims, bool aligned) const {
    const uint64_t rank = poolSpatialRank(poolShapeNode(*this));
    if (x_dims.size() != rank + 2 || y_dims.size() != rank + 2) {
        throw std::runtime_error("Pooling tensors are [N, spatial..., C] over the window's spatial axes.");
    }
    PoolingShape shape;
    shape.kind = average ? PoolingKind::Average : PoolingKind::Max;
    if (backward) {
        shape.setDTypes(input_dtype);
        shape.dx_dtype = output_dtype;
        // x where the backward reads it: a maximum whose windows do not overlap.
        if (locator_dtype.has_value() && !overlappingMaximum()) shape.x_dtype = locator_dtype.value();
    } else {
        shape.setDTypes(output_dtype);
        shape.x_dtype = input_dtype;
    }
    shape.batch = x_dims.front();
    shape.channels = x_dims.back();
    shape.rank = static_cast<uint32_t>(rank);
    shape.aligned = aligned;
    for (uint64_t a = 0; a < rank; ++a) {
        shape.input[a] = x_dims[a + 1];
        shape.output[a] = y_dims[a + 1];
        shape.window[a] = window[a];
        shape.stride[a] = stride[a];
        shape.padBefore[a] = padding_before[a];
    }
    return shape;
}

StampedPooling::StampedPooling(std::shared_ptr<CompiledPooling> compiled,
                               const Tensor& input,
                               const std::optional<Tensor>& locator,
                               const Tensor& output,
                               const Stream& stream)
    : compiled_pooling(std::move(compiled)), input(input), output(output), stream(stream) {
    if (!compiled_pooling) {
        throw std::runtime_error("StampedPooling requires a compiled descriptor.");
    }
    const CompiledPooling& c = *compiled_pooling;
    if (input.getDataType() != c.input_dtype || output.getDataType() != c.output_dtype) {
        throw std::runtime_error("StampedPooling tensor dtypes do not match the compiled descriptor.");
    }
    const DataType places_dtype = poolPlacesDType(poolShapeNode(c));
    if (locator.has_value() != (c.backward && !c.average) || (locator.has_value() && locator->getDataType() != c.locator_dtype.value_or(places_dtype))) {
        throw std::runtime_error("StampedPooling: what locates the maxima is there for a maximum's backward, in its compiled dtype.");
    }
    const ExprNode shape_node = poolShapeNode(c);
    const std::vector<uint64_t> expected_output_dims =
        c.backward ? inferPoolBackwardOutputDims(shape_node, input.getDimensions()) : inferPoolOutputDims(shape_node, input.getDimensions());
    if (output.getDimensions() != expected_output_dims) {
        throw std::runtime_error("StampedPooling output shape is not the pooling's.");
    }
    // The kernels read their inputs while they write the result.
    if (output.getMemPtr() == input.getMemPtr() || (locator.has_value() && output.getMemPtr() == locator->getMemPtr())) {
        throw std::runtime_error("StampedPooling output must not share storage with an input.");
    }
    const int device = static_cast<int>(output.getPlacement().getDeviceNum());
    bool aligned = input.isAligned(kPacketBytes) && output.isAligned(kPacketBytes) && (!locator.has_value() || locator->isAligned(kPacketBytes));
    const std::vector<uint64_t>& x_dims = c.backward ? output.getDimensions() : input.getDimensions();
    const std::vector<uint64_t>& y_dims = c.backward ? input.getDimensions() : output.getDimensions();
    if (!c.backward && c.keep_places) {
        // Each maximum's place beside y: one an element, in y's dims, a tensor of the stage's own.
        places = Tensor(output.getPlacement(), TensorDescriptor(places_dtype, y_dims));
        aligned = aligned && places->isAligned(kPacketBytes);
    }
    const PoolingShape shape = c.shapeFor(x_dims, y_dims, aligned);
    if (!poolingKernelsCover(shape) || poolingPlacesDType(shape) != places_dtype) {
        throw std::runtime_error("Pooling takes FP32, FP16 or BF16 tensors of fewer than 2^31 elements, and windows of fewer than 2^31 positions.");
    }
    if (!c.backward) {
        forward_kernel = std::make_shared<PoolingForwardKernel>(shape, c.keep_places, device);
        return;
    }
    backward_kernel = std::make_shared<PoolingBackwardKernel>(shape, device);
    if (backward_kernel->readsInput()) {
        if (locator->getDimensions() != x_dims) {
            throw std::runtime_error("StampedPooling: a maximum's backward over windows that do not overlap reads the forward's input.");
        }
        forward_input = locator;
    } else if (backward_kernel->readsPlaces()) {
        if (locator->getDataType() != places_dtype || locator->getDimensions() != y_dims) {
            throw std::runtime_error("StampedPooling: a maximum's backward over overlapping windows reads the places its forward kept.");
        }
        places = locator;
    }
}

std::vector<Tensor> StampedPooling::alsoWrites() const {
    const std::optional<Tensor> kept = getPlacesTensor();
    return kept.has_value() ? std::vector<Tensor>{*kept} : std::vector<Tensor>{};
}

StageFusion StampedPooling::stageFusion(const CompiledExecutionStage& stage,
                                        const std::vector<StageFusionTensor>& inputs,
                                        const std::vector<StageFusionTensor>& outputs) const {
    compiled_pooling->checkStageArity(stage);
    if (forward_kernel) {
        const bool keeps = forward_kernel->keepsPlaces();
        if (inputs.size() != 1 || outputs.size() != (keeps ? 2u : 1u)) throw std::invalid_argument("A pooling's fusion takes its input, its output and the places it keeps.");
        return {{PoolingForwardKernel::fusable(forward_kernel->shape(), inputs[0].tensor, outputs[0].tensor, keeps ? std::optional<std::string>(outputs[1].tensor) : std::nullopt)}, {}};
    }
    const bool locates = !compiled_pooling->average;
    if (inputs.size() != (locates ? 2u : 1u) || outputs.size() != 1) throw std::invalid_argument("A pooling backward's fusion takes its gradient, what locates a maximum, and its result.");
    return {{PoolingBackwardKernel::fusable(backward_kernel->shape(), locates ? std::optional<std::string>(inputs[1].tensor) : std::nullopt, inputs[0].tensor, outputs[0].tensor)}, {}};
}

StageIoDiagnostic StampedPooling::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    const CompiledPooling& c = *compiled_pooling;
    diagnostic.detail = std::string(c.average ? "average" : "max") + (c.backward ? ", backward" : "") + ", window";
    const auto say = [&](const std::vector<uint64_t>& extents) {
        for (const uint64_t extent : extents) diagnostic.detail += " " + std::to_string(extent);
    };
    say(c.window);
    diagnostic.detail += ", stride";
    say(c.stride);
    diagnostic.detail += ", padding";
    say(c.padding_before);
    say(c.padding_after);
    diagnostic.reads.push_back(detail::stageTensorDiagnostic(c.backward ? "dOutput" : "input", input));
    detail::addStageTensor(diagnostic.reads, "forward input", forward_input);
    detail::addStageTensor(c.backward ? diagnostic.reads : diagnostic.writes, "places", places);
    diagnostic.writes.push_back(detail::stageTensorDiagnostic(c.backward ? "dInput" : "output", output));
    return diagnostic;
}

void StampedPooling::runOn(Stream& run_stream) const {
    if (forward_kernel) {
        forward_kernel->launch(input, output, places, run_stream);
    } else {
        backward_kernel->launch(forward_input, places, input, output, run_stream);
    }
}

DataType CompiledPooling::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

void CompiledPooling::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t inputs = backward && !average ? 2 : 1;
    if (stage.input_value_ids.size() != inputs || stage.outputs.size() != 1) {
        throw std::runtime_error("A pooling stage expected its input (a maximum's backward: and what locates its maxima) and one output.");
    }
}

std::vector<uint64_t> CompiledPooling::stageOutputDims(const CompiledExecutionStage& stage,
                                                       size_t output_idx,
                                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput pooling stage expected its input's shape.");
    }
    const ExprNode shape_node = poolShapeNode(*this);
    return backward ? inferPoolBackwardOutputDims(shape_node, stage_input_dims[0]) : inferPoolOutputDims(shape_node, stage_input_dims[0]);
}

// One compare or add a window position of each output element, forward and backward.
uint64_t CompiledPooling::stageFlops(const CompiledExecutionStage& stage, const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (stage_input_dims.empty()) {
        throw std::runtime_error("Pooling stage missing input dims while computing FLOPs.");
    }
    const uint64_t outputs = backward ? numelFromDims(stage_input_dims[0]) : numelFromDims(stageOutputDims(stage, 0, stage_input_dims));
    return outputs * windowPositions(*this);
}

void FusedEquation::StampContext::stampPoolingStage(const CompiledExecutionStage& stage,
                                                    std::vector<RuntimeInputValue>& stageInputs,
                                                    std::vector<uint32_t>& dependency_stage_indices,
                                                    uint64_t stage_flops,
                                                    uint64_t logical_stage_bytes) {
    if (!stage.pooling) {
        throw std::runtime_error("Pooling stage missing compiled payload.");
    }
    const CompiledPooling& pooling = *stage.pooling;
    const bool locates = pooling.backward && !pooling.average;
    if (stageInputs.size() != (locates ? 2u : 1u) || stage.outputs.size() != 1) {
        throw std::runtime_error("Pooling stage input count does not match its compiled binding.");
    }

    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    std::optional<Tensor> locatorTensor;
    if (locates) {
        locatorTensor = runtimeInputTensor(stageInputs[1]);
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];

    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor = preallocated.has_value() ? preallocated.value()
                                                   : Tensor(inputTensor.getPlacement(), TensorDescriptor(pooling.output_dtype, output_dims));

    std::shared_ptr<StampedPooling> stampedPooling = std::make_shared<StampedPooling>(stage.pooling, inputTensor, locatorTensor, outputTensor, stream);
    if (!pooling.backward && pooling.keep_places) {
        // The maxima's places, retained for the backward: the stage's own tensor, which the plan hands out for the
        // node the forward was compiled to keep them for (as a direct convolution's pre-activation is).
        const std::optional<Tensor> placesTensor = stampedPooling->getPlacesTensor();
        const bool requested =
            std::find(equation.retained_forward_preactivation_node_indices.begin(),
                      equation.retained_forward_preactivation_node_indices.end(),
                      pooling.places_node) != equation.retained_forward_preactivation_node_indices.end();
        if (!placesTensor.has_value() || !requested) {
            throw std::runtime_error("A pooling keeps its maxima's places for a node this forward was not asked to retain them for.");
        }
        auto [existing_it, inserted] = retained_forward_preactivation_values.emplace(pooling.places_node, placesTensor.value());
        if (!inserted && !(existing_it->second == placesTensor.value())) {
            throw std::runtime_error("One pooling's retained places resolved to multiple physical tensors.");
        }
    }

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedPooling, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledPooling::stampStage(StageStampRequest& request) const {
    request.context.stampPoolingStage(
        request.stage, request.stage_inputs, request.dependency_stage_indices, request.stage_flops, request.logical_stage_bytes);
}

std::shared_ptr<CompiledPooling> EquationCompiler::compilePooling(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Pooling stage output_node is out of range.");
    }
    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isAnyPoolOp(node.op)) {
        throw std::runtime_error("Pooling stage output node is not POOL or POOL_BACKWARD.");
    }
    const bool backward = isPoolBackwardOp(node.op);
    const bool locates = backward && !node.pool_average;
    if (expr.numInputs() != (locates ? 2u : 1u)) {
        throw std::runtime_error("A pooling stage has one input, and a maximum's backward what locates its maxima too.");
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size() || (node.alpha_node != UINT32_MAX) != locates ||
        (locates && node.alpha_node >= expr.nodes.size())) {
        throw std::runtime_error("Pooling node is missing an input.");
    }
    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT || input_node.input_slot != 0 ||
        (locates && (expr.nodes[node.alpha_node].op != ExprOp::INPUT || expr.nodes[node.alpha_node].input_slot != 1))) {
        throw std::runtime_error("Pooling stage inputs must be local INPUT nodes: the input, then what locates the maxima.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !node.output_dtype.has_value() ||
        (locates && !expr.nodes[node.alpha_node].input_tensor_dtype.has_value())) {
        throw std::runtime_error("Pooling stage is missing resolved dtypes.");
    }
    (void)poolSpatialRank(node);

    auto compiled = std::make_shared<CompiledPooling>();
    compiled->backward = backward;
    compiled->average = node.pool_average;
    compiled->window = node.pool_window;
    compiled->stride = node.pool_stride;
    compiled->padding_before = node.pool_padding_before;
    compiled->padding_after = node.pool_padding_after;
    compiled->input_dims = node.fill_dims;
    compiled->input_dtype = input_node.input_tensor_dtype.value();
    compiled->output_dtype = node.output_dtype.value();
    if (locates) compiled->locator_dtype = expr.nodes[node.alpha_node].input_tensor_dtype.value();
    compiled->keep_places = node.pool_keeps_places;
    compiled->places_node = node.pool_places_node;

    if (!DirectConvText::isValueDType(compiled->input_dtype) || !DirectConvText::isValueDType(compiled->output_dtype)) {
        throw std::runtime_error("Pooling takes FP32, FP16 or BF16 values, received: " +
                                 TensorDescriptor::getElementTypeName(compiled->input_dtype) + " and " +
                                 TensorDescriptor::getElementTypeName(compiled->output_dtype));
    }
    if (backward && compiled->input_dims.empty()) {
        throw std::runtime_error("pool_backward node is missing the forward input's dims.");
    }
    if (compiled->keep_places && (backward || !compiled->overlappingMaximum() || compiled->places_node == UINT32_MAX)) {
        throw std::runtime_error("A pooling keeps places on the forward of a maximum whose windows overlap, for a node of the forward.");
    }
    if (locates) {
        // Kept places are bytes or words by the window; an input that is read for its maxima is of a value type.
        const DataType locator = compiled->locator_dtype.value();
        if (compiled->overlappingMaximum() ? locator != poolPlacesDType(node) : !DirectConvText::isValueDType(locator)) {
            throw std::runtime_error(
                "pool_backward locates its maxima by the places its forward kept where windows overlap, else by the forward's input.");
        }
    }
    return compiled;
}

}  // namespace ThorImplementation

// Stamping a FusedEquation: the stamp entry points (stamp, stampRetainingForwardValues, stampForwardBackwardPair, ...),
// stampImpl and its StampContext (the phases of StampContext::stamp, value aliases, dense copies, packed-tail
// sanitizing, plan temporaries), and the fused-kernel stage's stamp. Split from FusedEquation.cpp.
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/FusedEquationParts.h"
#include "Utilities/Expression/AutoDiff.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Common/RaggedTailPoison.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace std;
using DataType = ThorImplementation::DataType;

namespace ThorImplementation {

using namespace fused_equation_parts;

// A fused stage that only copies its one input in logical order: shape-only aliases (reshape, unsqueeze, squeeze),
// casts to the input's own dtype and at most one strided view, of a dense input tensor. Its output is then the source
// span's elements in row-major order, which Thor's dense copy (StridedCopy.h) writes with a tiled transpose or a row
// copy. The fused kernel's index-mapped gather took 1.9-3.5x as long on a view that moves the innermost axis
// (thor_einsum_benchmark, 1757-1759: einsum's permutations around a GEMM are such stages). Returns the source span,
// else nothing (the fused kernel runs). A reshape of the view itself stays with the fused path, which rejects it.
static std::optional<StridedSpan> denseCopySourceForFusedStage(const CompiledExecutionStage& stage,
                                                               const std::vector<RuntimeInputValue>& stage_inputs) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || !stage.flat || stage.outputs.size() != 1 ||
        stage_inputs.size() != 1 || stage.input_value_ids.size() != 1 || !runtimeInputIsTensor(stage_inputs[0]) ||
        stage.outputs[0].materialized_layout != MaterializedTensorLayout::RowMajor) {
        return std::nullopt;
    }
    const StridedSpan input = runtimeInputStridedSpan(stage_inputs[0]);
    if (!input.isInitialized() || input.getTotalNumElements() == 0 || stage.outputDType(0) != input.getDataType()) {
        return std::nullopt;
    }

    const PhysicalExpression& expr = stage.expr;
    const ExprNode* view = nullptr;
    bool reshape_since_cast = false;
    uint32_t node_idx = stage.outputs[0].local_node_idx;
    for (size_t visited = 0;; ++visited) {
        if (node_idx >= expr.nodes.size() || visited > expr.nodes.size()) {
            return std::nullopt;
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (node.rhs != UINT32_MAX || node.aux != UINT32_MAX) {
            return std::nullopt;
        }
        if (node.op == ExprOp::INPUT) {
            if (node.input_slot != 0) {
                return std::nullopt;
            }
            break;
        }
        switch (node.op) {
            case ExprOp::RESHAPE:
                reshape_since_cast = true;
                break;
            case ExprOp::UNSQUEEZE:
            case ExprOp::SQUEEZE:
                break;
            case ExprOp::CAST:
                if (!node.output_dtype.has_value() || node.output_dtype.value() != input.getDataType()) {
                    return std::nullopt;
                }
                reshape_since_cast = false;
                break;
            case ExprOp::STRIDED_VIEW:
                if (view != nullptr || reshape_since_cast) {
                    return std::nullopt;
                }
                view = &node;
                break;
            default:
                return std::nullopt;
        }
        node_idx = node.lhs;
    }

    if (view == nullptr) {
        // A span input is its own source; a reshape of a non-dense one is the fused path's to reject.
        if (reshape_since_cast && !input.isDenseContiguous()) {
            return std::nullopt;
        }
        return input;
    }
    // The view indexes its source's logical elements, which are a dense tensor's storage.
    const Tensor* tensor = std::get_if<Tensor>(&stage_inputs[0]);
    if (tensor == nullptr || !tensor->isDenseContiguous() || view->view_dims.empty() ||
        view->view_dims.size() != view->view_strides.size()) {
        return std::nullopt;
    }
    for (size_t axis = 0; axis < view->view_dims.size(); ++axis) {
        if (view->view_dims[axis] == 0 || view->view_strides[axis] == 0) {
            return std::nullopt;
        }
    }
    try {
        return StridedSpan(*tensor, view->view_element_offset, view->view_dims, view->view_strides);
    } catch (const std::invalid_argument&) {
        return std::nullopt;  // outside the tensor: the fused path reports it
    }
}

static void validateRaggedValuewiseExtentCarrierDims(const ExprNode& node,
                                                      const std::vector<uint64_t>& partition_carrier_dims) {
    // The row-partition carrier is structural metadata, but device consumers
    // still have an exact physical representation contract. Keep that contract
    // in ordinary shape validation rather than relying on optional FLOP
    // accounting to reject a mismatched carrier.
    switch (node.ragged_runtime_extent_source) {
        case RaggedRuntimeExtentSource::DEVICE_OFFSETS: {
            if (node.ragged_runtime_batch_size == std::numeric_limits<uint64_t>::max()) {
                throw std::runtime_error("ragged valuewise extent batch size overflows offsets carrier shape.");
            }
            const std::vector<uint64_t> expected_dims{node.ragged_runtime_batch_size + 1};
            if (partition_carrier_dims != expected_dims) {
                throw std::runtime_error(
                    "ragged valuewise extent DEVICE_OFFSETS carrier must have shape [batch+1].");
            }
            return;
        }
        case RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT:
            if (partition_carrier_dims != std::vector<uint64_t>{1}) {
                throw std::runtime_error(
                    "ragged valuewise extent DEVICE_ACTIVE_COUNT carrier must have shape [1].");
            }
            return;
        case RaggedRuntimeExtentSource::HOST_EXTENT:
            // HOST_EXTENT is metadata-only and may intentionally alias an
            // ordinary values tensor; it has no device-carrier shape contract.
            return;
    }
    throw std::runtime_error("ragged valuewise extent encountered an unknown physical source.");
}

static void validateRaggedValuewiseExtentCarriersForStamp(
    const CompiledExecutionStage& stage,
    const std::unordered_map<uint32_t, RuntimeInputValue>& values) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        return;
    }

    for (const ExprNode& node : stage.expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
            continue;
        }
        if (node.rhs >= stage.expr.nodes.size()) {
            throw std::runtime_error(
                "ragged valuewise extent partition carrier node is out of range while stamping.");
        }

        const ExprNode& partition_node = stage.expr.nodes[node.rhs];
        if (partition_node.op != ExprOp::INPUT || partition_node.input_slot >= stage.input_value_ids.size()) {
            throw std::runtime_error(
                "ragged valuewise extent requires a direct partition input while stamping.");
        }

        const uint32_t partition_value_id = stage.input_value_ids[partition_node.input_slot];
        const auto value_it = values.find(partition_value_id);
        if (value_it == values.end()) {
            throw std::runtime_error(
                "ragged valuewise extent partition carrier is unavailable while stamping.");
        }

        validateRaggedValuewiseExtentCarrierDims(node, runtimeInputDims(value_it->second));
    }
}

static void validateBackwardAccumulationOutputs(const std::optional<BackwardEquationConfig>& backward_config,
                                                const std::unordered_map<std::string, Tensor>& named_inputs,
                                                const std::unordered_map<std::string, Tensor>& named_outputs,
                                                const std::unordered_map<std::string, std::vector<uint64_t>>& expected_output_shapes) {
    if (!accumulatesIntoGradOutputs(backward_config)) {
        return;
    }

    std::unordered_set<std::string> expected_output_names;
    expected_output_names.reserve(backward_config->wrt_names.size());
    for (const std::string& wrt_name : backward_config->wrt_names) {
        expected_output_names.insert(wrt_name + "_grad");
    }

    if (named_outputs.size() != expected_output_names.size()) {
        throw std::runtime_error("Backward accumulation stamp requires exactly " + std::to_string(expected_output_names.size()) +
                                 " gradient output tensors, but received " + std::to_string(named_outputs.size()) + ".");
    }

    for (const auto& [name, _] : named_outputs) {
        if (!expected_output_names.contains(name)) {
            throw std::runtime_error("Unexpected output tensor supplied for backward accumulation stamp: " + name);
        }
    }

    for (const std::string& wrt_name : backward_config->wrt_names) {
        const std::string grad_output_name = wrt_name + "_grad";

        auto output_it = named_outputs.find(grad_output_name);
        if (output_it == named_outputs.end()) {
            throw std::runtime_error("Missing required gradient accumulator for backward stamp: " + grad_output_name);
        }

        auto input_it = named_inputs.find(wrt_name);
        if (input_it == named_inputs.end()) {
            throw std::runtime_error("Missing forward input required to validate backward accumulator: " + wrt_name);
        }

        const Tensor& accumulator = output_it->second;
        const Tensor& wrt_input = input_it->second;

        std::vector<uint64_t> expected_dims;

        auto expected_it = expected_output_shapes.find(grad_output_name);
        if (expected_it != expected_output_shapes.end() && !expected_it->second.empty()) {
            expected_dims = expected_it->second;
        } else {
            expected_dims = wrt_input.getDimensions();
        }

        if (!outputDimensionsMatchIgnoringSingletons(accumulator.getDimensions(), expected_dims)) {
            throw std::runtime_error("Gradient accumulator tensor dimensions are incompatible for output '" + grad_output_name +
                                     "'. Expected compatible with " + dimsToString(expected_dims) + ", got " +
                                     dimsToString(accumulator.getDimensions()) + ".");
        }

        const std::optional<DataType> preferred_dtype = preferredBackwardGradBufferDType(backward_config.value(), wrt_name);
        const DataType expected_dtype = preferred_dtype.has_value() ? preferred_dtype.value() : wrt_input.getDataType();
        if (accumulator.getDataType() != expected_dtype) {
            throw std::runtime_error("Gradient accumulator tensor dtype mismatch for output '" + grad_output_name + "'.");
        }

        if (accumulator.getPlacement().getMemDevice() != wrt_input.getPlacement().getMemDevice() ||
            accumulator.getPlacement().getDeviceNum() != wrt_input.getPlacement().getDeviceNum()) {
            throw std::runtime_error("Gradient accumulator tensor placement mismatch for output '" + grad_output_name + "'.");
        }
    }
}

static std::unordered_map<std::string, std::vector<uint64_t>> mergeRequestedOutputShapesWithProvidedOutputs(
    const std::unordered_map<std::string, Tensor>& provided_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_output_shapes,
    const std::optional<BackwardEquationConfig>& backward_config = std::nullopt) {
    std::unordered_map<std::string, std::vector<uint64_t>> effective = requested_output_shapes;
    const std::unordered_set<std::string> backward_grad_output_names = backwardGradOutputNames(backward_config);

    for (const auto& [name, output] : provided_outputs) {
        auto requested_it = effective.find(name);
        if (requested_it != effective.end() && !requested_it->second.empty() && !backward_grad_output_names.contains(name)) {
            verifyRequestedOutputLayout(output.getDimensions(), requested_it->second);
        }
        effective[name] = output.getDimensions();
    }

    return effective;
}

std::shared_ptr<StampedEquation> FusedEquation::stampEquation(const std::shared_ptr<CompiledEquation>& compiledEquation,
                                                              const std::vector<std::string>& inputNames,
                                                              std::vector<RuntimeInputValue>& inputs,
                                                              std::vector<Tensor>& outputs,
                                                              const Stream& stream) const {
    if (!compiledEquation) {
        throw std::runtime_error("Cannot stamp an empty compiled equation.");
    }

    if (outputs.size() != compiledEquation->numOutputs()) {
        throw std::runtime_error("Wrong number of outputs passed to FusedEquation::stampEquation.");
    }

    if (inputs.size() != compiledEquation->numInputs()) {
        throw std::runtime_error("Wrong number of inputs passed to FusedEquation::stampEquation.");
    }
    if (inputNames.size() != inputs.size()) {
        throw std::runtime_error("Wrong number of input names passed to FusedEquation::stampEquation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("FusedEquation::stampEquation requires at least one output tensor.");
    }

    for (uint64_t i = 0; i < inputs.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::Tensor) {
            if (!runtimeInputIsTensor(inputs[i])) {
                throw std::runtime_error("FusedEquation::stampEquation expected tensor input at slot " + std::to_string(i) + ".");
            }
            const StridedSpan input = runtimeInputStridedSpan(inputs[i]);
            if (!input.isInitialized()) {
                throw std::runtime_error("Input tensor is not initialized.");
            }
            if (input.getDataType() != compiledEquation->input_dtypes[i]) {
                throw std::runtime_error("Input tensor data type mismatch.");
            }
            if (input.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
                throw std::runtime_error("Input tensor GPU mismatch.");
            }
        } else if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            if (!std::holds_alternative<float>(inputs[i])) {
                throw std::runtime_error("FusedEquation::stampEquation expected runtime scalar input at slot " + std::to_string(i) + ".");
            }
            if (compiledEquation->input_dtypes[i] != DataType::FP32) {
                throw std::runtime_error("Runtime scalar inputs currently require FP32 compiled input dtype.");
            }
        } else {
            if (!runtimeInputIsTensorScalarBinding(inputs[i])) {
                throw std::runtime_error("FusedEquation::stampEquation expected tensor runtime scalar input at slot " + std::to_string(i) +
                                         ".");
            }
            const TensorScalarBinding& binding = runtimeInputTensorScalarBinding(inputs[i]);
            if (!binding.buffer.isInitialized()) {
                throw std::runtime_error("Tensor runtime scalar buffer is not initialized.");
            }
            if (binding.buffer.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
                throw std::runtime_error("Tensor runtime scalar buffer must be on GPU.");
            }
            if (binding.buffer.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
                throw std::runtime_error("Tensor runtime scalar buffer GPU mismatch.");
            }
            if (binding.sourceDType != compiledEquation->input_dtypes[i]) {
                throw std::runtime_error("Tensor runtime scalar source dtype mismatch.");
            }
            const size_t bytes_needed = binding.byteOffset + dataTypeSizeBytes(binding.sourceDType);
            if (bytes_needed > binding.buffer.getArraySizeInBytes()) {
                throw std::runtime_error("Tensor runtime scalar binding exceeds backing buffer size.");
            }
        }
    }

    for (size_t i = 0; i < outputs.size(); ++i) {
        const Tensor& output = outputs[i];
        if (!output.isInitialized()) {
            throw std::runtime_error("Output tensor is not initialized.");
        }
        if (output.getDescriptor().getDataType() != compiledEquation->output_dtypes[i]) {
            throw std::runtime_error("Output tensor data type mismatch.");
        }
        if (output.getPlacement().getDeviceNum() != compiledEquation->deviceNum) {
            throw std::runtime_error("Output tensor GPU mismatch.");
        }
    }

    return make_shared<StampedEquation>(compiledEquation, inputNames, inputs, outputs, stream);
}

StampedExecutionPlan FusedEquation::stampSingleOutput(const std::unordered_map<std::string, Tensor>& inputs,
                                                      const Stream& stream,
                                                      const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
                                                      const std::optional<Tensor>& preallocated_output,
                                                      const std::vector<uint64_t>& requestedOutputShape) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    std::unordered_map<std::string, Tensor> preallocated_outputs{};

    const auto outputNames = getOutputNames();
    if (outputNames.size() != 1) {
        throw std::runtime_error("Single-output stamp overload called on an equation that does not have exactly one output.");
    }
    if (outputNames.front() != "output") {
        throw std::runtime_error(
            "Single-output stamp overload requires the sole named output to be \"output\" when a preallocated "
            "output tensor is provided.");
    }

    if (preallocated_output.has_value()) {
        preallocated_outputs["output"] = preallocated_output.value();
    }

    return stamp(inputs, stream, tensor_scalar_inputs, preallocated_outputs, makeSingleOutputRequestedShapeMap(requestedOutputShape));
}

StampedExecutionPlan FusedEquation::stamp(const std::unordered_map<std::string, Tensor>& inputs,
                                          const Stream& stream,
                                          const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
                                          const std::unordered_map<std::string, Tensor>& preallocated_outputs,
                                          const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    if (requiresForwardExecutionForBackward()) {
        throwStandaloneBackwardRequiresForwardExecution();
    }
    return stampImpl(inputs,
                     stream,
                     tensor_scalar_inputs,
                     preallocated_outputs,
                     requestedOutputShapes,
                     false);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValues(
    const std::vector<uint32_t>& logical_forward_node_indices,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    static const std::vector<uint32_t> no_preactivation_nodes;
    return stampRetainingForwardValues(logical_forward_node_indices,
                                       no_preactivation_nodes,
                                       inputs,
                                       stream,
                                       tensor_scalar_inputs,
                                       preallocated_outputs,
                                       requestedOutputShapes);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValues(
    const std::vector<uint32_t>& logical_forward_node_indices,
    const std::vector<uint32_t>& logical_forward_preactivation_node_indices,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    if (logical_forward_node_indices.empty() && logical_forward_preactivation_node_indices.empty()) {
        return stamp(inputs, stream, tensor_scalar_inputs, preallocated_outputs, requestedOutputShapes);
    }
    if (backward_config.has_value()) {
        throw std::runtime_error("stampRetainingForwardValues is only valid for a real forward equation.");
    }
    if (outputs_template.isConditional()) {
        throw std::runtime_error("stampRetainingForwardValues does not yet support conditional forward equations.");
    }

    std::vector<uint32_t> normalized_nodes = logical_forward_node_indices;
    std::sort(normalized_nodes.begin(), normalized_nodes.end());
    normalized_nodes.erase(std::unique(normalized_nodes.begin(), normalized_nodes.end()), normalized_nodes.end());

    std::vector<uint32_t> normalized_preactivation_nodes = logical_forward_preactivation_node_indices;
    std::sort(normalized_preactivation_nodes.begin(), normalized_preactivation_nodes.end());
    normalized_preactivation_nodes.erase(
        std::unique(normalized_preactivation_nodes.begin(), normalized_preactivation_nodes.end()),
        normalized_preactivation_nodes.end());

    for (uint32_t node_idx : normalized_preactivation_nodes) {
        if (!keepsPreactivationNode(*outputs_template.expr, node_idx)) {
            throw std::runtime_error("A retained forward pre-activation must name a direct Conv1D fold or a direct convNd node; node " +
                                     std::to_string(node_idx) + " is not one.");
        }
    }

    FusedEquation retained_equation(outputs_template,
                                    device_num,
                                    use_fast_math,
                                    base_signature,
                                    std::nullopt,
                                    std::move(normalized_nodes),
                                    std::move(normalized_preactivation_nodes));
    return retained_equation.stampImpl(inputs,
                                       stream,
                                       tensor_scalar_inputs,
                                       preallocated_outputs,
                                       requestedOutputShapes,
                                       false);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValues(
    const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
    const ConditionalForwardRetentionMap& logical_forward_preactivation_node_indices_by_branch_path,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    return stampRetainingForwardValuesImpl(logical_forward_node_indices_by_branch_path,
                                           logical_forward_preactivation_node_indices_by_branch_path,
                                           inputs,
                                           stream,
                                           tensor_scalar_inputs,
                                           preallocated_outputs,
                                           requestedOutputShapes,
                                           false);
}

StampedExecutionPlan FusedEquation::stampRetainingForwardValuesImpl(
    const ConditionalForwardRetentionMap& logical_forward_node_indices_by_branch_path,
    const ConditionalForwardRetentionMap& logical_forward_preactivation_node_indices_by_branch_path,
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
    bool allow_unlinked_backward_for_cross_plan_linking) const {
    if (logical_forward_node_indices_by_branch_path.empty() &&
        logical_forward_preactivation_node_indices_by_branch_path.empty()) {
        return stampImpl(inputs,
                         stream,
                         tensor_scalar_inputs,
                         preallocated_outputs,
                         requestedOutputShapes,
                         allow_unlinked_backward_for_cross_plan_linking);
    }
    if (backward_config.has_value()) {
        throw std::runtime_error("stampRetainingForwardValues is only valid for a real forward equation.");
    }

    ConditionalForwardRetentionMap normalized_nodes =
        normalizeConditionalForwardRetentionMap(logical_forward_node_indices_by_branch_path);
    ConditionalForwardRetentionMap normalized_aux =
        normalizeConditionalForwardRetentionMap(logical_forward_preactivation_node_indices_by_branch_path);

    if (!outputs_template.isConditional()) {
        const ConditionalBranchPath flat_path;
        auto flat_nodes_it = normalized_nodes.find(flat_path);
        auto flat_aux_it = normalized_aux.find(flat_path);
        if ((normalized_nodes.size() > (flat_nodes_it == normalized_nodes.end() ? 0U : 1U)) ||
            (normalized_aux.size() > (flat_aux_it == normalized_aux.end() ? 0U : 1U))) {
            throw std::runtime_error(
                "Flat forward retained-value stamping received a non-empty conditional branch path.");
        }
        const std::vector<uint32_t> flat_nodes =
            flat_nodes_it == normalized_nodes.end() ? std::vector<uint32_t>{} : flat_nodes_it->second;
        const std::vector<uint32_t> flat_aux =
            flat_aux_it == normalized_aux.end() ? std::vector<uint32_t>{} : flat_aux_it->second;

        for (uint32_t node_idx : flat_aux) {
            if (!outputs_template.expr || !keepsPreactivationNode(*outputs_template.expr, node_idx)) {
                throw std::runtime_error("A retained forward pre-activation must name a direct Conv1D fold or a direct convNd node; node " +
                                         std::to_string(node_idx) + " is not one.");
            }
        }

        FusedEquation retained_equation(outputs_template,
                                        device_num,
                                        use_fast_math,
                                        base_signature,
                                        std::nullopt,
                                        flat_nodes,
                                        flat_aux);
        return retained_equation.stampImpl(inputs,
                                           stream,
                                           tensor_scalar_inputs,
                                           preallocated_outputs,
                                           requestedOutputShapes,
                                           allow_unlinked_backward_for_cross_plan_linking);
    }

    FusedEquation retained_equation(outputs_template,
                                    device_num,
                                    use_fast_math,
                                    base_signature,
                                    std::nullopt,
                                    {},
                                    {},
                                    std::move(normalized_nodes),
                                    std::move(normalized_aux));
    return retained_equation.stampImpl(inputs,
                                       stream,
                                       tensor_scalar_inputs,
                                       preallocated_outputs,
                                       requestedOutputShapes,
                                       allow_unlinked_backward_for_cross_plan_linking);
}

PhysicalOutputs FusedEquation::physicalOutputsForTrainingBackward(
    const std::unordered_map<std::string, Tensor>& inputs,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs) const {
    if (backward_config.has_value()) {
        throw std::runtime_error("physicalOutputsForTrainingBackward is only valid for a real forward equation.");
    }
    if (!outputs_template.expr) {
        throw std::runtime_error("physicalOutputsForTrainingBackward requires a non-null forward expression.");
    }

    const std::unordered_map<uint32_t, RuntimeInputValue> root_values =
        bindRootInputsForCompilation(inputs, {}, tensor_scalar_inputs, {});

    if (outputs_template.isConditional()) {
        const std::unordered_map<std::string, RuntimeInputValue> values_by_name =
            runtimeInputValuesByName(root_inputs, root_values);
        PhysicalOutputs resolved_outputs = clonePhysicalOutputsTree(outputs_template);
        PhysicalOutputs dtype_view = clonePhysicalOutputsTree(outputs_template);
        resolvePhysicalOutputsTreeDTypesInPlace(dtype_view, values_by_name);
        optimizePhysicalOutputsTreeForTrainingBackwardInPlace(resolved_outputs, dtype_view, values_by_name);
        resolvePhysicalOutputsTreeDTypesInPlace(resolved_outputs, values_by_name);
        return resolved_outputs;
    }

    const RuntimeDTypeKey dtype_key = makeRuntimeDTypeKey(root_inputs, root_values);

    PhysicalOutputs resolved_outputs = outputs_template;
    resolved_outputs.expr = std::make_shared<PhysicalExpression>(*outputs_template.expr);

    PhysicalOutputs dtype_view = resolved_outputs;
    dtype_view.expr = std::make_shared<PhysicalExpression>(*resolved_outputs.expr);
    resolveOutputsDTypesInPlace(dtype_view, dtype_key.root_input_dtypes);

    optimizeExpressionGemmPatternsInPlace(*resolved_outputs.expr, root_values, dtype_view.expr.get());
    resolveOutputsDTypesInPlace(resolved_outputs, dtype_key.root_input_dtypes);
    return resolved_outputs;
}

StampedExecutionPlan FusedEquation::stampForImmediateCrossPlanBackwardLinking(
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes) const {
    return stampImpl(inputs,
                     stream,
                     tensor_scalar_inputs,
                     preallocated_outputs,
                     requestedOutputShapes,
                     true);
}

std::pair<StampedExecutionPlan, StampedExecutionPlan> FusedEquation::stampForwardBackwardPair(
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_backward_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requested_backward_output_shapes) const {
    if (!backward_config.has_value()) {
        throw std::runtime_error("stampForwardBackwardPair is only valid on an equation returned by compileBackward().");
    }
    if (!backward_config->forward_outputs_template.expr) {
        throw std::runtime_error("stampForwardBackwardPair requires non-null forward expression metadata.");
    }
    if (accumulatesIntoGradOutputs(backward_config) && preallocated_backward_outputs.empty()) {
        throw std::runtime_error(
            "stampForwardBackwardPair with accumulate_grad_outputs=true requires caller-provided gradient output tensors.");
    }

    FusedEquation forward_equation =
        FusedEquation::compileWithOptions(backward_config->forward_outputs_template, device_num, use_fast_math);
    const std::unordered_map<std::string, Tensor> forward_inputs =
        filterTensorInputsForOutputs(backward_config->forward_outputs_template, inputs);
    const std::unordered_map<std::string, TensorScalarBinding> forward_tensor_scalar_inputs =
        filterTensorScalarInputsForOutputs(backward_config->forward_outputs_template, tensor_scalar_inputs);

    // Differentiate the same retention-aware forward representation that the real
    // paired forward will stamp. This is the low-level analogue of CustomLayer's
    // training preview and prevents a fused GELU preview from asking backward for
    // state the real forward cannot provide.
    PhysicalOutputs forward_outputs =
        forward_equation.physicalOutputsForTrainingBackward(forward_inputs, forward_tensor_scalar_inputs);
    if (!forward_outputs.expr) {
        throw std::runtime_error("stampForwardBackwardPair training preview produced a null forward expression.");
    }

    std::unordered_map<std::string, std::vector<uint64_t>> forward_input_dims;
    forward_input_dims.reserve(forward_outputs.expr->inputs.size());
    for (const NamedInput& forward_input : forward_outputs.expr->inputs) {
        if (forward_input.kind != NamedInput::Kind::Tensor) {
            continue;
        }
        auto value_it = forward_inputs.find(forward_input.name);
        if (value_it == forward_inputs.end()) {
            throw std::runtime_error(
                "stampForwardBackwardPair is missing required real-forward tensor input: " + forward_input.name);
        }
        forward_input_dims.emplace(forward_input.name, value_it->second.getDimensions());
    }

    // As a layer's (CustomLayer): the forward's outputs are at hand, so ReLU's gradient and its like is taken at the result, and
    // the forward need not keep what the activation reads.
    const SavedForwardValueInputNames gradients_at_results = gradientAtResultInputNames(forward_outputs);
    BackwardBuildResult backward_build;
    if (backward_config->upstream_input_names_by_output.has_value()) {
        std::unordered_map<std::string, DataType> upstream_input_dtypes_by_output;
        upstream_input_dtypes_by_output.reserve(backward_config->upstream_input_names_by_output->size());
        for (const auto& [output_name, upstream_input_name] : backward_config->upstream_input_names_by_output.value()) {
            auto upstream_it = inputs.find(upstream_input_name);
            if (upstream_it == inputs.end()) {
                throw std::runtime_error(
                    "stampForwardBackwardPair is missing upstream gradient input: " + upstream_input_name);
            }
            upstream_input_dtypes_by_output.emplace(output_name, upstream_it->second.getDataType());
        }
        backward_build = buildBackwardOutputsWithForwardValueRequirements(
            forward_outputs,
            backward_config->wrt_names,
            backward_config->upstream_input_names_by_output.value(),
            upstream_input_dtypes_by_output,
            forward_input_dims,
            backward_config->accumulate_grad_outputs,
            gradients_at_results);
    } else {
        backward_build = buildBackwardOutputsWithForwardValueRequirements(
            forward_outputs,
            backward_config->wrt_names,
            std::nullopt,
            forward_input_dims,
            backward_config->accumulate_grad_outputs,
            gradients_at_results);
    }

    ConditionalForwardRetentionMap retained_forward_nodes;
    ConditionalForwardRetentionMap retained_forward_preactivation_nodes;
    for (const ForwardValueRequirement& requirement : backward_build.forward_value_requirements) {
        if (requirement.forward_node_index == UINT32_MAX || requirement.backward_input_name.empty()) {
            throw std::runtime_error("stampForwardBackwardPair received an incomplete retained-forward requirement.");
        }
        switch (requirement.kind) {
            case ForwardValueRequirementKind::NodeOutput:
                retained_forward_nodes[requirement.conditional_branch_path].push_back(requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::Preactivation:
                retained_forward_preactivation_nodes[requirement.conditional_branch_path].push_back(
                    requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::ConditionalPredicate:
                // Conditional predicates are already materialized by the real
                // forward's predicate child plan; no hidden forward output is
                // needed. The branch path is sufficient to resolve the tensor.
                break;
            default:
                throw std::runtime_error("stampForwardBackwardPair received an unknown retained-forward requirement kind.");
        }
    }
    retained_forward_nodes = normalizeConditionalForwardRetentionMap(std::move(retained_forward_nodes));
    retained_forward_preactivation_nodes =
        normalizeConditionalForwardRetentionMap(std::move(retained_forward_preactivation_nodes));

    StampedExecutionPlan forward_plan = forward_equation.stampRetainingForwardValues(
        retained_forward_nodes,
        retained_forward_preactivation_nodes,
        forward_inputs,
        stream,
        forward_tensor_scalar_inputs);

    std::unordered_map<std::string, Tensor> available_backward_inputs = inputs;
    if (accumulatesIntoGradOutputs(backward_config)) {
        for (const std::string& wrt_name : backward_config->wrt_names) {
            const std::string grad_name = wrt_name + "_grad";
            auto grad_it = preallocated_backward_outputs.find(grad_name);
            if (grad_it == preallocated_backward_outputs.end()) {
                throw std::runtime_error(
                    "stampForwardBackwardPair is missing caller-provided accumulation tensor: " + grad_name);
            }
            available_backward_inputs[grad_name] = grad_it->second;
        }
    }

    for (const ForwardValueRequirement& requirement : backward_build.forward_value_requirements) {
        Tensor retained;
        switch (requirement.kind) {
            case ForwardValueRequirementKind::NodeOutput:
                retained = forward_plan.retainedForwardValue(
                    requirement.conditional_branch_path, requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::Preactivation:
                retained = forward_plan.retainedForwardPreactivation(
                    requirement.conditional_branch_path, requirement.forward_node_index);
                break;
            case ForwardValueRequirementKind::ConditionalPredicate:
                retained = forward_plan.retainedConditionalPredicate(requirement.conditional_branch_path);
                break;
            default:
                throw std::runtime_error("stampForwardBackwardPair received an unknown retained-forward requirement kind.");
        }
        available_backward_inputs[requirement.backward_input_name] = retained;
    }

    const std::unordered_map<std::string, Tensor> backward_inputs =
        filterTensorInputsForOutputs(backward_build.outputs, available_backward_inputs);
    const std::unordered_map<std::string, TensorScalarBinding> backward_tensor_scalar_inputs =
        filterTensorScalarInputsForOutputs(backward_build.outputs, tensor_scalar_inputs);

    FusedEquation backward_equation =
        FusedEquation::compileWithOptions(backward_build.outputs, device_num, use_fast_math);
    StampedExecutionPlan backward_plan = backward_equation.stampForImmediateCrossPlanBackwardLinking(
        backward_inputs,
        stream,
        backward_tensor_scalar_inputs,
        preallocated_backward_outputs,
        requested_backward_output_shapes);
    backward_plan.linkRmsNormBackwardStatesFrom(forward_plan);
    backward_plan.linkLayerNormBackwardStatesFrom(forward_plan);
    backward_plan.linkAttentionBackwardStatesFrom(forward_plan);
    backward_plan.linkReduceMinMaxBackwardWinnersFrom(forward_plan);
    backward_plan.linkPackedTailSanitizationsFrom(forward_plan);
    backward_plan.linkDirectConv1dKeptPreactivationsFrom(forward_plan);
    // Cross-plan state linking can change the tensor/state bindings captured by
    // conditional child operations. Re-capture both sides now, while still in
    // stamping, so runtime only launches finalized CUDA graphs.
    forward_plan.rebuildConditionalGraphsAfterCrossPlanLinking();
    backward_plan.rebuildConditionalGraphsAfterCrossPlanLinking();
    detail::auditBackwardAgainstForwardIfEnabled(forward_plan, backward_plan);  // THOR_EXPRESSION_PLAN_AUDIT

    return {std::move(forward_plan), std::move(backward_plan)};
}

// True when a final output (a public output or a retained forward value) is this value or a view of it.
bool FusedEquation::StampContext::valueIsHandedOut(uint32_t value_id) const {
    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        std::unordered_set<uint32_t> visited;
        for (uint32_t current = final_output.value_id; visited.insert(current).second;) {
            if (current == value_id) {
                return true;
            }
            auto alias_it = alias_by_value_id.find(current);
            if (alias_it == alias_by_value_id.end()) {
                break;
            }
            current = alias_it->second.source_value_id;
        }
    }
    return persistent_value_ids.contains(value_id);
}

// The dimension markers of a runtime alias (ExprShapeRules: copy the source's extent, infer the extent).
static constexpr uint64_t kAliasCopyDim = 0;
static constexpr uint64_t kAliasInferDim = std::numeric_limits<uint64_t>::max();

// True when every alias from value_id to its ultimate source keeps the source's dense layout: a dense reshape, or a
// strided view at offset 0 whose strides are dense apart from extent-one axes (applyAvailableValueAliases makes such a
// view a reshaped Tensor).
static bool aliasChainIsDenseLayout(const std::unordered_map<uint32_t, CompiledValueAlias>& alias_by_value_id, uint32_t value_id) {
    std::unordered_set<uint32_t> visited;
    for (auto it = alias_by_value_id.find(value_id); it != alias_by_value_id.end(); it = alias_by_value_id.find(it->second.source_value_id)) {
        if (!visited.insert(it->first).second) {
            return false;
        }
        const CompiledValueAlias& alias = it->second;
        if (alias.strides.empty()) {
            continue;
        }
        if (alias.element_offset != 0 || alias.strides.size() != alias.dimensions.size()) {
            return false;
        }
        uint64_t dense_stride = 1;
        for (size_t axis = alias.dimensions.size(); axis-- > 0;) {
            const uint64_t dim = alias.dimensions[axis];
            if (dim == kAliasCopyDim || dim == kAliasInferDim) {
                return false;
            }
            if (dim != 1 && alias.strides[axis] != dense_stride) {
                return false;
            }
            dense_stride *= dim;
        }
    }
    return true;
}

std::optional<uint32_t> FusedEquation::StampContext::ultimateAliasSourceValueId(uint32_t value_id) const {
    uint32_t current = value_id;
    bool traversed_alias = false;
    std::unordered_set<uint32_t> visited;
    while (true) {
        auto alias_it = alias_by_value_id.find(current);
        if (alias_it == alias_by_value_id.end()) {
            return traversed_alias ? std::optional<uint32_t>(current) : std::nullopt;
        }
        if (!visited.insert(current).second) {
            throw std::runtime_error("Cycle detected while resolving reshape alias source value.");
        }
        current = alias_it->second.source_value_id;
        traversed_alias = true;
    }
}

std::optional<Tensor> FusedEquation::StampContext::preallocatedDestinationForStageOutput(const CompiledStageOutput& stage_output) const {
    auto named_it = preallocated_final_outputs_by_name.find(stage_output.name);
    if (named_it != preallocated_final_outputs_by_name.end()) {
        return named_it->second;
    }
    auto direct_it = direct_preallocated_final_by_value_id.find(stage_output.value_id);
    if (direct_it != direct_preallocated_final_by_value_id.end()) {
        return direct_it->second;
    }
    auto value_it = preallocated_outputs_by_source_value_id.find(stage_output.value_id);
    if (value_it != preallocated_outputs_by_source_value_id.end()) {
        return value_it->second;
    }
    return std::nullopt;
}

std::optional<Tensor> FusedEquation::StampContext::preallocatedForStageOutput(const CompiledStageOutput& stage_output,
                                                                              const std::vector<uint64_t>& output_dims) const {
    std::optional<Tensor> destination = preallocatedDestinationForStageOutput(stage_output);
    if (!destination.has_value()) {
        return std::nullopt;
    }
    // Reached only through an alias of this value (not by its own name or value): the caller's tensor holds this value
    // when it has as many elements; otherwise the alias is not the whole value, and the stage writes a tensor of its own.
    const bool through_alias_only = !preallocated_final_outputs_by_name.contains(stage_output.name) &&
                                    !direct_preallocated_final_by_value_id.contains(stage_output.value_id);
    if (through_alias_only) {
        uint64_t elements = 1;
        for (uint64_t dim : output_dims) {
            if (dim == kAliasCopyDim || dim == kAliasInferDim) {
                elements = 0;
                break;
            }
            elements *= dim;
        }
        if (elements != destination->getTotalNumElements()) {
            return std::nullopt;
        }
    }
    Tensor tensor = destination.value();
    std::vector<uint64_t> resolved_output_dims;
    try {
        resolved_output_dims = resolveDynamicAliasDims(tensor.getDimensions(), output_dims, true, "Preallocated stage output alias");
    } catch (const std::runtime_error& error) {
        auto dimsText = [](const std::vector<uint64_t>& dims) {
            std::string text = "[";
            for (size_t i = 0; i < dims.size(); ++i)
                text += (i == 0 ? "" : ", ") + std::to_string(dims[i]);
            return text + "]";
        };
        throw std::runtime_error("Preallocated output '" + stage_output.name + "' has dimensions " + dimsText(tensor.getDimensions()) +
                                 ", incompatible with the stage output shape " + dimsText(output_dims) + " (" + error.what() + ")");
    }
    tensor.reshape(resolved_output_dims);
    return tensor;
}

std::optional<Tensor> FusedEquation::StampContext::planTemporaryForStageOutput(const CompiledStageOutput& stage_output,
                                                                               DataType dtype,
                                                                               const std::vector<uint64_t>& output_dims,
                                                                               const TensorPlacement& output_placement) {
    if (plan_temporaries == nullptr || persistent_value_ids.contains(stage_output.value_id) || output_dims.empty()) {
        return std::nullopt;
    }
    if (output_placement.getMemDevice() != TensorPlacement::MemDevices::GPU ||
        output_placement.getDeviceNum() != stream.getGpuNum()) {
        return std::nullopt;
    }
    const TensorDescriptor descriptor(dtype, output_dims);
    if (descriptor.getTotalNumElements() == 0) {
        return std::nullopt;
    }
    uint64_t offset = 0;
    std::shared_ptr<PlanTemporaryArena> arena =
        plan_temporaries->reserve(stream, descriptor.getArraySizeInBytes(), offset);
    if (arena == nullptr) {
        return std::nullopt;
    }
    plan_temporary_arena = arena;
    Tensor temporary = Tensor::onBorrowedMemory(output_placement, descriptor, static_cast<char*>(arena->base()) + offset, arena);
    // Whatever the stream's previous plan left in these bytes is not this plan's: under THOR_RAGGED_POISON_TAILS a
    // read of them before the producer writes them is NaN.
    if (raggedTailPoisonCovers(dtype)) poisoned_before_run.push_back(temporary);
    return temporary;
}

std::optional<Tensor> FusedEquation::StampContext::inputToWriteOver(const CompiledExecutionStage& stage,
                                                                    const CompiledEquation& compiled,
                                                                    size_t output_idx,
                                                                    const std::vector<RuntimeInputValue>& stage_inputs,
                                                                    const std::vector<std::vector<uint64_t>>& output_dims,
                                                                    const TensorPlacement& output_placement) const {
    if (may_write_over.empty() || !ScopedKernelFusion::active() || plan_temporaries == nullptr || persistent_value_ids.contains(stage.outputs[output_idx].value_id)) return std::nullopt;
    const TensorDescriptor output(compiled.output_dtypes.at(output_idx), output_dims[output_idx]);
    const auto sourceOf = [&](uint32_t value_id) {  // whose storage the value is in
        for (auto alias = alias_by_value_id.find(value_id); alias != alias_by_value_id.end(); alias = alias_by_value_id.find(value_id)) value_id = alias->second.source_value_id;
        return value_id;
    };
    for (size_t i = 0; i < stage_inputs.size(); ++i) {
        const Tensor* const input = std::get_if<Tensor>(&stage_inputs[i]);
        if (input == nullptr || std::find(may_write_over.begin(), may_write_over.end(), input->getTensorId()) == may_write_over.end()) continue;
        if (!input->isInitialized() || input->valuesReleased() || !input->isDenseContiguous() || input->getPlacement() != output_placement || input->getDataType() != output.getDataType() ||
            input->getTotalNumElements() != output.getTotalNumElements())
            continue;
        // Nothing else of the plan reads it, or hands it out.
        const uint32_t source = sourceOf(stage.input_value_ids[i]);
        size_t reads = 0;
        for (const CompiledExecutionStage& other : compiled_outputs->stages)
            reads += static_cast<size_t>(std::count_if(other.input_value_ids.begin(), other.input_value_ids.end(), [&](uint32_t value_id) { return sourceOf(value_id) == source; }));
        const bool handed_out = std::any_of(compiled_outputs->final_outputs.begin(), compiled_outputs->final_outputs.end(), [&](const CompiledStageOutput& final_output) { return sourceOf(final_output.value_id) == source; });
        const auto isInput = [&](const auto& named) { return named.second.isInitialized() && !named.second.valuesReleased() && named.second.template getMemPtr<void>() == input->getMemPtr<void>(); };
        if (reads != 1 || handed_out || std::count_if(inputs.begin(), inputs.end(), isInput) != 1 || std::any_of(preallocated_outputs.begin(), preallocated_outputs.end(), isInput)) continue;
        // Each element is read where the same one is written: as the stitcher sees the stage's kernel.
        std::vector<StageFusionTensor> read, written;
        for (size_t r = 0; r < stage_inputs.size(); ++r) {
            const std::string name = "in" + std::to_string(r);
            if (const Tensor* const tensor = std::get_if<Tensor>(&stage_inputs[r]); tensor != nullptr)
                read.push_back({name, tensor->getDataType(), tensor->getDimensions()});
            else if (const TensorScalarBinding* const number = std::get_if<TensorScalarBinding>(&stage_inputs[r]); number != nullptr && number->sourceDType == DataType::INT64)
                read.push_back({name, DataType::INT64, {1}, number->byteOffset / sizeof(int64_t)});
        }
        if (read.size() != stage_inputs.size()) return std::nullopt;
        for (size_t o = 0; o < output_dims.size(); ++o) written.push_back({"out" + std::to_string(o), compiled.output_dtypes.at(o), output_dims[o]});
        const StageFusion fusion = compiled.stageFusion(stage, read, written);
        if (!fusion.fusable() || fusion.kernels.size() != 1 || fusion.kernels.front().source.separate_memory) return std::nullopt;
        const KernelStitcher::KernelSource& kernel = fusion.kernels.front().source;
        const auto byElement = [](const std::vector<KernelStitcher::KernelPort>& ports, const std::string& tensor) {
            return std::all_of(ports.begin(), ports.end(), [&](const KernelStitcher::KernelPort& port) { return port.tensor != tensor || port.access == KernelStitcher::PortAccess::Elementwise; });
        };
        if (!byElement(kernel.inputs, "in" + std::to_string(i)) || !byElement(kernel.outputs, "out" + std::to_string(output_idx))) continue;
        Tensor over = *input;
        over.reshape(output_dims[output_idx]);
        return over;
    }
    return std::nullopt;
}

bool FusedEquation::StampContext::readByActiveRowsAlone(uint32_t value_id) const {
    for (const auto& [alias_value_id, alias] : alias_by_value_id) {
        if (alias_value_id == value_id || alias.source_value_id == value_id) {
            return false;
        }
    }
    bool read = false;
    for (const CompiledExecutionStage& consumer : compiled_outputs->stages) {
        const size_t uses = static_cast<size_t>(std::count(consumer.input_value_ids.begin(), consumer.input_value_ids.end(), value_id));
        if (uses == 0) {
            continue;
        }
        if (consumer.kind != CompiledExecutionStage::Kind::DirectConv1d || !consumer.direct_conv1d || !consumer.direct_conv1d->ragged() ||
            uses != 1 || consumer.input_value_ids.front() != value_id) {
            return false;
        }
        read = true;
    }
    return read;
}

bool FusedEquation::StampContext::readByPackedRowMatmulsAlone(uint32_t value_id) const {
    std::unordered_set<uint32_t> ids = {value_id};
    for (bool grew = true; grew;) {
        grew = false;
        for (const auto& [alias_value_id, alias] : alias_by_value_id) {
            if (ids.contains(alias.source_value_id) && ids.insert(alias_value_id).second) {
                grew = true;
            }
        }
    }
    bool read = false;
    for (const CompiledExecutionStage& consumer : compiled_outputs->stages) {
        for (size_t i = 0; i < consumer.input_value_ids.size(); ++i) {
            if (!ids.contains(consumer.input_value_ids[i])) {
                continue;
            }
            if (consumer.kind != CompiledExecutionStage::Kind::Matmul || !consumer.matmul ||
                consumer.matmul->ragged_offsets_input_slot == UINT32_MAX) {
                return false;
            }
            const MatmulPackedRowBinding binding = consumer.matmul->packed_row_binding;
            const bool packed = (i == 0 && (binding == MatmulPackedRowBinding::RowsA || binding == MatmulPackedRowBinding::RowsAAndRowsB)) ||
                                (i == 1 && (binding == MatmulPackedRowBinding::RowsB || binding == MatmulPackedRowBinding::RowsAAndRowsB));
            if (!packed) {
                return false;
            }
            read = true;
        }
    }
    return read;
}

std::optional<uint64_t> FusedEquation::StampContext::runtimeInputTensorId(const RuntimeInputValue& value) {
    if (const Tensor* tensor = std::get_if<Tensor>(&value)) {
        return tensor->getTensorId();
    }
    if (const StridedSpan* span = std::get_if<StridedSpan>(&value)) {
        return span->getSourceTensor().getTensorId();  // reading a span reads its source
    }
    if (const TensorScalarBinding* binding = std::get_if<TensorScalarBinding>(&value)) {
        return binding->buffer.getTensorId();
    }
    return std::nullopt;
}

void FusedEquation::StampContext::appendUniqueTensorId(std::vector<uint64_t>& tensor_ids, uint64_t tensor_id) {
    if (std::find(tensor_ids.begin(), tensor_ids.end(), tensor_id) == tensor_ids.end()) {
        tensor_ids.push_back(tensor_id);
    }
}

FusedEquation::StampContext::DenseValue FusedEquation::StampContext::denseTensorForValue(uint32_t value_id) {
    auto value_it = values.find(value_id);
    if (value_it == values.end()) {
        throw std::runtime_error("Missing value for a dense-storage consumer.");
    }
    std::optional<uint32_t> producer_stage_idx;
    auto producer_it = producer_stage_by_value_id.find(value_id);
    if (producer_it != producer_stage_by_value_id.end()) {
        producer_stage_idx = producer_it->second;
    }
    if (const Tensor* tensor = std::get_if<Tensor>(&value_it->second)) {
        return DenseValue{*tensor, producer_stage_idx};
    }
    const StridedSpan* span = std::get_if<StridedSpan>(&value_it->second);
    if (span == nullptr) {
        throw std::runtime_error("A dense-storage consumer expected a tensor value.");
    }
    const Tensor& source = span->getSourceTensor();
    if (span->isDenseContiguous() && span->getStorage().offset == 0 &&
        span->getTotalNumElements() == source.getTotalNumElements()) {
        Tensor reshaped = source;
        reshaped.reshape(span->getDimensions());
        return DenseValue{reshaped, producer_stage_idx};
    }
    auto copy_it = dense_copy_by_value_id.find(value_id);
    if (copy_it != dense_copy_by_value_id.end()) {
        return copy_it->second;
    }

    Tensor dense(span->getPlacement(), span->getDescriptor());
    const uint32_t copy_stage_idx = static_cast<uint32_t>(stampedStages.size());
    std::vector<uint32_t> copy_dependencies;
    if (producer_stage_idx.has_value()) {
        copy_dependencies.push_back(producer_stage_idx.value());
    }
    stampedStages.emplace_back(std::make_shared<StampedDenseCopy>(*span, dense, stream), std::move(copy_dependencies));
    if (!aliased_preallocated_tensor_ids.empty()) {
        while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
            external_read_tensor_ids_by_stage.emplace_back();
            preallocated_write_tensor_ids_by_stage.emplace_back();
        }
        if (!producer_stage_idx.has_value() && aliased_preallocated_tensor_ids.contains(source.getTensorId())) {
            appendUniqueTensorId(external_read_tensor_ids_by_stage[copy_stage_idx], source.getTensorId());
        }
    }
    DenseValue copied{dense, copy_stage_idx};
    dense_copy_by_value_id.emplace(value_id, copied);
    return copied;
}

bool FusedEquation::StampContext::stageDependsOn(const std::vector<uint32_t>& direct_dependencies, uint32_t candidate_stage_idx) const {
    std::unordered_set<uint32_t> visited;
    std::function<bool(uint32_t)> visit = [&](uint32_t stage_idx) -> bool {
        if (stage_idx == candidate_stage_idx) {
            return true;
        }
        if (stage_idx >= stampedStages.size() || !visited.insert(stage_idx).second) {
            return false;
        }
        for (uint32_t dep : stampedStages[stage_idx].dependency_stage_indices) {
            if (visit(dep)) {
                return true;
            }
        }
        return false;
    };

    for (uint32_t dep : direct_dependencies) {
        if (visit(dep)) {
            return true;
        }
    }
    return false;
}

void FusedEquation::StampContext::ensurePackedValue(uint32_t value_id) {
    if (values.contains(value_id)) {
        return;
    }

    auto alias_it = alias_by_value_id.find(value_id);
    if (alias_it != alias_by_value_id.end()) {
        ensurePackedValue(alias_it->second.source_value_id);
        applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);
        if (values.contains(value_id)) {
            return;
        }
    }

    throw std::runtime_error("Missing logical packed value for staged execution plan.");
}

uint32_t FusedEquation::StampContext::ensurePackedTailSanitized(uint32_t value_id,
                                                                uint32_t offsets_value_id,
                                                                const Tensor& tensor,
                                                                const Tensor& offsets,
                                                                uint64_t ragged_batch_size,
                                                                uint64_t packed_row_capacity,
                                                                std::vector<uint32_t>& consumer_dependencies) {
    if (ragged_batch_size == 0 || packed_row_capacity == 0) {
        throw std::runtime_error("SANITIZE_PACKED_TAIL requires compiled packed-row metadata.");
    }

    auto producer_it = producer_stage_by_value_id.find(value_id);
    const uint64_t producer_generation =
        producer_it == producer_stage_by_value_id.end() ? 0 : static_cast<uint64_t>(producer_it->second) + 1;

    for (const PackedTailSanitizationBinding& binding : packed_tail_sanitizations) {
        const bool same_physical_generation =
            binding.tensor_id == tensor.getTensorId() &&
            binding.total_num_elements == tensor.getTotalNumElements() &&
            binding.producer_generation == producer_generation;
        if (!same_physical_generation) {
            continue;
        }
        if (binding.offsets_tensor_id != offsets.getTensorId() ||
            binding.offsets_total_num_elements != offsets.getTotalNumElements() ||
            binding.ragged_batch_size != ragged_batch_size ||
            binding.packed_row_capacity != packed_row_capacity) {
            throw std::runtime_error(
                "One packed physical value cannot be sanitized against conflicting row-partition metadata.");
        }
        if (std::find(consumer_dependencies.begin(), consumer_dependencies.end(), binding.stage_index) ==
            consumer_dependencies.end()) {
            consumer_dependencies.push_back(binding.stage_index);
        }
        return binding.stage_index;
    }

    std::vector<uint32_t> sanitize_dependencies;
    if (producer_it != producer_stage_by_value_id.end()) {
        sanitize_dependencies.push_back(producer_it->second);
    }
    auto offsets_producer_it = producer_stage_by_value_id.find(offsets_value_id);
    if (offsets_producer_it != producer_stage_by_value_id.end() &&
        std::find(sanitize_dependencies.begin(), sanitize_dependencies.end(), offsets_producer_it->second) ==
            sanitize_dependencies.end()) {
        sanitize_dependencies.push_back(offsets_producer_it->second);
    }
    std::sort(sanitize_dependencies.begin(), sanitize_dependencies.end());

    const uint32_t sanitize_stage_idx = static_cast<uint32_t>(stampedStages.size());
    std::shared_ptr<StampedSanitizePackedTail> sanitize = std::make_shared<StampedSanitizePackedTail>(
        tensor, offsets, ragged_batch_size, packed_row_capacity, stream);
    stampedStages.emplace_back(sanitize, std::move(sanitize_dependencies));
    packed_tail_sanitizations.push_back(PackedTailSanitizationBinding{
        .tensor_id = tensor.getTensorId(),
        .total_num_elements = tensor.getTotalNumElements(),
        .offsets_tensor_id = offsets.getTensorId(),
        .offsets_total_num_elements = offsets.getTotalNumElements(),
        .producer_generation = producer_generation,
        .ragged_batch_size = ragged_batch_size,
        .packed_row_capacity = packed_row_capacity,
        .stage_index = sanitize_stage_idx,
    });
    if (std::find(consumer_dependencies.begin(), consumer_dependencies.end(), sanitize_stage_idx) ==
        consumer_dependencies.end()) {
        consumer_dependencies.push_back(sanitize_stage_idx);
    }
    return sanitize_stage_idx;
}

StampedExecutionPlan FusedEquation::stampImpl(
    const std::unordered_map<std::string, Tensor>& inputs,
    const Stream& stream,
    const std::unordered_map<std::string, TensorScalarBinding>& tensor_scalar_inputs,
    const std::unordered_map<std::string, Tensor>& preallocated_outputs,
    const std::unordered_map<std::string, std::vector<uint64_t>>& requestedOutputShapes,
    bool allow_unlinked_backward_for_cross_plan_linking) const {
    if (outputs_template.isConditional()) {
        if (backward_config.has_value()) {
            if (accumulatesIntoGradOutputs(backward_config) && preallocated_outputs.empty()) {
                throw std::runtime_error(
                    "Backward equations compiled with accumulate_grad_outputs=true require caller-provided gradient output tensors when stamping.");
            }

            static const std::unordered_map<std::string, float> empty_scalar_inputs;
            const std::unordered_map<std::string, std::vector<uint64_t>> requested_output_shapes_with_outputs =
                mergeRequestedOutputShapesWithProvidedOutputs(preallocated_outputs, requestedOutputShapes, backward_config);
            std::unordered_map<uint32_t, RuntimeInputValue> compile_root_values =
                accumulatesIntoGradOutputs(backward_config)
                    ? bindRootInputs(inputs, empty_scalar_inputs, tensor_scalar_inputs, &preallocated_outputs)
                    : bindRootInputsForCompilation(
                          inputs, empty_scalar_inputs, tensor_scalar_inputs, requested_output_shapes_with_outputs);
            const auto effective_requested_output_shapes =
                defaultBackwardRequestedOutputShapes(
                    backward_config, root_inputs, compile_root_values, requested_output_shapes_with_outputs);

            if (accumulatesIntoGradOutputs(backward_config)) {
                validateBackwardAccumulationOutputs(
                    backward_config, inputs, preallocated_outputs, effective_requested_output_shapes);
            }

            PhysicalOutputs specialized_outputs = buildShapeSpecializedOutputs(compile_root_values);
            FusedEquation specialized_equation =
                FusedEquation::compileWithOptions(specialized_outputs, device_num, use_fast_math);

            std::unordered_map<std::string, Tensor> specialized_inputs =
                filterTensorInputsForOutputs(specialized_outputs, inputs);
            if (accumulatesIntoGradOutputs(backward_config)) {
                for (const auto& [name, tensor] : preallocated_outputs) {
                    if (std::any_of(specialized_outputs.expr->inputs.begin(),
                                    specialized_outputs.expr->inputs.end(),
                                    [&](const NamedInput& input) {
                                        return input.kind == NamedInput::Kind::Tensor && input.name == name;
                                    })) {
                        specialized_inputs[name] = tensor;
                    }
                }
            }

            return specialized_equation.stampImpl(
                specialized_inputs,
                stream,
                filterTensorScalarInputsForOutputs(specialized_outputs, tensor_scalar_inputs),
                preallocated_outputs,
                effective_requested_output_shapes,
                allow_unlinked_backward_for_cross_plan_linking);
        }
        const PhysicalConditionalOutputs& conditional = *outputs_template.conditional;

        FusedEquation predicate_equation = FusedEquation::compileWithOptions(conditional.predicate, device_num, use_fast_math);
        FusedEquation then_equation = FusedEquation::compileWithOptions(conditional.then_branch, device_num, use_fast_math);
        FusedEquation else_equation = FusedEquation::compileWithOptions(conditional.else_branch, device_num, use_fast_math);

        const ConditionalForwardRetentionMap then_retained_nodes =
            conditionalRetentionChild(conditional_retained_forward_value_node_indices, 0);
        const ConditionalForwardRetentionMap else_retained_nodes =
            conditionalRetentionChild(conditional_retained_forward_value_node_indices, 1);
        const ConditionalForwardRetentionMap then_retained_aux =
            conditionalRetentionChild(conditional_retained_forward_preactivation_node_indices, 0);
        const ConditionalForwardRetentionMap else_retained_aux =
            conditionalRetentionChild(conditional_retained_forward_preactivation_node_indices, 1);

        auto filter_tensor_inputs = [&](const FusedEquation& equation) {
            std::unordered_map<std::string, Tensor> filtered;
            for (const NamedInput& input : equation.root_inputs) {
                if (input.kind != NamedInput::Kind::Tensor) {
                    continue;
                }
                auto it = inputs.find(input.name);
                if (it != inputs.end()) {
                    filtered.emplace(input.name, it->second);
                }
            }
            return filtered;
        };
        auto filter_tensor_scalar_inputs = [&](const FusedEquation& equation) {
            std::unordered_map<std::string, TensorScalarBinding> filtered;
            for (const NamedInput& input : equation.root_inputs) {
                if (input.kind != NamedInput::Kind::TensorRuntimeScalar) {
                    continue;
                }
                auto it = tensor_scalar_inputs.find(input.name);
                if (it != tensor_scalar_inputs.end()) {
                    filtered.emplace(input.name, it->second);
                }
            }
            return filtered;
        };

        const auto predicate_inputs = filter_tensor_inputs(predicate_equation);
        const auto predicate_tensor_scalars = filter_tensor_scalar_inputs(predicate_equation);
        const auto then_inputs = filter_tensor_inputs(then_equation);
        const auto then_tensor_scalars = filter_tensor_scalar_inputs(then_equation);
        const auto else_inputs = filter_tensor_inputs(else_equation);
        const auto else_tensor_scalars = filter_tensor_scalar_inputs(else_equation);

        auto predicate_plan = std::make_shared<StampedExecutionPlan>(
            predicate_equation.stampImpl(
                predicate_inputs, stream, predicate_tensor_scalars, {}, {}, allow_unlinked_backward_for_cross_plan_linking));

        auto then_plan = std::make_shared<StampedExecutionPlan>(
            (then_retained_nodes.empty() && then_retained_aux.empty())
                ? then_equation.stampImpl(then_inputs,
                                          stream,
                                          then_tensor_scalars,
                                          preallocated_outputs,
                                          requestedOutputShapes,
                                          allow_unlinked_backward_for_cross_plan_linking)
                : then_equation.stampRetainingForwardValuesImpl(then_retained_nodes,
                                                                then_retained_aux,
                                                                then_inputs,
                                                                stream,
                                                                then_tensor_scalars,
                                                                preallocated_outputs,
                                                                requestedOutputShapes,
                                                                allow_unlinked_backward_for_cross_plan_linking));

        // Only the conditional's public outputs are shared between branches. A
        // retained value is branch-local backward state, not a conditional
        // output, so hidden retained outputs from the then plan must never be
        // passed as preallocated outputs to the else plan.
        const std::unordered_map<std::string, Tensor> then_final_outputs = then_plan->getFinalOutputs();
        std::unordered_map<std::string, Tensor> shared_outputs;
        shared_outputs.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            auto then_output_it = then_final_outputs.find(output.name);
            if (then_output_it == then_final_outputs.end()) {
                throw std::runtime_error(
                    "Conditional then branch did not materialize public output: " + output.name);
            }
            shared_outputs.emplace(output.name, then_output_it->second);
        }
        for (const auto& [name, tensor] : preallocated_outputs) {
            (void)tensor;
            if (shared_outputs.find(name) == shared_outputs.end()) {
                throw std::runtime_error("Preallocated conditional output tensor was not consumed by the then branch: " + name);
            }
        }

        auto else_plan = std::make_shared<StampedExecutionPlan>(
            (else_retained_nodes.empty() && else_retained_aux.empty())
                ? else_equation.stampImpl(else_inputs,
                                          stream,
                                          else_tensor_scalars,
                                          shared_outputs,
                                          requestedOutputShapes,
                                          allow_unlinked_backward_for_cross_plan_linking)
                : else_equation.stampRetainingForwardValuesImpl(else_retained_nodes,
                                                                else_retained_aux,
                                                                else_inputs,
                                                                stream,
                                                                else_tensor_scalars,
                                                                shared_outputs,
                                                                requestedOutputShapes,
                                                                allow_unlinked_backward_for_cross_plan_linking));

        std::vector<std::string> output_names;
        output_names.reserve(outputs_template.outputs.size());
        for (const NamedOutput& output : outputs_template.outputs) {
            output_names.push_back(output.name);
        }

        auto stamped_conditional = std::make_shared<StampedConditional>(
            std::move(predicate_plan),
            std::move(then_plan),
            std::move(else_plan),
            std::move(output_names),
            stream,
            allow_unlinked_backward_for_cross_plan_linking);

        std::vector<StampedExecutionStage> stages;
        stages.emplace_back(stamped_conditional);
        return StampedExecutionPlan(std::move(stages), std::move(shared_outputs), stream);
    }

    StampContext context(*this,
                         inputs,
                         stream,
                         tensor_scalar_inputs,
                         preallocated_outputs,
                         requestedOutputShapes,
                         allow_unlinked_backward_for_cross_plan_linking);
    return context.stamp();
}

StampedExecutionPlan FusedEquation::StampContext::stamp() {
    if (ScopedPlanTemporaries* const temporaries = ScopedPlanTemporaries::active(); temporaries != nullptr) may_write_over = temporaries->takeMayWriteOver();
    compileAndBindRootValues();
    checkRetainedForwardPreactivationRequests();
    routeFinalOutputsToPreallocatedStorage();
    markPersistentValues();
    stampStages();
    resolveFinalOutputs();
    if (addStorageAntiDependencies()) {
        reorderStagesTopologically();
    }
    return finishPlan();
}

void FusedEquation::StampContext::compileAndBindRootValues() {
    if (accumulatesIntoGradOutputs(equation.backward_config) && preallocated_outputs.empty()) {
        throw std::runtime_error(
            "Backward equations compiled with accumulate_grad_outputs=true require caller-provided gradient output tensors when stamping.");
    }

    static const std::unordered_map<std::string, float> empty_scalar_inputs;

    const std::unordered_map<std::string, std::vector<uint64_t>> requestedOutputShapesWithOutputs =
        mergeRequestedOutputShapesWithProvidedOutputs(preallocated_outputs, requestedOutputShapes, equation.backward_config);

    std::unordered_map<uint32_t, RuntimeInputValue> compile_root_values =
        accumulatesIntoGradOutputs(equation.backward_config)
            ? equation.bindRootInputs(inputs, empty_scalar_inputs, tensor_scalar_inputs, &preallocated_outputs)
            : equation.bindRootInputsForCompilation(inputs, empty_scalar_inputs, tensor_scalar_inputs, requestedOutputShapesWithOutputs);
    effectiveRequestedOutputShapes =
        defaultBackwardRequestedOutputShapes(equation.backward_config, equation.root_inputs, compile_root_values, requestedOutputShapesWithOutputs);

    if (accumulatesIntoGradOutputs(equation.backward_config)) {
        validateBackwardAccumulationOutputs(equation.backward_config, inputs, preallocated_outputs, effectiveRequestedOutputShapes);
    }

    compiled_outputs = equation.compileForRootValues(compile_root_values);

    values = accumulatesIntoGradOutputs(equation.backward_config)
                 ? compile_root_values
                 : equation.bindRootInputs(inputs, empty_scalar_inputs, tensor_scalar_inputs, {});

    preallocated_final_outputs_by_name = preallocated_outputs;

    alias_by_value_id.reserve(compiled_outputs->value_aliases.size());
    for (const CompiledValueAlias& alias : compiled_outputs->value_aliases) {
        alias_by_value_id.emplace(alias.value_id, alias);
    }
}

void FusedEquation::StampContext::checkRetainedForwardPreactivationRequests() {
    // Each retained pre-activation is a direct Conv1D fold's or a direct convNd's: the node's stage hands it out for
    // the node it was compiled to keep it for (CompiledDirectConv1d's stamp, CompiledDirectConvNd's).
    for (uint32_t node_idx : equation.retained_forward_preactivation_node_indices) {
        if (!keepsPreactivationNode(*equation.outputs_template.expr, node_idx)) {
            throw std::runtime_error("A retained forward pre-activation must name a direct Conv1D fold or a direct convNd node.");
        }
    }
    retained_forward_preactivation_values.reserve(equation.retained_forward_preactivation_node_indices.size());
}

void FusedEquation::StampContext::routeFinalOutputsToPreallocatedStorage() {
    // A specialized stage should write directly into a caller-preallocated final output
    // whenever that final logical value has a unique destination.  Stage-local output names
    // are not required to match public output names, so name-only routing can otherwise force
    // a temporary full-capacity tensor followed by an unnecessary materialization copy.  That
    // is especially costly for ragged bucketed stages: a GEMM/RMSNorm may execute only a small
    // selected row bucket while a fallback D2D materialization copies the entire allocation.
    //
    // Do not broaden in-place update semantics while doing this optimization.  Optimizer
    // outputs intentionally alias weights/state root inputs, and the Expression DAG still
    // refers to the old root value until all of its readers have completed.  Such aliased
    // outputs keep the historical name-based/materialization path unless a stage was already
    // explicitly named as that final output.  Otherwise routing by logical value id can make
    // an internal producer overwrite the root allocation too early and create an impossible
    // write-after-read/dataflow dependency cycle.
    std::unordered_set<uint64_t> root_input_tensor_ids;
    root_input_tensor_ids.reserve(inputs.size() + tensor_scalar_inputs.size());
    for (const auto& input : inputs) {
        root_input_tensor_ids.insert(input.second.getTensorId());
    }
    for (const auto& tensor_scalar_input : tensor_scalar_inputs) {
        root_input_tensor_ids.insert(tensor_scalar_input.second.buffer.getTensorId());
    }

    // Keep duplicate public outputs of the same mathematical value on the existing
    // materialization path unless they intentionally share the exact same destination.  One
    // producer cannot directly target two distinct caller-provided allocations.
    std::unordered_set<uint32_t> ambiguous_direct_preallocated_value_ids;
    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        if (alias_by_value_id.contains(final_output.value_id)) {
            continue;
        }
        auto destination_it = preallocated_final_outputs_by_name.find(final_output.name);
        if (destination_it == preallocated_final_outputs_by_name.end()) {
            continue;
        }
        if (root_input_tensor_ids.contains(destination_it->second.getTensorId()) &&
            !producerMayUpdateRootInputInPlace(final_output.value_id, destination_it->second)) {
            continue;
        }

        if (ambiguous_direct_preallocated_value_ids.contains(final_output.value_id)) {
            continue;
        }
        auto [existing_it, inserted] =
            direct_preallocated_final_by_value_id.emplace(final_output.value_id, destination_it->second);
        if (!inserted && existing_it->second.getTensorId() != destination_it->second.getTensorId()) {
            direct_preallocated_final_by_value_id.erase(existing_it);
            ambiguous_direct_preallocated_value_ids.insert(final_output.value_id);
        }
    }

    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto preallocated_it = preallocated_final_outputs_by_name.find(final_output.name);
        if (preallocated_it == preallocated_final_outputs_by_name.end()) {
            continue;
        }
        std::optional<uint32_t> source_value_id = ultimateAliasSourceValueId(final_output.value_id);
        // Every alias on the way is the source's own dense layout under other dimensions (a reshape, or a strided view
        // with dense strides and no offset, as a layer's output view of its result): the source's producer writes the
        // caller's tensor itself. preallocatedForStageOutput takes it only where the element counts agree.
        if (source_value_id.has_value() && aliasChainIsDenseLayout(alias_by_value_id, final_output.value_id)) {
            preallocated_outputs_by_source_value_id[source_value_id.value()] = preallocated_it->second;
        }
    }
}

bool FusedEquation::StampContext::producerMayUpdateRootInputInPlace(uint32_t value_id, const Tensor& destination) const {
    // The producer: a flat fused kernel, every node of it pointwise.
    const CompiledExecutionStage* producer = nullptr;
    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        for (const CompiledStageOutput& output : stage.outputs) {
            if (output.value_id == value_id) {
                producer = &stage;
            }
        }
    }
    if (producer == nullptr || producer->kind != ExecutionStageKind::FusedKernel || producer->flat == nullptr ||
        producer->flat->launch_kind != CompiledEquation::LaunchKind::Flat || !producer->flat->group_launches.empty() ||
        producer->flat->uses_device_runtime_extent) {
        return false;
    }
    for (const ExprNode& node : producer->expr.nodes) {
        if (!isPointwiseOp(node.op)) {
            return false;
        }
    }
    for (const CompiledStageOutput& output : producer->outputs) {
        if (output.materialized_layout != MaterializedTensorLayout::RowMajor) {
            return false;
        }
    }
    // Whether a node of the producer's expression reads one of `slots`.
    auto readsSlots = [&](uint32_t node_idx, const std::unordered_set<uint32_t>& slots) {
        std::vector<bool> seen(producer->expr.nodes.size(), false);
        std::vector<uint32_t> stack{node_idx};
        while (!stack.empty()) {
            const uint32_t at = stack.back();
            stack.pop_back();
            if (at >= producer->expr.nodes.size() || seen[at]) {
                continue;
            }
            seen[at] = true;
            const ExprNode& node = producer->expr.nodes[at];
            if (node.op == ExprOp::INPUT && slots.contains(node.input_slot)) {
                return true;
            }
            for (size_t f = 0; f < kExprNodeReferenceFields.size(); ++f) {
                const uint32_t operand = node.*kExprNodeReferenceFields[f];
                if (operand != UINT32_MAX) {
                    stack.push_back(operand);
                }
            }
        }
        return false;
    };

    // Which compiled stages a stage waits for: the producers of what it reads (through aliases to their sources).
    const std::vector<CompiledExecutionStage>& stages = compiled_outputs->stages;
    std::unordered_map<uint32_t, size_t> producer_index_by_value_id;
    for (size_t s = 0; s < stages.size(); ++s) {
        for (const CompiledStageOutput& output : stages[s].outputs) {
            producer_index_by_value_id[output.value_id] = s;
        }
    }
    const size_t producer_index = static_cast<size_t>(producer - stages.data());
    auto waitsForProducer = [&](size_t reader) {
        std::vector<bool> seen(stages.size(), false);
        std::vector<size_t> stack{reader};
        while (!stack.empty()) {
            const size_t at = stack.back();
            stack.pop_back();
            if (at == producer_index) {
                return true;
            }
            if (seen[at]) {
                continue;
            }
            seen[at] = true;
            for (uint32_t input_value_id : stages[at].input_value_ids) {
                const uint32_t source = ultimateAliasSourceValueId(input_value_id).value_or(input_value_id);
                for (uint32_t read : {input_value_id, source}) {
                    auto it = producer_index_by_value_id.find(read);
                    if (it != producer_index_by_value_id.end()) {
                        stack.push_back(it->second);
                    }
                }
            }
        }
        return false;
    };

    // The root inputs the destination holds: read through no alias and not handed out. Another stage may read one when
    // it does not wait for the producer: the storage-hazard pass then orders the write after that read
    // (addStorageAntiDependencies). A reader that waits for the producer would need the old contents after the write.
    bool holds_a_root_input = false;
    for (const auto& [root_value_id, root_value] : values) {
        const std::optional<uint64_t> tensor_id = runtimeInputTensorId(root_value);
        if (!tensor_id.has_value() || tensor_id.value() != destination.getTensorId()) {
            continue;
        }
        holds_a_root_input = true;
        // The producer's other outputs may be stored after this one (the scalar form stores its outputs in order, each
        // computed in its store): none of them may read the root input.
        std::unordered_set<uint32_t> root_slots;
        for (uint32_t slot = 0; slot < producer->input_value_ids.size(); ++slot) {
            if (producer->input_value_ids[slot] == root_value_id) {
                root_slots.insert(slot);
            }
        }
        for (const CompiledStageOutput& output : producer->outputs) {
            if (output.value_id != value_id && readsSlots(output.local_node_idx, root_slots)) {
                return false;
            }
        }
        for (const auto& [alias_value_id, alias] : alias_by_value_id) {
            if (alias_value_id == root_value_id || alias.source_value_id == root_value_id) {
                return false;
            }
        }
        for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
            if (final_output.value_id == root_value_id) {
                return false;
            }
        }
        for (size_t s = 0; s < stages.size(); ++s) {
            if (s != producer_index &&
                std::find(stages[s].input_value_ids.begin(), stages[s].input_value_ids.end(), root_value_id) != stages[s].input_value_ids.end() &&
                waitsForProducer(s)) {
                return false;
            }
        }
    }
    return holds_a_root_input;
}

void FusedEquation::StampContext::markPersistentValues() {
    // Plan temporaries (PlanTemporaryArena.h). Inside a ScopedPlanTemporaries, a value no output keeps (not a final
    // output, retained forward value or the source a final output aliases) and that a dense stage writes whole on every
    // run goes to a segment of the stamping stream's arena, which every plan on that stream reuses.
    plan_temporaries = ScopedPlanTemporaries::active();
    // A value is persistent when it shares storage with something the plan hands out. Storage is shared along
    // aliases (a view and its source) and in-place stages (InPlaceRope writes output i into input i's tensor), so a
    // retained RoPE'd projection keeps the projection out of the arena too. Every value in such a group is
    // persistent once any of them is a final output (outputs and retained forward values alike).
    if (plan_temporaries != nullptr) {
        std::unordered_map<uint32_t, std::vector<uint32_t>> shares_storage_with;
        auto link = [&](uint32_t a, uint32_t b) {
            shares_storage_with[a].push_back(b);
            shares_storage_with[b].push_back(a);
        };
        for (const auto& [value_id, alias] : alias_by_value_id) {
            link(value_id, alias.source_value_id);
        }
        for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
            if (stage.kind != CompiledExecutionStage::Kind::InPlaceRope) {
                continue;
            }
            for (size_t i = 0; i < stage.outputs.size() && i < stage.input_value_ids.size(); ++i) {
                link(stage.input_value_ids[i], stage.outputs[i].value_id);
            }
        }
        std::vector<uint32_t> pending;
        for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
            if (persistent_value_ids.insert(final_output.value_id).second) {
                pending.push_back(final_output.value_id);
            }
        }
        while (!pending.empty()) {
            const uint32_t current = pending.back();
            pending.pop_back();
            auto partners_it = shares_storage_with.find(current);
            if (partners_it == shares_storage_with.end()) {
                continue;
            }
            for (uint32_t partner : partners_it->second) {
                if (persistent_value_ids.insert(partner).second) {
                    pending.push_back(partner);
                }
            }
        }
    }
}

void FusedEquation::StampContext::stampStages() {
    stampedStages.reserve(compiled_outputs->stages.size());

    producer_stage_by_value_id.reserve(compiled_outputs->stages.size() * 2);

    // Caller-provided final outputs can intentionally alias root inputs. Optimizers rely on this for in-place
    // weights/state updates. The logical Expression DAG is SSA-like, so a root input remains the old value even when
    // another terminal branch writes the same physical allocation. Dataflow dependencies alone do not encode that
    // write-after-read lifetime. Record physical reads of unproduced/root values and direct writes into caller storage;
    // once all stages are stamped, add the missing anti-dependencies and stably topologically reorder the stages.
    // This keeps genuine branch parallelism while preventing an in-place optimizer-state output from racing a sibling
    // branch that still consumes the old state.

    std::unordered_set<uint64_t> input_tensor_ids;
    input_tensor_ids.reserve(inputs.size() + tensor_scalar_inputs.size());
    for (const auto& input : inputs) {
        input_tensor_ids.insert(input.second.getTensorId());
    }
    for (const auto& tensor_scalar_input : tensor_scalar_inputs) {
        input_tensor_ids.insert(tensor_scalar_input.second.buffer.getTensorId());
    }

    aliased_preallocated_tensor_ids.reserve(preallocated_final_outputs_by_name.size());
    for (const auto& preallocated_output : preallocated_final_outputs_by_name) {
        const uint64_t tensor_id = preallocated_output.second.getTensorId();
        if (input_tensor_ids.contains(tensor_id)) {
            aliased_preallocated_tensor_ids.insert(tensor_id);
        }
    }

    attention_forward_state_by_stage_idx.reserve(compiled_outputs->stages.size());

    applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);

    for (const CompiledExecutionStage& stage : compiled_outputs->stages) {
        stampCompiledStage(stage);
    }

    // Every public logical output has packed storage by now; an alias output resolves through its source and the
    // normal alias machinery.
    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        ensurePackedValue(final_output.value_id);
    }
    applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);
}

void FusedEquation::StampContext::stampCompiledStage(const CompiledExecutionStage& stage) {
    applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);

    // Row-partition carrier shape is a runtime physical contract, not
    // output-shape metadata or FLOP telemetry. Validate it at the real
    // execution-plan stamping boundary.
    validateRaggedValuewiseExtentCarriersForStamp(stage, values);

    const uint32_t stamped_stage_begin = static_cast<uint32_t>(stampedStages.size());
    std::vector<RuntimeInputValue> stageInputs;
    stageInputs.reserve(stage.input_value_ids.size());

    std::vector<uint32_t> dependency_stage_indices;
    dependency_stage_indices.reserve(stage.input_value_ids.size());

    for (size_t input_idx = 0; input_idx < stage.input_value_ids.size(); ++input_idx) {
        const uint32_t value_id = stage.input_value_ids[input_idx];
        ensurePackedValue(value_id);
        auto it = values.find(value_id);
        if (it == values.end()) {
            throw std::runtime_error("Missing input value for staged execution plan.");
        }

        std::optional<uint32_t> dep_stage_idx;
        const StridedSpan* span_value = std::get_if<StridedSpan>(&it->second);
        if (span_value != nullptr && !stageInputTakesStridedSpan(stage, input_idx, *span_value)) {
            // A consumer of dense storage reads the span's dense copy (or its source, when that is the same
            // layout) and depends on the copy.
            DenseValue dense = denseTensorForValue(value_id);
            stageInputs.push_back(dense.tensor);
            dep_stage_idx = dense.stage_index;
        } else {
            stageInputs.push_back(it->second);
            auto producer_it = producer_stage_by_value_id.find(value_id);
            if (producer_it != producer_stage_by_value_id.end()) {
                dep_stage_idx = producer_it->second;
            }
        }
        if (dep_stage_idx.has_value() &&
            std::find(dependency_stage_indices.begin(), dependency_stage_indices.end(), dep_stage_idx.value()) ==
                dependency_stage_indices.end()) {
            dependency_stage_indices.push_back(dep_stage_idx.value());
        }
    }

    std::vector<std::vector<uint64_t>> stage_input_dims;
    stage_input_dims.reserve(stageInputs.size());
    std::vector<std::optional<DataType>> stage_input_dtypes;
    stage_input_dtypes.reserve(stageInputs.size());
    for (const RuntimeInputValue& input : stageInputs) {
        stage_input_dims.push_back(runtimeInputDims(input));
        if (runtimeInputIsTensor(input)) {
            stage_input_dtypes.push_back(runtimeInputDType(input));
        } else if (runtimeInputIsTensorScalarBinding(input)) {
            stage_input_dtypes.push_back(runtimeInputTensorScalarBinding(input).sourceDType);
        } else {
            stage_input_dtypes.push_back(std::nullopt);
        }
    }
    std::sort(dependency_stage_indices.begin(), dependency_stage_indices.end());

    std::vector<uint64_t> external_read_tensor_ids;
    for (size_t input_idx = 0; input_idx < stage.input_value_ids.size(); ++input_idx) {
        const uint32_t value_id = stage.input_value_ids[input_idx];
        if (producer_stage_by_value_id.contains(value_id)) {
            continue;
        }
        std::optional<uint64_t> tensor_id = runtimeInputTensorId(stageInputs[input_idx]);
        if (tensor_id.has_value() && aliased_preallocated_tensor_ids.contains(tensor_id.value())) {
            appendUniqueTensorId(external_read_tensor_ids, tensor_id.value());
        }
    }

    const uint64_t stage_flops = bestEffortComputeStageFlops(stage, stage_input_dims);
    const uint64_t logical_stage_flops = bestEffortComputeLogicalStageFlops(stage, stage_input_dims);
    const uint64_t logical_stage_bytes = bestEffortComputeLogicalStageBytes(stage, stage_input_dims, stage_input_dtypes);
    if (stage.payload == nullptr) {
        throw std::runtime_error("FusedEquation::stamp missing payload for stage kind " + executionStageKindName(stage.kind) +
                                 ".");
    }
    StageStampRequest stamp_request{.context = *this,
                                    .stage = stage,
                                    .stage_inputs = stageInputs,
                                    .dependency_stage_indices = dependency_stage_indices,
                                    .stage_input_dims = stage_input_dims,
                                    .stage_flops = stage_flops,
                                    .logical_stage_flops = logical_stage_flops,
                                    .logical_stage_bytes = logical_stage_bytes};
    std::vector<Tensor> tensors_to_offer;
    std::vector<StageFusionOffer::Number> numbers_to_offer;
    // Whole tensors only: a kernel that reads a strided span reads other elements than the stitcher would give it. And a
    // dropout's integers.
    const auto isOffered = [](const RuntimeInputValue& input) {
        const TensorScalarBinding* const scalar = std::get_if<TensorScalarBinding>(&input);
        return std::holds_alternative<Tensor>(input) || (scalar != nullptr && scalar->sourceDType == DataType::INT64 && scalar->byteOffset % sizeof(int64_t) == 0);
    };
    if (ScopedKernelFusion::active() && std::all_of(stageInputs.begin(), stageInputs.end(), isOffered)) {
        for (size_t i = 0; i < stageInputs.size(); ++i) {
            if (const TensorScalarBinding* const scalar = std::get_if<TensorScalarBinding>(&stageInputs[i]); scalar != nullptr)
                numbers_to_offer.push_back({i, scalar->buffer, scalar->byteOffset / sizeof(int64_t)});
            else
                tensors_to_offer.push_back(std::get<Tensor>(stageInputs[i]));
        }
    }
    stage.payload->stampStage(stamp_request);

    const uint32_t stamped_stage_end = static_cast<uint32_t>(stampedStages.size());
    if (!tensors_to_offer.empty() && stamped_stage_end == stamped_stage_begin + 1) {
        stampedStages.back().fusion_offer = fusionOfferOf(stage, tensors_to_offer, std::move(numbers_to_offer), stampedStages.back().stage);
    }
#ifdef THOR_DEBUG
    for (uint32_t stamped_stage_idx = stamped_stage_begin; stamped_stage_idx < stamped_stage_end; ++stamped_stage_idx) {
        stampedStages[stamped_stage_idx].execution_provenance = stage.execution_provenance;
    }
#endif
    recordStorageHazards(stage, stamped_stage_begin, stamped_stage_end, external_read_tensor_ids);

    applyAvailableValueAliases(compiled_outputs->value_aliases, values, &producer_stage_by_value_id);
}

const CompiledExecutionStage* FusedEquation::StampContext::onlyReaderOf(const CompiledExecutionStage& stage) const {
    if (stage.outputs.size() != 1) return nullptr;
    const uint32_t made = stage.outputs.front().value_id;
    const auto is_it = [&](uint32_t value_id) { return ultimateAliasSourceValueId(value_id).value_or(value_id) == made; };
    for (const CompiledStageOutput& output : compiled_outputs->final_outputs)  // retained values among them
        if (is_it(output.value_id)) return nullptr;
    const CompiledExecutionStage* reader = nullptr;
    for (const CompiledExecutionStage& other : compiled_outputs->stages) {
        if (std::none_of(other.input_value_ids.begin(), other.input_value_ids.end(), is_it)) continue;
        if (reader != nullptr) return nullptr;
        reader = &other;
    }
    return reader;
}

std::shared_ptr<const StageFusionOffer> FusedEquation::StampContext::fusionOfferOf(const CompiledExecutionStage& stage,
                                                                                    const std::vector<Tensor>& stage_inputs,
                                                                                    std::vector<StageFusionOffer::Number> numbers,
                                                                                    std::shared_ptr<const StampedStage> stamped) const {
    auto offer = std::make_shared<StageFusionOffer>();
    offer->stage = std::shared_ptr<const CompiledExecutionStage>(compiled_outputs, &stage);  // one of compiled_outputs->stages
    offer->stamped = std::move(stamped);
    offer->inputs = stage_inputs;
    offer->numbers = std::move(numbers);
    if (std::any_of(offer->numbers.begin(), offer->numbers.end(), [](const StageFusionOffer::Number& number) { return number.tensor.getDataType() != DataType::INT64; })) return nullptr;
    for (const CompiledStageOutput& output : stage.outputs) {
        const auto value = values.find(output.value_id);
        if (value == values.end() || !std::holds_alternative<Tensor>(value->second)) return nullptr;
        offer->outputs.push_back(std::get<Tensor>(value->second));
    }
    for (const std::vector<Tensor>* tensors : {&offer->inputs, &offer->outputs}) {
        for (const Tensor& tensor : *tensors) {
            if (!tensor.isInitialized() || tensor.valuesReleased() || !tensor.isDenseContiguous() ||
                tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
                tensor.getPlacement().getDeviceNum() != stream.getGpuNum()) {
                return nullptr;
            }
        }
    }
    offer->opted_out = equation.outputs_template.kernel_fusion_opted_out ||
                       (equation.backward_config.has_value() && equation.backward_config->forward_outputs_template.kernel_fusion_opted_out);
    const auto is_plan_temporary = [&](const Tensor& tensor) { return plan_temporary_arena != nullptr && plan_temporary_arena->contains(tensor.getMemPtr<void>()); };
    std::copy_if(offer->inputs.begin(), offer->inputs.end(), std::back_inserter(offer->plan_temporaries_read), is_plan_temporary);
    const std::vector<Tensor> fused_outputs = offer->fusedOutputs();
    offer->writes_plan_temporary = std::any_of(fused_outputs.begin(), fused_outputs.end(), is_plan_temporary);
    const auto* const reduction = dynamic_cast<const StampedReduction*>(offer->stamped.get());
    offer->within_plan = reduction != nullptr && !reduction->isFusableAcrossPlans();
    offer->only_reader = onlyReaderOf(stage);
    return offer;
}

void FusedEquation::StampContext::recordStorageHazards(const CompiledExecutionStage& stage,
                                                       uint32_t stamped_stage_begin,
                                                       uint32_t stamped_stage_end,
                                                       const std::vector<uint64_t>& external_read_tensor_ids) {
    if (aliased_preallocated_tensor_ids.empty()) {
        return;
    }
    while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
        external_read_tensor_ids_by_stage.emplace_back();
        preallocated_write_tensor_ids_by_stage.emplace_back();
    }
    for (uint32_t stamped_stage_idx = stamped_stage_begin; stamped_stage_idx < stamped_stage_end; ++stamped_stage_idx) {
        for (uint64_t tensor_id : external_read_tensor_ids) {
            appendUniqueTensorId(external_read_tensor_ids_by_stage[stamped_stage_idx], tensor_id);
        }
    }

    for (const CompiledStageOutput& stage_output : stage.outputs) {
        std::optional<Tensor> destination = preallocatedDestinationForStageOutput(stage_output);
        if (!destination.has_value() || !aliased_preallocated_tensor_ids.contains(destination->getTensorId())) {
            continue;
        }
        auto value_it = values.find(stage_output.value_id);
        auto producer_it = producer_stage_by_value_id.find(stage_output.value_id);
        if (value_it == values.end() || producer_it == producer_stage_by_value_id.end()) {
            continue;
        }
        std::optional<uint64_t> produced_tensor_id = runtimeInputTensorId(value_it->second);
        if (!produced_tensor_id.has_value() || produced_tensor_id.value() != destination->getTensorId()) {
            continue;
        }
        const uint32_t writer_stage_idx = producer_it->second;
        if (writer_stage_idx >= preallocated_write_tensor_ids_by_stage.size()) {
            throw std::runtime_error("Preallocated Expression output writer stage index is out of range.");
        }
        appendUniqueTensorId(preallocated_write_tensor_ids_by_stage[writer_stage_idx], destination->getTensorId());
    }
}

bool FusedEquation::StampContext::addStorageAntiDependencies() {
    bool added_storage_anti_dependency = false;
    if (!aliased_preallocated_tensor_ids.empty()) {
        if (external_read_tensor_ids_by_stage.size() != stampedStages.size() ||
            preallocated_write_tensor_ids_by_stage.size() != stampedStages.size()) {
            throw std::runtime_error("Expression storage-hazard metadata does not match the stamped stage count.");
        }

        std::unordered_map<uint64_t, std::vector<uint32_t>> external_readers_by_tensor_id;
        for (uint32_t stage_idx = 0; stage_idx < external_read_tensor_ids_by_stage.size(); ++stage_idx) {
            for (uint64_t tensor_id : external_read_tensor_ids_by_stage[stage_idx]) {
                external_readers_by_tensor_id[tensor_id].push_back(stage_idx);
            }
        }

        auto addUniqueDependency = [](std::vector<uint32_t>& dependencies, uint32_t stage_idx) {
            if (std::find(dependencies.begin(), dependencies.end(), stage_idx) != dependencies.end()) {
                return false;
            }
            dependencies.push_back(stage_idx);
            return true;
        };

        for (uint32_t writer_stage_idx = 0; writer_stage_idx < preallocated_write_tensor_ids_by_stage.size(); ++writer_stage_idx) {
            for (uint64_t tensor_id : preallocated_write_tensor_ids_by_stage[writer_stage_idx]) {
                auto readers_it = external_readers_by_tensor_id.find(tensor_id);
                if (readers_it == external_readers_by_tensor_id.end()) {
                    continue;
                }
                for (uint32_t reader_stage_idx : readers_it->second) {
                    if (reader_stage_idx != writer_stage_idx) {
                        added_storage_anti_dependency |=
                            addUniqueDependency(stampedStages[writer_stage_idx].dependency_stage_indices, reader_stage_idx);
                    }
                }
            }
        }
    }
    return added_storage_anti_dependency;
}

void FusedEquation::StampContext::reorderStagesTopologically() {
    // Anti-dependencies can point from an earlier stamped writer to a later independent reader in the compiler's
    // original emission order. Re-establish a stable topological order after adding them so runOn() retains its simple
    // forward-submission invariant. Existing dataflow edges and the new storage-lifetime edges are both preserved.
    const uint32_t stage_count = static_cast<uint32_t>(stampedStages.size());
    std::vector<std::vector<uint32_t>> children(stage_count);
    std::vector<uint32_t> indegree(stage_count, 0);
    for (uint32_t stage_idx = 0; stage_idx < stage_count; ++stage_idx) {
        std::vector<uint32_t>& dependencies = stampedStages[stage_idx].dependency_stage_indices;
        std::sort(dependencies.begin(), dependencies.end());
        dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
        for (uint32_t dependency_stage_idx : dependencies) {
            if (dependency_stage_idx >= stage_count || dependency_stage_idx == stage_idx) {
                throw std::runtime_error("Expression storage anti-dependency referenced an invalid stamped stage.");
            }
            children[dependency_stage_idx].push_back(stage_idx);
            ++indegree[stage_idx];
        }
    }

    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t stage_idx = 0; stage_idx < stage_count; ++stage_idx) {
        if (indegree[stage_idx] == 0) {
            ready.push(stage_idx);
        }
    }

    std::vector<uint32_t> topological_order;
    topological_order.reserve(stage_count);
    while (!ready.empty()) {
        const uint32_t stage_idx = ready.top();
        ready.pop();
        topological_order.push_back(stage_idx);
        for (uint32_t child_idx : children[stage_idx]) {
            if (--indegree[child_idx] == 0) {
                ready.push(child_idx);
            }
        }
    }
    if (topological_order.size() != stage_count) {
        throw std::runtime_error(
            "A caller-provided Expression output aliases an input whose old value remains live across a dependent write; "
            "the requested in-place output cannot preserve Expression value semantics.");
    }

    bool already_topological = true;
    for (uint32_t new_idx = 0; new_idx < stage_count; ++new_idx) {
        if (topological_order[new_idx] != new_idx) {
            already_topological = false;
            break;
        }
    }
    if (!already_topological) {
        std::vector<uint32_t> new_index_by_old(stage_count);
        for (uint32_t new_idx = 0; new_idx < stage_count; ++new_idx) {
            new_index_by_old[topological_order[new_idx]] = new_idx;
        }

        std::vector<StampedExecutionStage> reordered_stages;
        reordered_stages.reserve(stage_count);
        for (uint32_t old_idx : topological_order) {
            reordered_stages.push_back(stampedStages[old_idx]);
        }
        for (StampedExecutionStage& reordered_stage : reordered_stages) {
            for (uint32_t& dependency_stage_idx : reordered_stage.dependency_stage_indices) {
                dependency_stage_idx = new_index_by_old[dependency_stage_idx];
            }
            std::sort(reordered_stage.dependency_stage_indices.begin(), reordered_stage.dependency_stage_indices.end());
        }
        stampedStages = std::move(reordered_stages);
    }
}

void FusedEquation::StampContext::resolveFinalOutputs() {
    std::vector<StampedOutputMaterialization>& outputMaterializations = output_materializations;
    std::unordered_map<uint32_t, Tensor>& retained_forward_values = resolved_retained_forward_values;
    outputMaterializations.reserve(compiled_outputs->final_outputs.size() * 2);
    retained_forward_values.reserve(equation.retained_forward_value_node_indices.size());

    struct ResolvedFinalOutput {
        std::string name;
        Tensor produced;
        Tensor result;
        bool caller_preallocated = false;
        bool require_distinct_storage = false;
        // The value is a root input that a stage overwrites in place (caller storage passed as both an input and an
        // output): what the expression means by it is the input before that write.
        bool overwritten_root_input = false;
    };

    // Caller storage some stage writes in place.
    std::unordered_set<uint64_t> overwritten_tensor_ids;
    for (const std::vector<uint64_t>& written : preallocated_write_tensor_ids_by_stage) {
        overwritten_tensor_ids.insert(written.begin(), written.end());
    }
    // Copies of an overwritten root input: each becomes a stage that reads the input before the write.
    std::vector<StampedOutputMaterialization> overwritten_input_copies;

    // The compiled outputs' contracts (a backward's shape-specialized rebuild), then the template's for any name the
    // compiled outputs do not carry.
    std::unordered_map<std::string, OutputMaterializationContract> output_materialization_by_name =
        compiled_outputs->output_materialization_by_name;
    for (const NamedOutput& output : equation.outputs_template.outputs) {
        output_materialization_by_name.emplace(output.name, output.materialization);
    }

    std::unordered_set<uint32_t> requested_retained_forward_nodes(equation.retained_forward_value_node_indices.begin(),
                                                                 equation.retained_forward_value_node_indices.end());
    std::unordered_map<std::string, uint32_t> retained_forward_node_by_hidden_output_name;
    retained_forward_node_by_hidden_output_name.reserve(equation.retained_forward_value_node_indices.size());
    for (uint32_t logical_node_index : equation.retained_forward_value_node_indices) {
        retained_forward_node_by_hidden_output_name.emplace(retainedForwardOutputName(logical_node_index), logical_node_index);
    }
    std::unordered_map<std::string, uint32_t> retained_forward_node_by_public_output_name;
    retained_forward_node_by_public_output_name.reserve(equation.outputs_template.outputs.size());
    for (const NamedOutput& output : equation.outputs_template.outputs) {
        if (requested_retained_forward_nodes.contains(output.node_idx)) {
            retained_forward_node_by_public_output_name.emplace(output.name, output.node_idx);
        }
    }

    std::vector<ResolvedFinalOutput> resolvedFinalOutputs;
    resolvedFinalOutputs.reserve(compiled_outputs->final_outputs.size());

    for (const CompiledStageOutput& final_output : compiled_outputs->final_outputs) {
        auto it = values.find(final_output.value_id);
        if (it == values.end()) {
            throw std::runtime_error("Missing final output tensor for output: " + final_output.name);
        }

        // A span (a strided view of another value) is never handed out: its value is copied into a dense tensor, the
        // caller's preallocated destination when there is one, after the stages run.
        Tensor produced;
        bool produced_by_copy = false;
        if (const StridedSpan* span = std::get_if<StridedSpan>(&it->second)) {
            auto destinationIt = preallocated_outputs.find(final_output.name);
            const bool to_caller_destination = destinationIt != preallocated_outputs.end() &&
                                               !retained_forward_node_by_hidden_output_name.contains(final_output.name);
            if (to_caller_destination && (destinationIt->second.getDescriptor() != span->getDescriptor() ||
                                          destinationIt->second.getPlacement() != span->getPlacement())) {
                throw std::runtime_error("Preallocated final output descriptor or placement does not match expression output for '" +
                                         final_output.name + "'. Produced " + span->getDescriptor().toString() +
                                         ", destination " + destinationIt->second.getDescriptor().toString() + ".");
            }
            produced = to_caller_destination ? destinationIt->second : Tensor(span->getPlacement(), span->getDescriptor());
            outputMaterializations.push_back(StampedOutputMaterialization{*span, produced, {}, "a strided view handed out"});
            produced_by_copy = true;
        } else {
            produced = runtimeInputTensor(it->second);
        }
        auto hidden_retained_it = retained_forward_node_by_hidden_output_name.find(final_output.name);
        if (hidden_retained_it != retained_forward_node_by_hidden_output_name.end()) {
            auto [existing_it, inserted] = retained_forward_values.emplace(hidden_retained_it->second, produced);
            if (!inserted && !(existing_it->second == produced)) {
                throw std::runtime_error("One retained forward node resolved to multiple physical tensors.");
            }
            continue;
        }

        auto public_retained_it = retained_forward_node_by_public_output_name.find(final_output.name);
        if (public_retained_it != retained_forward_node_by_public_output_name.end()) {
            // Two public aliases of one logical value may legitimately materialize to
            // distinct destinations. Keep the first logical producer rather than making
            // backward depend on a public storage/materialization choice.
            retained_forward_values.emplace(public_retained_it->second, produced);
        }

        auto contract_it = output_materialization_by_name.find(final_output.name);
        if (contract_it == output_materialization_by_name.end()) {
            throw std::runtime_error("Missing output materialization contract for output: " + final_output.name);
        }
        const OutputMaterializationContract& contract = contract_it->second;

        const bool overwritten_root_input = !produced_by_copy && !producer_stage_by_value_id.contains(final_output.value_id) &&
                                            overwritten_tensor_ids.contains(produced.getTensorId());
        ResolvedFinalOutput resolved{
            .name = final_output.name,
            .produced = produced,
            .result = produced,
            // An overwritten root input is handed out in storage of its own, copied before the write.
            .require_distinct_storage = contract.require_distinct_storage || overwritten_root_input,
            .overwritten_root_input = overwritten_root_input,
        };

        auto destinationIt = preallocated_outputs.find(final_output.name);
        if (destinationIt != preallocated_outputs.end()) {
            const Tensor& destination = destinationIt->second;
            resolved.caller_preallocated = true;
            if (produced != destination) {
                if (produced.getDescriptor() != destination.getDescriptor()) {
                    throw std::runtime_error("Preallocated final output descriptor does not match expression output for '" +
                                             final_output.name + "'. Produced " + produced.getDescriptor().toString() +
                                             ", destination " + destination.getDescriptor().toString() + ".");
                }
                if (produced.getPlacement() != destination.getPlacement()) {
                    throw std::runtime_error("Preallocated final output placement does not match expression output for '" +
                                             final_output.name + "'.");
                }
                const bool alreadyAliasesDestination =
                    produced.getMemPtr<void>() == destination.getMemPtr<void>() &&
                    produced.getStridesElements() == destination.getStridesElements();
                if (!alreadyAliasesDestination) {
                    (overwritten_root_input ? overwritten_input_copies : outputMaterializations)
                        .push_back(StampedOutputMaterialization{
                            produced, destination, {}, overwritten_root_input ? "an input a stage overwrites" : "into the caller's tensor"});
                }
                resolved.result = destination;
            }
        } else if (resolved.require_distinct_storage && !produced_by_copy) {
            // Distinct output ownership is a stamping/materialization concern. Allocate the
            // public destination now and copy the logical value after execution; do not add
            // a fake mathematical node merely to obtain another tensor allocation. (A span's copy already has storage
            // of its own.)
            Tensor destination(produced.getPlacement(), produced.getDescriptor());
            (overwritten_root_input ? overwritten_input_copies : outputMaterializations)
                .push_back(StampedOutputMaterialization{
                    produced, destination, {}, overwritten_root_input ? "an input a stage overwrites" : "distinct storage"});
            resolved.result = destination;
        }

        resolvedFinalOutputs.push_back(std::move(resolved));
    }

    // A caller-preallocated distinct output may also have become the direct producer
    // destination for another, non-preallocated output of the same logical value. Move
    // those other public outputs to their own stamped destinations. Two caller-provided
    // outputs that name one allocation for one value are the caller sharing it (CustomLayer hands an identity gradient
    // upstream in the tensor it arrived in, for every input that gets it): that is honored. One allocation for two
    // different values cannot be, and fails loudly.
    for (size_t i = 0; i < resolvedFinalOutputs.size(); ++i) {
        ResolvedFinalOutput& distinct = resolvedFinalOutputs[i];
        if (!distinct.require_distinct_storage) {
            continue;
        }
        for (size_t j = 0; j < resolvedFinalOutputs.size(); ++j) {
            if (i == j) {
                continue;
            }
            ResolvedFinalOutput& other = resolvedFinalOutputs[j];
            if (distinct.result.getTensorId() != other.result.getTensorId()) {
                continue;
            }
            if (other.caller_preallocated) {
                const bool one_value = distinct.caller_preallocated &&
                                       distinct.produced.getMemPtr<void>() == other.produced.getMemPtr<void>() &&
                                       distinct.produced.getDescriptor() == other.produced.getDescriptor() &&
                                       distinct.produced.getStridesElements() == other.produced.getStridesElements();
                if (one_value) {
                    continue;
                }
                throw std::runtime_error(
                    "Output '" + distinct.name +
                    "' requires distinct storage, but caller-preallocated output '" + other.name +
                    "' aliases the same tensor allocation.");
            }

            Tensor destination(other.produced.getPlacement(), other.produced.getDescriptor());
            (other.overwritten_root_input ? overwritten_input_copies : outputMaterializations)
                .push_back(StampedOutputMaterialization{other.produced, destination, {}, "a sibling's distinct storage"});
            other.result = destination;
        }
    }

    // Each copy of an overwritten root input runs as a stage that reads the input's storage, so the hazard pass
    // (addStorageAntiDependencies) makes the stage that writes it wait for the copy.
    for (const StampedOutputMaterialization& copy : overwritten_input_copies) {
        const uint32_t copy_stage_idx = static_cast<uint32_t>(stampedStages.size());
        stampedStages.emplace_back(std::make_shared<StampedDenseCopy>(copy.source, copy.destination, stream));
        while (external_read_tensor_ids_by_stage.size() < stampedStages.size()) {
            external_read_tensor_ids_by_stage.emplace_back();
            preallocated_write_tensor_ids_by_stage.emplace_back();
        }
        appendUniqueTensorId(external_read_tensor_ids_by_stage[copy_stage_idx], copy.source.getSourceTensor().getTensorId());
    }

    final_outputs_by_name.reserve(resolvedFinalOutputs.size());
    for (ResolvedFinalOutput& resolved : resolvedFinalOutputs) {
        final_outputs_by_name.emplace(std::move(resolved.name), std::move(resolved.result));
    }
}

StampedExecutionPlan FusedEquation::StampContext::finishPlan() {
    std::vector<StampedOutputMaterialization>& outputMaterializations = output_materializations;
    std::unordered_map<uint32_t, Tensor>& retained_forward_values = resolved_retained_forward_values;
    std::unordered_map<std::string, Tensor>& finalOutputsByName = final_outputs_by_name;

    if (retained_forward_values.size() != equation.retained_forward_value_node_indices.size()) {
        throw std::runtime_error("Forward stamping did not materialize every requested retained forward value.");
    }
    if (retained_forward_preactivation_values.size() != equation.retained_forward_preactivation_node_indices.size()) {
        throw std::runtime_error(
            "Forward stamping did not capture every requested retained forward pre-activation.");
    }

    if (plan_temporary_arena != nullptr) {
        // A temporary is overwritten by the next plan on the stream, so nothing the plan hands out may live there.
        auto requireOutsideArena = [&](const Tensor& tensor, const std::string& what) {
            if (tensor.isInitialized() && plan_temporary_arena->contains(tensor.getMemPtr<void>())) {
                throw std::runtime_error("FusedEquation stamping placed " + what +
                                         " in its stream's plan-temporary arena, where the next plan overwrites it.");
            }
        };
        for (const auto& [name, tensor] : finalOutputsByName) {
            requireOutsideArena(tensor, "output '" + name + "'");
        }
        for (const auto& [node, tensor] : retained_forward_values) {
            requireOutsideArena(tensor, "retained forward value of node " + std::to_string(node));
        }
        for (const auto& [node, tensor] : retained_forward_preactivation_values) {
            requireOutsideArena(tensor, "retained pre-activation of node " + std::to_string(node));
        }
    }

    StampedExecutionPlan plan(std::move(stampedStages),
                              std::move(finalOutputsByName),
                              stream,
                              std::move(outputMaterializations),
                              std::move(retained_forward_values),
                              std::move(retained_forward_preactivation_values),
                              plan_temporary_arena != nullptr);
    if (!poisoned_before_run.empty()) {
        plan.setPoisonedBeforeRun(std::move(poisoned_before_run));
    }
    if (!poisoned_tails_before_run.empty()) {
        plan.setPoisonedTailsBeforeRun(std::move(poisoned_tails_before_run));
    }
    return plan;
}

void FusedEquation::StampContext::stampFusedKernelStage(const CompiledExecutionStage& stage,
                                                        std::vector<RuntimeInputValue>& stageInputs,
                                                        std::vector<uint32_t>& dependency_stage_indices,
                                                        uint64_t stage_flops,
                                                        uint64_t logical_stage_flops,
                                                        uint64_t logical_stage_bytes,
                                                        std::optional<RaggedFusedStageFlopModelSpec>& ragged_fused_flop_model,
                                                        std::optional<RaggedFusedStageFlopModelSpec>& logical_ragged_fused_flop_model,
                                                        std::optional<RaggedFusedStageByteModelSpec>& logical_ragged_fused_byte_model) {
    if (stage.outputs.empty()) {
        throw std::runtime_error("Fused stage requires at least one output.");
    }
    // A stage that only copies its input in logical order is Thor's dense copy instead
    // (denseCopySourceForFusedStage). The output is the same tensor the fused kernel would write. Such a stage has one
    // input, so it has no ragged runtime extent (whose partition is a second input), and the copy writes every element.
    if (const std::optional<StridedSpan> copy_source = denseCopySourceForFusedStage(stage, stageInputs);
        copy_source.has_value()) {
        const CompiledStageOutput& stageOutput = stage.outputs[0];
        std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
        auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
        if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
            verifyRequestedOutputLayout(requested_it->second, output_dims);
            output_dims = requested_it->second;
        }
        uint64_t output_elements = 1;
        for (uint64_t dim : output_dims) {
            output_elements *= dim;
        }
        const DataType output_dtype = stage.outputDType(0);
        const TensorPlacement outputPlacement = pickStageOutputPlacement(stageInputs, values);
        const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
        // A caller's output that the copy cannot write (another layout, or the source itself) goes to
        // the fused path, which checks it as before.
        const bool copies = !output_dims.empty() && output_elements == copy_source->getTotalNumElements() &&
                            outputPlacement == copy_source->getPlacement() &&
                            (!preallocated.has_value() ||
                             (preallocated->isInitialized() && preallocated->isDenseContiguous() &&
                              preallocated->getDataType() == output_dtype &&
                              preallocated->getDimensions() == output_dims &&
                              preallocated->getPlacement() == outputPlacement &&
                              preallocated->getTensorId() != copy_source->getSourceTensor().getTensorId()));
        // The copy's source is a whole dense tensor already, in this dtype: a reshape of it is the value, with no copy,
        // where nothing hands the value out (an output or a retained value takes storage of its own) and no stage of
        // this plan writes the source in place (a caller's output on an input's storage).
        if (copies && !preallocated.has_value() && copy_source->isDenseContiguous() && copy_source->getStorage().offset == 0 &&
            copy_source->getSourceTensor().getTotalNumElements() == output_elements &&
            copy_source->getDataType() == output_dtype && !valueIsHandedOut(stageOutput.value_id)) {
            const Tensor& source = copy_source->getSourceTensor();
            const bool written_in_place =
                std::any_of(preallocated_final_outputs_by_name.begin(), preallocated_final_outputs_by_name.end(),
                            [&](const auto& named) { return named.second.getTensorId() == source.getTensorId(); });
            if (!written_in_place && stage.input_value_ids.size() == 1) {
                Tensor aliased = source;
                aliased.reshape(output_dims);
                values[stageOutput.value_id] = aliased;
                if (auto producer_it = producer_stage_by_value_id.find(stage.input_value_ids.front());
                    producer_it != producer_stage_by_value_id.end()) {
                    producer_stage_by_value_id[stageOutput.value_id] = producer_it->second;
                }
                return;
            }
        }
        if (copies) {
            std::optional<Tensor> temporary =
                preallocated.has_value()
                    ? std::nullopt
                    : planTemporaryForStageOutput(stageOutput, output_dtype, output_dims, outputPlacement);
            const Tensor outputTensor =
                preallocated.has_value()  ? preallocated.value()
                : temporary.has_value() ? temporary.value()
                                        : Tensor(outputPlacement, TensorDescriptor(output_dtype, output_dims));
            Tensor destination = outputTensor;
            destination.reshape(copy_source->getDimensions());
            values[stageOutput.value_id] = outputTensor;
            producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
            stampedStages.emplace_back(std::make_shared<StampedDenseCopy>(*copy_source, destination, stream),
                                       std::move(dependency_stage_indices),
                                       stage_flops,
                                       logical_stage_flops,
                                       logical_stage_bytes);
            return;
        }
    }
    std::vector<std::vector<uint64_t>> expected_output_dims(stage.outputs.size());
    std::shared_ptr<CompiledEquation> compiledEq;

    std::vector<uint64_t> resolved_output_dims;
    const bool requires_broadcast = fusedStageRequiresBroadcastLaunch(
        stage, stageInputs, effectiveRequestedOutputShapes, equation.backward_config.has_value(), resolved_output_dims);

    if (!requires_broadcast) {
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stageInputs);
            auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
            if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                if (!(stageInputs.empty() && output_dims.empty())) {
                    verifyRequestedOutputLayout(requested_it->second, output_dims);
                }
                output_dims = requested_it->second;
            }
            expected_output_dims[output_idx] = std::move(output_dims);
        }
        compiledEq = selectFlatCompiledEquation(stage, compiled_outputs->signature, maxNumel(expected_output_dims));
    } else {
        std::vector<ResolvedBroadcastGroup> groups = buildResolvedBroadcastGroups(stage, stageInputs);
        if (groups.empty()) {
            throw std::runtime_error("Fused stage expected at least one broadcast group.");
        }

        std::vector<SpecializedBroadcastGroup> specialized_groups;
        specialized_groups.reserve(groups.size());
        for (const ResolvedBroadcastGroup& group : groups) {
            specialized_groups.push_back(group.specialized);
            for (uint32_t output_idx : group.specialized.output_indices) {
                if (output_idx >= expected_output_dims.size()) {
                    throw std::runtime_error("Broadcast group output index out of range.");
                }
                std::vector<uint64_t> output_dims =
                    stage.outputs[output_idx].materialized_layout == MaterializedTensorLayout::Transposed
                        ? resolveOutputDimsForStageOutput(stage, output_idx, stageInputs)
                        : group.specialized.output_dims;
                auto requested_it = effectiveRequestedOutputShapes.find(stage.outputs[output_idx].name);
                if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
                    if (!(stageInputs.empty() && output_dims.empty())) {
                        verifyRequestedOutputLayout(requested_it->second, output_dims);
                    }
                    output_dims = requested_it->second;
                }
                expected_output_dims[output_idx] = std::move(output_dims);
            }
        }

        compiledEq = EquationCompiler::compileSpecializedBroadcastStage(stage, compiled_outputs->signature, specialized_groups);
    }

    std::vector<Tensor> stageOutputs;
    stageOutputs.reserve(stage.outputs.size());
    std::vector<Tensor> preallocatedStageOutputs;  // THOR_RAGGED_POISON_TAILS=2: their tails, once the partition is known
    const TensorPlacement outputPlacement = pickStageOutputPlacement(stageInputs, values);
    bool written_over = false;
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
        // Stage-local names are an implementation detail and need not match the
        // public output name. Route a unique caller-preallocated final value by
        // logical value id as well, otherwise an active-aware ragged fused stage
        // can write a temporary and the final full-capacity materialization copy
        // defeats bucketed execution by touching the entire allocation.
        std::optional<Tensor> preallocated =
            preallocatedForStageOutput(stageOutput, expected_output_dims[output_idx]);
        if (preallocated.has_value()) {
            const Tensor& outputTensor = preallocated.value();

            if (!outputTensor.isInitialized()) {
                throw std::runtime_error("Preallocated fused-stage output tensor is not initialized.");
            }
            if (outputTensor.getPlacement() != outputPlacement) {
                throw std::runtime_error(
                    "Preallocated fused-stage output tensor placement does not match the expected output placement.");
            }
            if (outputTensor.getDescriptor().getDataType() != compiledEq->output_dtypes.at(output_idx)) {
                throw std::runtime_error(
                    "Preallocated fused-stage output tensor dtype does not match the compiled output dtype for output '" +
                    stageOutput.name + "': preallocated=" +
                    TensorDescriptor::getElementTypeName(outputTensor.getDescriptor().getDataType()) +
                    ", compiled=" + TensorDescriptor::getElementTypeName(compiledEq->output_dtypes.at(output_idx)) + ".");
            }
            if (outputTensor.getDimensions() != expected_output_dims[output_idx]) {
                throw std::runtime_error(
                    "Preallocated fused-stage output tensor dimensions are incompatible with the staged output shape.");
            }

            stageOutputs.push_back(outputTensor);
            values[stageOutput.value_id] = outputTensor;
            if (compiledEq->uses_device_runtime_extent && raggedTailPoisonCoversCallerOutputs(outputTensor.getDataType())) {
                preallocatedStageOutputs.push_back(outputTensor);
            }
        } else {
            // A kernel bounded by a device runtime extent leaves the rows past the active ones unwritten, so only a
            // kernel that writes every element writes into a plan temporary (whose other bytes belong to other
            // stages). The compiled kernel decides this, not the telemetry models: those can be absent for a ragged
            // kernel (two partitions) or present for a dense one (a host-extent marker).
            const bool writes_every_element = !compiledEq->uses_device_runtime_extent;
            std::optional<Tensor> temporary = written_over ? std::nullopt : inputToWriteOver(stage, *compiledEq, output_idx, stageInputs, expected_output_dims, outputPlacement);
            written_over = written_over || temporary.has_value();  // one output is there
            if (!temporary.has_value() && writes_every_element)
                temporary = planTemporaryForStageOutput(stageOutput, compiledEq->output_dtypes.at(output_idx), expected_output_dims[output_idx], outputPlacement);
            Tensor outputTensor =
                temporary.has_value()
                    ? temporary.value()
                    : Tensor(outputPlacement,
                             TensorDescriptor(compiledEq->output_dtypes.at(output_idx),
                                              expected_output_dims[output_idx]));
            // The plan's own tensor, written over the active values alone: under THOR_RAGGED_POISON_TAILS the rest is
            // NaN on every run, not what earlier runs left there.
            if (!writes_every_element && raggedTailPoisonCovers(compiledEq->output_dtypes.at(output_idx))) {
                poisoned_before_run.push_back(outputTensor);
            }
            stageOutputs.push_back(outputTensor);
            values[stageOutput.value_id] = outputTensor;
        }
        producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    }

    std::vector<std::string> stageInputNames;
    stageInputNames.reserve(stage.expr.inputs.size());
    for (const NamedInput& input : stage.expr.inputs) {
        stageInputNames.push_back(input.name);
    }
    std::shared_ptr<StampedEquation> stampedKernel =
        equation.stampEquation(compiledEq, stageInputNames, stageInputs, stageOutputs, stream);
    std::optional<RuntimeRaggedFusedFlopAccounting> runtime_flop_accounting;
    if (ragged_fused_flop_model.has_value()) {
        const uint32_t offsets_slot = ragged_fused_flop_model->offsets_input_slot;
        if (offsets_slot >= stageInputs.size() || !runtimeInputIsTensor(stageInputs[offsets_slot])) {
            throw std::runtime_error("Ragged fused FLOP accounting could not bind the runtime offsets tensor.");
        }
        runtime_flop_accounting = RuntimeRaggedFusedFlopAccounting{
            .row_partition_offsets = runtimeInputTensor(stageInputs[offsets_slot]),
            .batch_size = ragged_fused_flop_model->batch_size,
            .max_active_values = ragged_fused_flop_model->max_active_values,
            .flops_per_active_value = ragged_fused_flop_model->flops_per_active_value,
            .fixed_flops_when_nonempty = ragged_fused_flop_model->fixed_flops_when_nonempty,
        };
        // THOR_RAGGED_POISON_TAILS=2: a caller's output on this partition (its leading dimension the partition's
        // capacity) gets its values past the active ones filled before each run. An output on another partition, or
        // a kernel without this model (two partitions), is left alone.
        for (const Tensor& output : preallocatedStageOutputs) {
            const std::vector<uint64_t> dims = output.getDimensions();
            if (!dims.empty() && dims.front() == runtime_flop_accounting->max_active_values) {
                poisoned_tails_before_run.push_back(PoisonedRaggedTail{.tensor = output,
                                                                       .row_partition_offsets = runtime_flop_accounting->row_partition_offsets,
                                                                       .batch_size = runtime_flop_accounting->batch_size,
                                                                       .max_values = runtime_flop_accounting->max_active_values});
            }
        }
    }
    std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_flop_accounting;
    if (logical_ragged_fused_flop_model.has_value()) {
        const uint32_t offsets_slot = logical_ragged_fused_flop_model->offsets_input_slot;
        if (offsets_slot >= stageInputs.size() || !runtimeInputIsTensor(stageInputs[offsets_slot])) {
            throw std::runtime_error("Logical ragged fused FLOP accounting could not bind the runtime offsets tensor.");
        }
        logical_runtime_flop_accounting = RuntimeRaggedFusedFlopAccounting{
            .row_partition_offsets = runtimeInputTensor(stageInputs[offsets_slot]),
            .batch_size = logical_ragged_fused_flop_model->batch_size,
            .max_active_values = logical_ragged_fused_flop_model->max_active_values,
            .flops_per_active_value = logical_ragged_fused_flop_model->flops_per_active_value,
            .fixed_flops_when_nonempty = logical_ragged_fused_flop_model->fixed_flops_when_nonempty,
        };
    }
    std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_byte_accounting;
    if (logical_ragged_fused_byte_model.has_value()) {
        const uint32_t offsets_slot = logical_ragged_fused_byte_model->offsets_input_slot;
        if (offsets_slot >= stageInputs.size() || !runtimeInputIsTensor(stageInputs[offsets_slot])) {
            throw std::runtime_error("Logical ragged fused byte accounting could not bind the runtime partition carrier.");
        }
        logical_runtime_byte_accounting = RuntimeRaggedFusedByteAccounting{
            .row_partition_offsets = runtimeInputTensor(stageInputs[offsets_slot]),
            .batch_size = logical_ragged_fused_byte_model->batch_size,
            .max_active_values = logical_ragged_fused_byte_model->max_active_values,
            .bytes_per_active_value = logical_ragged_fused_byte_model->bytes_per_active_value,
            .fixed_bytes_when_nonempty = logical_ragged_fused_byte_model->fixed_bytes_when_nonempty,
        };
    }
    stampedStages.emplace_back(stampedKernel,
                               std::move(dependency_stage_indices),
                               stage_flops,
                               std::move(runtime_flop_accounting),
                               logical_stage_flops,
                               std::move(logical_runtime_flop_accounting),
                               logical_stage_bytes,
                               std::move(logical_runtime_byte_accounting));
}

}  // namespace ThorImplementation

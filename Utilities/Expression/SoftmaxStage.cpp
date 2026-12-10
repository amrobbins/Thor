#include "Utilities/Expression/SoftmaxStage.h"

#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

StampedSoftmax::StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                               std::unique_ptr<BuiltSoftmax> built,
                               const Tensor& input,
                               const Tensor& output,
                               const Stream& stream)
    : compiled_softmax(std::move(compiled)), built_softmax(std::move(built)), input(input), output(output), stream(stream) {
    if (!compiled_softmax || !built_softmax || compiled_softmax->isRagged() || compiled_softmax->backward) {
        throw std::runtime_error("Dense StampedSoftmax requires a dense forward compiled/built payload.");
    }
    THOR_THROW_IF_FALSE(input.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(output.getDataType() == compiled_softmax->output_dtype);
    // The legacy cuDNN descriptors are built with dense strides (that API has no 16-byte pointer
    // contract, so only density is required).
    if (!input.isDenseContiguous() || !output.isDenseContiguous()) {
        throw std::invalid_argument("cuDNN Softmax input and output must be dense: their descriptors use dense strides.");
    }
}

StampedSoftmax::StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                               CudnnRaggedSoftmaxExecutionState prepared_ragged_state,
                               const Tensor& input,
                               const Tensor& output,
                               const Tensor& offsets,
                               const Stream& stream)
    : compiled_softmax(std::move(compiled)),
      built_softmax(nullptr),
      ragged_state(std::move(prepared_ragged_state)),
      input(input),
      row_partition_offsets(offsets),
      output(output),
      stream(stream) {
    if (!compiled_softmax || !compiled_softmax->isRagged() || compiled_softmax->backward) {
        throw std::runtime_error("Ragged StampedSoftmax forward requires a ragged forward compiled payload.");
    }
    THOR_THROW_IF_FALSE(input.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(output.getDataType() == compiled_softmax->output_dtype);
}

StampedSoftmax::StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                               CudnnRaggedSoftmaxExecutionState prepared_ragged_state,
                               const Tensor& y,
                               const Tensor& dy,
                               const Tensor& dx,
                               const Tensor& offsets,
                               const Stream& stream)
    : compiled_softmax(std::move(compiled)),
      built_softmax(nullptr),
      ragged_state(std::move(prepared_ragged_state)),
      input(y),
      grad_output(dy),
      row_partition_offsets(offsets),
      output(dx),
      stream(stream) {
    if (!compiled_softmax || !compiled_softmax->isRagged() || !compiled_softmax->backward) {
        throw std::runtime_error("Ragged StampedSoftmax backward requires a ragged backward compiled payload.");
    }
    THOR_THROW_IF_FALSE(y.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(dy.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(dx.getDataType() == compiled_softmax->output_dtype);
}

std::optional<uint64_t> StampedSoftmax::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    if (!compiled_softmax || !compiled_softmax->isRagged() || !row_partition_offsets.has_value() ||
        compiled_softmax->ragged_batch_size == 0 || compiled_softmax->ragged_elements_per_value == 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> active_values = runtimeRaggedActiveValueCount(
        row_partition_offsets.value(),
        compiled_softmax->ragged_batch_size,
        compiled_softmax->ragged_max_active_values,
        valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }
    const uint64_t active_elements = raggedFlopCheckedMul(
        active_values.value(), compiled_softmax->ragged_elements_per_value, "StampedSoftmax::runtimeLogicalFlopCount");
    return raggedFlopCheckedMul(active_elements, 5, "StampedSoftmax::runtimeLogicalFlopCount");
}

std::optional<uint64_t> StampedSoftmax::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_softmax || !compiled_softmax->isRagged() || !row_partition_offsets.has_value() ||
            compiled_softmax->ragged_batch_size == 0 || compiled_softmax->ragged_elements_per_value == 0) {
            return std::nullopt;
        }
        const std::optional<uint64_t> active_values = runtimeRaggedActiveValueCount(
            row_partition_offsets.value(),
            compiled_softmax->ragged_batch_size,
            compiled_softmax->ragged_max_active_values,
            valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        const uint64_t active_elements = raggedFlopCheckedMul(
            active_values.value(), compiled_softmax->ragged_elements_per_value, "StampedSoftmax::runtimeLogicalByteCount");
        if (active_elements == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_elements, input, "StampedSoftmax::runtimeLogicalByteCount input");
        if (compiled_softmax->backward) {
            if (!grad_output.has_value()) {
                return std::nullopt;
            }
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(
                    active_elements, grad_output.value(), "StampedSoftmax::runtimeLogicalByteCount grad output"),
                "StampedSoftmax::runtimeLogicalByteCount");
        }
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements, output, "StampedSoftmax::runtimeLogicalByteCount output"),
            "StampedSoftmax::runtimeLogicalByteCount");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedSoftmax::run() { runOn(stream); }

void StampedSoftmax::runOn(Stream& run_stream) const {
    if (compiled_softmax->isRagged()) {
        if (!ragged_state.has_value() || !row_partition_offsets.has_value()) {
            throw std::runtime_error("Ragged StampedSoftmax is missing prepared execution state or row partition offsets.");
        }
        RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
            row_partition_offsets.value(),
            compiled_softmax->ragged_batch_size,
            compiled_softmax->ragged_max_active_values);
        const uint64_t active_values = row_partition.requireHostActiveValueCount();
        if (compiled_softmax->backward) {
            if (!grad_output.has_value()) {
                throw std::runtime_error("Ragged StampedSoftmax backward is missing dY.");
            }
            CudnnRaggedSoftmax::instance().backward(ragged_state.value(),
                                                     {.y = input,
                                                      .dy = grad_output.value(),
                                                      .dx = output,
                                                      .activeValueCount = active_values},
                                                     run_stream);
        } else {
            CudnnRaggedSoftmax::instance().forward(ragged_state.value(),
                                                    {.x = input, .y = output, .activeValueCount = active_values},
                                                    run_stream);
        }
        return;
    }

    CUDNN_CHECK(cudnnSoftmaxForward(run_stream.getCudnnHandle(),
                                    compiled_softmax->algorithm,
                                    compiled_softmax->mode,
                                    alpha,
                                    built_softmax->x_desc,
                                    input.getMemPtr(),
                                    beta,
                                    built_softmax->y_desc,
                                    (void*)output.getMemPtr()));
}

static cudnnDataType_t toCudnnSoftmaxDataType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return CUDNN_DATA_FLOAT;

        case DataType::FP16:
            return CUDNN_DATA_HALF;

        case DataType::BF16:
            return CUDNN_DATA_BFLOAT16;

        case DataType::FP8_E4M3:
            return CUDNN_DATA_FP8_E4M3;

        case DataType::FP8_E5M2:
            return CUDNN_DATA_FP8_E5M2;

        default:
            throw std::runtime_error("toCudnnSoftmaxDataType: unsupported DataType value " + std::to_string(static_cast<int>(dtype)));
    }
}

static cudnnTensorDescriptor_t createCudnnSoftmaxTensorDescriptor(std::vector<uint64_t> dims, DataType dtype) {
    while (dims.size() < 4)
        dims.push_back(1);
    if (dims.size() > 8)
        throw std::runtime_error("cuDNN softmax tensor descriptors support rank <= 8.");

    std::vector<int> cudnn_dims(dims.begin(), dims.end());
    std::vector<int> strides(cudnn_dims.size());
    strides.back() = 1;
    for (int i = static_cast<int>(cudnn_dims.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * cudnn_dims[i + 1];

    cudnnTensorDescriptor_t desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc));
    CUDNN_CHECK(
        cudnnSetTensorNdDescriptor(desc, toCudnnSoftmaxDataType(dtype), static_cast<int>(cudnn_dims.size()), cudnn_dims.data(), strides.data()));
    return desc;
}

std::unique_ptr<BuiltSoftmax> StampedEquation::buildSoftmax(const std::shared_ptr<CompiledSoftmax>& compiled_softmax,
                                                            const Tensor& input,
                                                            const Tensor& output) {
    if (!compiled_softmax) {
        throw std::runtime_error("buildSoftmax requires compiled_softmax.");
    }
    if (input.getDimensions() != output.getDimensions()) {
        throw std::runtime_error("Softmax input and output dimensions must match.");
    }
    if (input.getDataType() != compiled_softmax->input_dtype) {
        throw std::runtime_error("Softmax input dtype does not match compiled input dtype.");
    }
    if (output.getDataType() != compiled_softmax->output_dtype) {
        throw std::runtime_error("Softmax output dtype does not match compiled output dtype.");
    }

    auto built = std::make_unique<BuiltSoftmax>();
    built->x_desc = createCudnnSoftmaxTensorDescriptor(input.getDimensions(), compiled_softmax->input_dtype);
    built->y_desc = createCudnnSoftmaxTensorDescriptor(output.getDimensions(), compiled_softmax->output_dtype);
    return built;
}

DataType CompiledSoftmax::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledSoftmax::stageFlops(const CompiledExecutionStage& stage,
                                     const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty())
        throw std::runtime_error("Softmax stage missing input dims while computing FLOPs.");
    return numelFromDims(stage_input_dims[0]) * 5;
}

std::vector<uint64_t> CompiledSoftmax::stageOutputDims(const CompiledExecutionStage& stage,
                                                       size_t output_idx,
                                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput softmax stage expected one input shape.");
    }
    return stage_input_dims[0];
}

void CompiledSoftmax::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_softmax_inputs = backward ? 3u : (isRagged() ? 2u : 1u);
    if (stage.input_value_ids.size() != expected_softmax_inputs || stage.outputs.size() != 1) {
        throw std::runtime_error(
            "Softmax stage input count does not match its compiled dense/ragged forward/backward contract.");
    }
}

std::shared_ptr<StampedSoftmax> FusedEquation::stampSoftmax(const std::shared_ptr<CompiledSoftmax>& compiledStage,
                                                            const std::vector<Tensor>& inputs,
                                                            const std::optional<Tensor>& preallocatedOutput,
                                                            const Stream& stream,
                                                            const std::vector<uint64_t>& requested_output_shape) const {
    if (!compiledStage) {
        throw std::runtime_error("stampSoftmax requires non-null compiled stage.");
    }
    const size_t expected_inputs = compiledStage->backward ? 3u : (compiledStage->isRagged() ? 2u : 1u);
    if (inputs.size() != expected_inputs) {
        throw std::runtime_error("stampSoftmax input count does not match compiled dense/ragged forward/backward contract.");
    }

    Tensor primaryInput = inputs[0];
    if (primaryInput.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error(
            "Softmax input dtype does not match the compiled input dtype; implicit dtype adapters are not supported.");
    }

    const std::vector<uint64_t> resolved_output_dimensions = primaryInput.getDimensions();
    std::vector<uint64_t> output_dimensions = resolved_output_dimensions;
    if (!requested_output_shape.empty()) {
        verifyRequestedOutputLayout(requested_output_shape, resolved_output_dimensions);
        output_dimensions = requested_output_shape;
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != primaryInput.getPlacement()) {
            throw std::runtime_error("Preallocated softmax output tensor placement does not match the softmax input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated softmax output tensor dtype does not match the compiled softmax output dtype.");
        }
        verifyRequestedOutputLayout(output.getDimensions(), resolved_output_dimensions);
        if (!requested_output_shape.empty() && output.getDimensions() != output_dimensions) {
            throw std::runtime_error("Preallocated softmax output tensor shape does not match the requested output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dimensions);
        output = Tensor(primaryInput.getPlacement(), outputDescriptor);
    }

    if (!compiledStage->isRagged()) {
        std::unique_ptr<BuiltSoftmax> built = StampedEquation::buildSoftmax(compiledStage, primaryInput, output);
        return make_shared<StampedSoftmax>(compiledStage, std::move(built), primaryInput, output, stream);
    }

    const std::vector<uint64_t>& packed_dims = primaryInput.getDimensions();
    if (packed_dims.size() < 2 || packed_dims.front() != compiledStage->ragged_max_active_values) {
        throw std::runtime_error("Ragged Softmax packed input shape does not match max_active_values or lacks a trailing axis.");
    }
    std::vector<uint64_t> trailing_dims(packed_dims.begin() + 1, packed_dims.end());
    if (numelFromDims(trailing_dims) != compiledStage->ragged_elements_per_value) {
        throw std::runtime_error("Ragged Softmax packed trailing shape does not match the row-partition extent metadata.");
    }
    CudnnRaggedSoftmaxDescriptor descriptor;
    descriptor.maxTotalValues = compiledStage->ragged_max_active_values;
    descriptor.trailingDimensions = trailing_dims;
    descriptor.dataType = compiledStage->input_dtype;
    descriptor.kind = compiledStage->algorithm == CUDNN_SOFTMAX_LOG ? CudnnRaggedSoftmaxKind::LogSoftmax
                                                                    : CudnnRaggedSoftmaxKind::Softmax;
    descriptor.debugName = compiledStage->backward ? "expression_ragged_softmax_backward" : "expression_ragged_softmax_forward";
    CudnnRaggedSoftmaxExecutionState state = CudnnRaggedSoftmax::instance().prepare(descriptor, stream);

    if (compiledStage->backward) {
        const Tensor& dy = inputs[1];
        const Tensor& offsets = inputs[2];
        if (dy.getDimensions() != packed_dims || dy.getDataType() != compiledStage->input_dtype) {
            throw std::runtime_error("Ragged Softmax backward dY must match Y shape and dtype.");
        }
        return make_shared<StampedSoftmax>(compiledStage, std::move(state), primaryInput, dy, output, offsets, stream);
    }

    return make_shared<StampedSoftmax>(compiledStage, std::move(state), primaryInput, output, inputs[1], stream);
}

void FusedEquation::StampContext::stampSoftmaxStage(const CompiledExecutionStage& stage,
                                                    std::vector<RuntimeInputValue>& stageInputs,
                                                    std::vector<uint32_t>& dependency_stage_indices,
                                                    uint64_t stage_flops,
                                                    uint64_t logical_stage_bytes) {
    if (!stage.softmax) {
        throw std::runtime_error("Softmax stage missing compiled payload.");
    }
    const size_t expected_inputs = stage.softmax->backward ? 3u : (stage.softmax->isRagged() ? 2u : 1u);
    if (stageInputs.size() != expected_inputs) {
        throw std::runtime_error("Softmax stage input count does not match compiled dense/ragged forward/backward contract.");
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Softmax stage expects exactly one output.");
    }

    std::vector<Tensor> softmaxInputs;
    softmaxInputs.reserve(stageInputs.size());
    for (const RuntimeInputValue& stageInput : stageInputs) {
        softmaxInputs.push_back(runtimeInputTensor(stageInput));
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
    std::optional<Tensor> preallocated = std::nullopt;
    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
        preallocated = preallocated_it->second;
    }

    std::shared_ptr<StampedSoftmax> stampedSoftmax =
        equation.stampSoftmax(stage.softmax, softmaxInputs, preallocated, stream, output_dims);
    Tensor outputTensor = stampedSoftmax->getOutputTensor();

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedSoftmax, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledSoftmax::stampStage(StageStampRequest& request) const {
    request.context.stampSoftmaxStage(request.stage,
                                      request.stage_inputs,
                                      request.dependency_stage_indices,
                                      request.stage_flops,
                                      request.logical_stage_bytes);
}

shared_ptr<CompiledSoftmax> EquationCompiler::compileSoftmax(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Softmax stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isSoftmaxOp(node.op)) {
        throw std::runtime_error("Softmax stage output node is not a softmax operation.");
    }
    const bool backward = node.op == ExprOp::RAGGED_SOFTMAX_BACKWARD;
    const bool ragged = node.ragged_runtime_offsets_input_slot != UINT32_MAX;
    const size_t expected_inputs = backward ? 3u : (ragged ? 2u : 1u);
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("Softmax stage input count does not match its dense/ragged forward/backward contract.");
    }
    if (backward && !ragged) {
        throw std::runtime_error("RAGGED_SOFTMAX_BACKWARD requires structural row-partition metadata.");
    }
    if (node.softmax_mode != CUDNN_SOFTMAX_MODE_CHANNEL) {
        if (ragged || backward) {
            throw std::runtime_error("Ragged Softmax supports only CHANNEL mode over the final trailing dimension.");
        }
    }
    if (ragged && node.softmax_algorithm != CUDNN_SOFTMAX_ACCURATE && node.softmax_algorithm != CUDNN_SOFTMAX_LOG) {
        throw std::runtime_error("Ragged Softmax supports only ACCURATE Softmax or LOG Softmax algorithms.");
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Softmax node is missing its primary input.");
    }
    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT || !input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Softmax primary input must be a local INPUT with resolved dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Softmax node missing resolved output_dtype.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    if (ragged && node.output_dtype.value() != supported_input_dtype) {
        throw std::runtime_error("Ragged Softmax forward/backward requires output storage dtype to match the cuDNN input dtype.");
    }
    if (backward) {
        if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size() || node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Ragged Softmax backward is missing dY or offsets.");
        }
        const ExprNode& dy = expr.nodes[node.rhs];
        const ExprNode& offsets = expr.nodes[node.aux];
        if (dy.op != ExprOp::INPUT || !dy.input_tensor_dtype.has_value() ||
            toSupportedInputDType(node.op, dy.input_tensor_dtype.value()) != supported_input_dtype) {
            throw std::runtime_error("Ragged Softmax backward requires Y and dY with the same supported dtype.");
        }
        if (offsets.op != ExprOp::INPUT || !offsets.input_tensor_dtype.has_value() ||
            !isCanonicalRowPartitionOffsetDataType(offsets.input_tensor_dtype.value())) {
            throw std::runtime_error("Ragged Softmax backward offsets must be canonical UINT32/UINT64 input.");
        }
    } else if (ragged) {
        if (node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Ragged Softmax offsets input slot is out of range.");
        }
        bool found_offsets_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value() ||
                    !isCanonicalRowPartitionOffsetDataType(candidate.input_tensor_dtype.value())) {
                    throw std::runtime_error("Ragged Softmax offsets must be canonical UINT32/UINT64 input.");
                }
                found_offsets_input = true;
                break;
            }
        }
        if (!found_offsets_input) {
            throw std::runtime_error("Ragged Softmax offsets slot does not reference a local INPUT node.");
        }
    }
    if (ragged && (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
                   node.ragged_runtime_elements_per_value == 0)) {
        throw std::runtime_error("Ragged Softmax stage is missing runtime partition metadata.");
    }

    return make_shared<CompiledSoftmax>(node.softmax_algorithm,
                                        node.softmax_mode,
                                        supported_input_dtype,
                                        node.output_dtype.value(),
                                        backward,
                                        node.ragged_runtime_offsets_input_slot,
                                        node.ragged_runtime_batch_size,
                                        node.ragged_runtime_max_active_values,
                                        node.ragged_runtime_elements_per_value);
}

}  // namespace ThorImplementation

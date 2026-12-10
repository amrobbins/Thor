#include "Utilities/Expression/SegmentedStage.h"

#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/ReduceMinMaxBackwardKernel.h"
#include "Utilities/Expression/SegmentedBroadcastKernel.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

StampedSegmentedReduction::StampedSegmentedReduction(std::shared_ptr<CompiledSegmentedReduction> compiled,
                                                     const Tensor& input,
                                                     const Tensor& output,
                                                     const Tensor& segment_offsets,
                                                     const Stream& stream)
    : compiled_segmented_reduction(std::move(compiled)), input(input), segment_offsets(segment_offsets), output(output), stream(stream) {
    if (!compiled_segmented_reduction) {
        throw std::runtime_error("StampedSegmentedReduction requires a compiled segmented reduction descriptor.");
    }
    if (input.getDataType() != compiled_segmented_reduction->input_dtype
        || output.getDataType() != compiled_segmented_reduction->output_dtype
        || segment_offsets.getDataType() != compiled_segmented_reduction->offset_dtype) {
        throw std::runtime_error("Segmented-reduction tensor dtypes do not match the compiled descriptor.");
    }

    ReductionOp cub_op;
    switch (compiled_segmented_reduction->op) {
        case ExprOp::SEGMENTED_REDUCE_SUM:
            cub_op = ReductionOp::Sum;
            break;
        case ExprOp::SEGMENTED_REDUCE_MIN:
            cub_op = ReductionOp::Min;
            break;
        case ExprOp::SEGMENTED_REDUCE_MAX:
            cub_op = ReductionOp::Max;
            break;
        case ExprOp::SEGMENTED_REDUCE_MEAN:
            cub_op = ReductionOp::Mean;
            RowPartitionRuntime::registerLogicalWorkNonEmptyRowCount(segment_offsets);
            break;
        default:
            throw std::runtime_error("Unsupported segmented-reduction op.");
    }

    if (input.getDimensions().empty() || input.getDimensions()[0] == 0 ||
        input.getTotalNumElements() % input.getDimensions()[0] != 0 ||
        input.getTotalNumElements() / input.getDimensions()[0] != compiled_segmented_reduction->elements_per_value) {
        throw std::runtime_error("Segmented-reduction elements-per-value metadata does not match the input tensor shape.");
    }

    cub_segmented_reduction = SegmentedReducer(cub_op, output.getDataType())
                                  .stampRuntimeOffsets(input, output, segment_offsets, stream);
    THOR_THROW_IF_FALSE(cub_segmented_reduction->getPath() == ReductionLayout::Segmented);
}

std::optional<uint64_t> StampedSegmentedReduction::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const {
    const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
    if (offset_dims.size() != 1 || offset_dims[0] < 2 || input.getDimensions().empty()) {
        return std::nullopt;
    }
    const uint64_t batch_size = offset_dims[0] - 1;
    const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
    if (valid_rows > batch_size) {
        return std::nullopt;
    }
    const uint64_t max_active_values = input.getDimensions()[0];
    const std::optional<uint64_t> active_values =
        runtimeRaggedActiveValueCount(segment_offsets, batch_size, max_active_values, valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }

    uint64_t flops = raggedFlopCheckedMul(active_values.value(),
                                          compiled_segmented_reduction->elements_per_value,
                                          "StampedSegmentedReduction");
    if (compiled_segmented_reduction->op == ExprOp::SEGMENTED_REDUCE_MEAN) {
        // Mean adds one division per output channel for each non-empty valid
        // segment.  The full count and every valid-row prefix are derived while
        // authoritative host offsets are already being published, so telemetry
        // remains O(1) and never scans offsets.
        const std::optional<uint64_t> nonempty_segments =
            valid_rows == batch_size
                ? RowPartitionRuntime::getPublishedHostNonEmptyRowCountIfAvailable(segment_offsets)
                : RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(
                      segment_offsets, valid_rows);
        if (!nonempty_segments.has_value() || nonempty_segments.value() > valid_rows) {
            return std::nullopt;
        }
        flops = raggedFlopCheckedAdd(
            flops,
            raggedFlopCheckedMul(nonempty_segments.value(),
                                 compiled_segmented_reduction->elements_per_value,
                                 "StampedSegmentedReduction mean"),
            "StampedSegmentedReduction mean");
    }
    return flops;
}

std::optional<uint64_t> StampedSegmentedReduction::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2 || input.getDimensions().empty()) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size) {
            return std::nullopt;
        }
        const uint64_t max_active_values = input.getDimensions()[0];
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(segment_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }

        const uint64_t active_input_elements = raggedFlopCheckedMul(
            active_values.value(),
            compiled_segmented_reduction->elements_per_value,
            "StampedSegmentedReduction::runtimeLogicalByteCount input elements");
        const uint64_t valid_output_elements = raggedFlopCheckedMul(
            valid_rows,
            compiled_segmented_reduction->elements_per_value,
            "StampedSegmentedReduction::runtimeLogicalByteCount output elements");
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_input_elements, input, "StampedSegmentedReduction::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                valid_output_elements, output, "StampedSegmentedReduction::runtimeLogicalByteCount output"),
            "StampedSegmentedReduction::runtimeLogicalByteCount");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedSegmentedReduction::run() { runOn(stream); }

void StampedSegmentedReduction::runOn(Stream& run_stream) const {
    if (segmented_arg_reduction != nullptr) {
        segmented_arg_reduction->runOn(run_stream);
        const Tensor& indices = winner_indices.value();
        launchSegmentedMinMaxWinnerValues(input.getMemPtr(),
                                          input.getDataType(),
                                          indices.getMemPtr(),
                                          indices.getDataType(),
                                          output.getMemPtr(),
                                          output.getDataType(),
                                          output.getTotalNumElements(),
                                          compiled_segmented_reduction->op == ExprOp::SEGMENTED_REDUCE_MIN,
                                          run_stream.getStream());
        return;
    }
    THOR_THROW_IF_FALSE(cub_segmented_reduction != nullptr);
    cub_segmented_reduction->runOn(run_stream);
}

bool StampedSegmentedReduction::canProvideWinnerIndicesFor(ArgReductionOp backward_op,
                                                           const Tensor& backward_input,
                                                           const Tensor& backward_offsets,
                                                           DataType index_dtype) const {
    const ExprOp op = compiled_segmented_reduction->op;
    if (op != (backward_op == ArgReductionOp::ArgMin ? ExprOp::SEGMENTED_REDUCE_MIN : ExprOp::SEGMENTED_REDUCE_MAX)) {
        return false;
    }
    if (!tensorMatches(input, backward_input) || !tensorMatches(segment_offsets, backward_offsets)) {
        return false;
    }
    if (!SegmentedArgReducer::isInputDataTypeSupported(input.getDataType()) ||
        !segmentedMinMaxWinnerValuesSupported(input.getDataType(), output.getDataType())) {
        return false;
    }
    if (index_dtype != DataType::UINT32 && index_dtype != DataType::UINT64) {
        return false;
    }
    if (index_dtype == DataType::UINT32 && input.getTotalNumElements() > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    // Kept once, in one index type.
    return !winner_indices.has_value() || winner_indices->getDataType() == index_dtype;
}

Tensor StampedSegmentedReduction::retainWinnerIndicesForBackward(DataType index_dtype) {
    if (segmented_arg_reduction != nullptr) {
        THOR_THROW_IF_FALSE(winner_indices->getDataType() == index_dtype);
        return winner_indices.value();
    }
    const ExprOp op = compiled_segmented_reduction->op;
    THOR_THROW_IF_FALSE(op == ExprOp::SEGMENTED_REDUCE_MIN || op == ExprOp::SEGMENTED_REDUCE_MAX);
    Tensor indices;
    {
        ScopedGpuAllocationContext allocation_context("segment_minmax_forward_winner_indices");
        indices = Tensor(input.getPlacement(), TensorDescriptor(index_dtype, output.getDimensions()));
    }
    segmented_arg_reduction =
        SegmentedArgReducer(op == ExprOp::SEGMENTED_REDUCE_MIN ? ArgReductionOp::ArgMin : ArgReductionOp::ArgMax, index_dtype)
            .stampRuntimeOffsets(input, indices, segment_offsets, stream);
    winner_indices = indices;
    cub_segmented_reduction.reset();
    return indices;
}

StampedSegmentedBroadcast::StampedSegmentedBroadcast(std::shared_ptr<CompiledSegmentedBroadcast> compiled,
                                                     const Tensor& per_segment_values,
                                                     const Tensor& segment_offsets,
                                                     const Tensor& output,
                                                     const Stream& stream)
    : compiled_segmented_broadcast(std::move(compiled)),
      per_segment_values(per_segment_values),
      segment_offsets(segment_offsets),
      output(output),
      stream(stream) {
    if (!compiled_segmented_broadcast) {
        throw std::runtime_error("StampedSegmentedBroadcast requires a compiled descriptor.");
    }
    if (per_segment_values.getDataType() != compiled_segmented_broadcast->input_dtype ||
        output.getDataType() != compiled_segmented_broadcast->output_dtype ||
        segment_offsets.getDataType() != compiled_segmented_broadcast->offset_dtype) {
        throw std::runtime_error("StampedSegmentedBroadcast tensor dtypes do not match the compiled descriptor.");
    }
    if (per_segment_values.getDimensions().empty()) {
        throw std::runtime_error("StampedSegmentedBroadcast requires per-segment values with rank >= 1.");
    }
    std::vector<uint64_t> expected_output_dims = per_segment_values.getDimensions();
    expected_output_dims[0] = compiled_segmented_broadcast->max_output_values;
    if (output.getDimensions() != expected_output_dims) {
        throw std::runtime_error("StampedSegmentedBroadcast output shape does not match [max_output_values,D...].");
    }
    if (per_segment_values.getDimensions()[0] == 0 || compiled_segmented_broadcast->max_output_values == 0 ||
        per_segment_values.getTotalNumElements() % per_segment_values.getDimensions()[0] != 0 ||
        per_segment_values.getTotalNumElements() / per_segment_values.getDimensions()[0] !=
            compiled_segmented_broadcast->elements_per_value ||
        output.getTotalNumElements() % compiled_segmented_broadcast->max_output_values != 0 ||
        output.getTotalNumElements() / compiled_segmented_broadcast->max_output_values !=
            compiled_segmented_broadcast->elements_per_value) {
        throw std::runtime_error("StampedSegmentedBroadcast elements-per-value metadata does not match tensor shapes.");
    }
}

std::optional<uint64_t> StampedSegmentedBroadcast::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const {
    const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
    if (offset_dims.size() != 1 || offset_dims[0] < 2) {
        return std::nullopt;
    }
    const uint64_t batch_size = offset_dims[0] - 1;
    const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
    if (valid_rows > batch_size) {
        return std::nullopt;
    }
    const std::optional<uint64_t> active_values =
        runtimeRaggedActiveValueCount(segment_offsets,
                                      batch_size,
                                      compiled_segmented_broadcast->max_output_values,
                                      valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }
    uint64_t flops = raggedFlopCheckedMul(active_values.value(),
                                          compiled_segmented_broadcast->elements_per_value,
                                          "StampedSegmentedBroadcast");
    if (compiled_segmented_broadcast->normalize_by_segment_length) {
        flops = raggedFlopCheckedMul(flops, 2, "StampedSegmentedBroadcast normalized");
    }
    return flops;
}

std::optional<uint64_t> StampedSegmentedBroadcast::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2 || per_segment_values.getDimensions().empty()) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size || per_segment_values.getDimensions()[0] != batch_size) {
            return std::nullopt;
        }
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(segment_offsets,
                                          batch_size,
                                          compiled_segmented_broadcast->max_output_values,
                                          valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }

        // Both sides use the same semantic row prefix.  The segment-side input
        // consists of exactly valid_rows rows (including empty segments), while
        // the packed output consists of hostOffsets[valid_rows] active values.
        // Row offsets themselves are structural metadata and are not logical bytes.
        const uint64_t valid_input_elements = raggedFlopCheckedMul(
            valid_rows,
            compiled_segmented_broadcast->elements_per_value,
            "StampedSegmentedBroadcast::runtimeLogicalByteCount input elements");
        const uint64_t active_output_elements = raggedFlopCheckedMul(
            active_values.value(),
            compiled_segmented_broadcast->elements_per_value,
            "StampedSegmentedBroadcast::runtimeLogicalByteCount output elements");
        uint64_t bytes = logicalTensorBytesForActiveElements(
            valid_input_elements,
            per_segment_values,
            "StampedSegmentedBroadcast::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_output_elements, output, "StampedSegmentedBroadcast::runtimeLogicalByteCount output"),
            "StampedSegmentedBroadcast::runtimeLogicalByteCount");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedSegmentedBroadcast::run() { runOn(stream); }

void StampedSegmentedBroadcast::runOn(Stream& run_stream) const {
    launchSegmentedBroadcast(per_segment_values,
                             segment_offsets,
                             output,
                             compiled_segmented_broadcast->normalize_by_segment_length,
                             run_stream);
}

DataType CompiledSegmentedReduction::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledSegmentedReduction::stageFlops(const CompiledExecutionStage& stage,
                                                const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("SegmentedReduction stage missing input dims while computing FLOPs.");
    }
    uint64_t flops = numelFromDims(stage_input_dims[0]);
    if (op == ExprOp::SEGMENTED_REDUCE_MEAN) {
        if (stage_input_dims.size() != 2 || stage_input_dims[1].size() != 1 || stage_input_dims[1][0] == 0) {
            throw std::runtime_error("Segmented mean stage requires a non-empty rank-1 offsets shape while computing FLOPs.");
        }
        const uint64_t mean_divisions =
            checkedMulU64(stage_input_dims[1][0] - 1, elements_per_value, "computeSegmentedMeanStageFlops");
        flops = checkedAddU64(flops, mean_divisions, "computeSegmentedMeanStageFlops");
    }
    return flops;
}

uint64_t CompiledSegmentedReduction::stageLogicalBytes(StageLogicalByteTally& tally) const {
    (void)tally;
    // Runtime-active extent is supplied by their stamped stage accounting.
    return 0;
}

std::vector<uint64_t> CompiledSegmentedReduction::stageOutputDims(const CompiledExecutionStage& stage,
                                                                  size_t output_idx,
                                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.size() != 2) {
        throw std::runtime_error("resolveOutputDimsForStageOutput segmented-reduction stage expected values and offsets shapes.");
    }
    if (stage_input_dims[0].empty() || stage_input_dims[1].size() != 1 || stage_input_dims[1][0] == 0) {
        throw std::runtime_error("resolveOutputDimsForStageOutput segmented-reduction requires values [N,D...] and non-empty rank-1 offsets.");
    }
    std::vector<uint64_t> output_dims = stage_input_dims[0];
    output_dims[0] = stage_input_dims[1][0] - 1;
    if (numelFromDims(stage_input_dims[0]) !=
            checkedMulU64(stage_input_dims[0][0],
                          elements_per_value,
                          "segmentedReductionInputNumel") ||
        numelFromDims(output_dims) !=
            checkedMulU64(output_dims[0],
                          elements_per_value,
                          "segmentedReductionOutputNumel")) {
        throw std::runtime_error("resolveOutputDimsForStageOutput segmented-reduction elements-per-value metadata mismatch.");
    }
    return output_dims;
}

void CompiledSegmentedReduction::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != 2 || stage.outputs.size() != 1) {
        throw std::runtime_error("Segmented-reduction stage expected values, offsets, and one output.");
    }
}

DataType CompiledSegmentedBroadcast::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledSegmentedBroadcast::stageFlops(const CompiledExecutionStage& stage,
                                                const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)stage_input_dims;
    uint64_t flops = checkedMulU64(max_output_values, elements_per_value, "computeSegmentedBroadcastStageFlops");
    if (normalize_by_segment_length) {
        flops = checkedAddU64(flops, flops, "computeSegmentedBroadcastStageFlops");
    }
    return flops;
}

uint64_t CompiledSegmentedBroadcast::stageLogicalBytes(StageLogicalByteTally& tally) const {
    (void)tally;
    // Runtime-active extent is supplied by their stamped stage accounting.
    return 0;
}

std::vector<uint64_t> CompiledSegmentedBroadcast::stageOutputDims(const CompiledExecutionStage& stage,
                                                                  size_t output_idx,
                                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.size() != 2 || stage_input_dims[0].empty() || stage_input_dims[1].size() != 1) {
        throw std::runtime_error("resolveOutputDimsForStageOutput segmented-broadcast requires values [B,D...] and offsets [B+1].");
    }
    if (stage_input_dims[1][0] != stage_input_dims[0][0] + 1) {
        throw std::runtime_error("resolveOutputDimsForStageOutput segmented-broadcast offsets must have batch_size + 1 elements.");
    }
    std::vector<uint64_t> output_dims = stage_input_dims[0];
    output_dims[0] = max_output_values;
    if (numelFromDims(stage_input_dims[0]) !=
            checkedMulU64(stage_input_dims[0][0],
                          elements_per_value,
                          "segmentedBroadcastInputNumel") ||
        numelFromDims(output_dims) !=
            checkedMulU64(output_dims[0],
                          elements_per_value,
                          "segmentedBroadcastOutputNumel")) {
        throw std::runtime_error("resolveOutputDimsForStageOutput segmented-broadcast elements-per-value metadata mismatch.");
    }
    return output_dims;
}

void CompiledSegmentedBroadcast::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.input_value_ids.size() != 2 || stage.outputs.size() != 1) {
        throw std::runtime_error("Segmented-broadcast stage expected per-segment values, offsets, and one output.");
    }
}

void FusedEquation::StampContext::stampSegmentedReductionStage(const CompiledExecutionStage& stage,
                                                               std::vector<RuntimeInputValue>& stageInputs,
                                                               std::vector<uint32_t>& dependency_stage_indices,
                                                               uint64_t stage_flops) {
    if (!stage.segmented_reduction) {
        throw std::runtime_error("Segmented-reduction stage missing compiled payload.");
    }
    if (stageInputs.size() != 2) {
        throw std::runtime_error("Segmented-reduction stage expects values and offsets inputs.");
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Segmented-reduction stage expects exactly one output.");
    }

    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor offsetsTensor = runtimeInputTensor(stageInputs[1]);
    const CompiledStageOutput& stageOutput = stage.outputs[0];

    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
    Tensor outputTensor;
    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
        outputTensor = preallocated_it->second;
    } else {
        TensorDescriptor outputDescriptor(stage.segmented_reduction->output_dtype, output_dims);
        outputTensor = Tensor(inputTensor.getPlacement(), outputDescriptor);
    }

    std::shared_ptr<StampedSegmentedReduction> stampedSegmentedReduction =
        std::make_shared<StampedSegmentedReduction>(stage.segmented_reduction, inputTensor, outputTensor, offsetsTensor, stream);

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedSegmentedReduction, std::move(dependency_stage_indices), stage_flops);
}

void CompiledSegmentedReduction::stampStage(StageStampRequest& request) const {
    request.context.stampSegmentedReductionStage(request.stage,
                                                 request.stage_inputs,
                                                 request.dependency_stage_indices,
                                                 request.stage_flops);
}

void FusedEquation::StampContext::stampSegmentedBroadcastStage(const CompiledExecutionStage& stage,
                                                               std::vector<RuntimeInputValue>& stageInputs,
                                                               std::vector<uint32_t>& dependency_stage_indices,
                                                               uint64_t stage_flops) {
    if (!stage.segmented_broadcast) {
        throw std::runtime_error("Segmented-broadcast stage missing compiled payload.");
    }
    if (stageInputs.size() != 2 || stage.outputs.size() != 1) {
        throw std::runtime_error("Segmented-broadcast stage expects per-segment values, offsets, and one output.");
    }

    Tensor perSegmentValues = runtimeInputTensor(stageInputs[0]);
    Tensor offsetsTensor = runtimeInputTensor(stageInputs[1]);
    const CompiledStageOutput& stageOutput = stage.outputs[0];

    std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
    if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
        verifyRequestedOutputLayout(requested_it->second, output_dims);
        output_dims = requested_it->second;
    }

    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
    Tensor outputTensor;
    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
        outputTensor = preallocated_it->second;
    } else {
        TensorDescriptor outputDescriptor(stage.segmented_broadcast->output_dtype, output_dims);
        outputTensor = Tensor(perSegmentValues.getPlacement(), outputDescriptor);
    }

    std::shared_ptr<StampedSegmentedBroadcast> stampedSegmentedBroadcast =
        std::make_shared<StampedSegmentedBroadcast>(stage.segmented_broadcast,
                                                   perSegmentValues,
                                                   offsetsTensor,
                                                   outputTensor,
                                                   stream);

    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedSegmentedBroadcast, std::move(dependency_stage_indices), stage_flops);
}

void CompiledSegmentedBroadcast::stampStage(StageStampRequest& request) const {
    request.context.stampSegmentedBroadcastStage(request.stage,
                                                 request.stage_inputs,
                                                 request.dependency_stage_indices,
                                                 request.stage_flops);
}

shared_ptr<CompiledSegmentedReduction> EquationCompiler::compileSegmentedReduction(const PhysicalExpression& expr) {
    if (expr.numInputs() != 2) {
        throw std::runtime_error("Segmented-reduction stage must have exactly two inputs: values and offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-reduction stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isSegmentedReduceOp(node.op)) {
        throw std::runtime_error("Segmented-reduction stage output node is not a supported segmented reduction op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-reduction node is missing values or offsets input.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& offsets_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || offsets_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Segmented-reduction stage inputs must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !offsets_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Segmented-reduction input nodes missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Segmented-reduction node missing resolved output_dtype.");
    }
    if (!SegmentedReducer::isOffsetDataTypeSupported(offsets_node.input_tensor_dtype.value())) {
        throw std::runtime_error("Expression segmented-reduction offsets dtype must be UINT32 or UINT64.");
    }

    const DataType input_dtype = input_node.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    if (!SegmentedReducer::isInputDataTypeSupported(input_dtype)) {
        throw std::runtime_error("Expression segmented-reduction input dtype is not supported.");
    }
    // SegmentedReducer converts source storage to FP32 for accumulation and
    // converts once to the configured output storage dtype.  Do not force an
    // input materialization merely because a caller requests FP32 reduction
    // statistics from FP8/FP16/BF16 ragged values.
    try {
        (void)SegmentedReducer(node.op == ExprOp::SEGMENTED_REDUCE_SUM ? ReductionOp::Sum :
                                   node.op == ExprOp::SEGMENTED_REDUCE_MIN ? ReductionOp::Min :
                                   node.op == ExprOp::SEGMENTED_REDUCE_MAX ? ReductionOp::Max : ReductionOp::Mean,
                                   output_dtype)
            .resolveOutputDataType(input_dtype);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("Expression segmented-reduction output dtype is not supported: ") + e.what());
    }
    switch (node.op) {
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
            break;
        default:
            throw std::runtime_error("Unsupported segmented-reduction op.");
    }

    if (node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("Expression segmented-reduction elements-per-value metadata must be non-zero.");
    }

    return make_shared<CompiledSegmentedReduction>(node.op,
                                                   input_dtype,
                                                   node.output_dtype.value(),
                                                   offsets_node.input_tensor_dtype.value(),
                                                   node.ragged_runtime_elements_per_value);
}

shared_ptr<CompiledSegmentedBroadcast> EquationCompiler::compileSegmentedBroadcast(const PhysicalExpression& expr) {
    if (expr.numInputs() != 2) {
        throw std::runtime_error("Segmented-broadcast stage must have exactly two inputs.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-broadcast stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isSegmentedBroadcastOp(node.op)) {
        throw std::runtime_error("Segmented-broadcast stage output node is not SEGMENTED_BROADCAST.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-broadcast node is missing per-segment values or offsets input.");
    }
    if (node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("Segmented-broadcast node is missing packed output-capacity metadata.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& offsets_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || offsets_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Segmented-broadcast stage inputs must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !offsets_node.input_tensor_dtype.has_value() || !node.output_dtype.has_value()) {
        throw std::runtime_error("Segmented-broadcast stage is missing resolved dtypes.");
    }
    if (!isCanonicalRowPartitionOffsetDataType(offsets_node.input_tensor_dtype.value())) {
        throw std::runtime_error("Segmented-broadcast offsets dtype must be UINT32 or UINT64.");
    }
    if (input_node.input_tensor_dtype.value() != node.output_dtype.value()) {
        throw std::runtime_error("Segmented-broadcast input and output dtypes must match.");
    }

    switch (node.output_dtype.value()) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
        case DataType::FP64:
            break;
        default:
            throw std::runtime_error("Segmented-broadcast requires a floating expression dtype.");
    }

    return make_shared<CompiledSegmentedBroadcast>(input_node.input_tensor_dtype.value(),
                                                   node.output_dtype.value(),
                                                   offsets_node.input_tensor_dtype.value(),
                                                   node.ragged_runtime_max_active_values,
                                                   node.ragged_runtime_elements_per_value,
                                                   node.segmented_broadcast_normalize_by_length);
}

}  // namespace ThorImplementation

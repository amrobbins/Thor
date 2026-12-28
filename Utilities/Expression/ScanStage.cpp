#include "Utilities/Expression/ScanStage.h"

#include <stdexcept>
#include <string>

#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedEquationInternal.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

static uint64_t checkedFinalScanAxis(const std::vector<uint64_t>& dims, uint64_t encoded_axis) {
    if (dims.empty()) {
        throw std::runtime_error("Expression scan requires rank >= 1.");
    }
    const uint64_t final_axis = static_cast<uint64_t>(dims.size() - 1);
    const uint64_t axis = (encoded_axis == UINT64_MAX) ? final_axis : encoded_axis;
    if (axis >= dims.size()) {
        throw std::runtime_error("Expression scan axis is out of range for input rank.");
    }
    if (axis != final_axis) {
        throw std::runtime_error("Expression scan currently supports only the final contiguous axis.");
    }
    return axis;
}

static bool isArgScanOp(ScanOp op) { return op == ScanOp::ArgMin || op == ScanOp::ArgMax; }

static SegmentedScanMode segmentedScanModeFor(ScanMode mode) {
    return mode == ScanMode::Exclusive ? SegmentedScanMode::Exclusive : SegmentedScanMode::Inclusive;
}

static SegmentedScanDirection segmentedScanDirectionFor(bool reverse) {
    return reverse ? SegmentedScanDirection::Reverse : SegmentedScanDirection::Forward;
}

SegmentedScanOp segmentedScanOpFor(ScanOp op) {
    switch (op) {
        case ScanOp::Sum:
            return SegmentedScanOp::Sum;
        case ScanOp::Max:
            return SegmentedScanOp::Max;
        case ScanOp::Min:
            return SegmentedScanOp::Min;
        case ScanOp::Product:
            return SegmentedScanOp::Product;
        case ScanOp::ArgMax:
            return SegmentedScanOp::ArgMax;
        case ScanOp::ArgMin:
            return SegmentedScanOp::ArgMin;
    }
    throw std::runtime_error("Unsupported Expression scan op.");
}

StampedScan::StampedScan(std::shared_ptr<CompiledScan> compiled,
                         const Tensor& input,
                         const Tensor& output,
                         const Stream& stream,
                         std::optional<Tensor> segment_offsets,
                         std::optional<Tensor> value_output)
    : compiled_scan(std::move(compiled)),
      input(input),
      output(output),
      value_output(value_output.value_or(Tensor())),
      segment_offsets(std::move(segment_offsets)),
      has_value_output(value_output.has_value()),
      stream(stream) {
    if (!compiled_scan) {
        throw std::runtime_error("StampedScan requires a compiled scan descriptor.");
    }
    if (input.getDataType() != compiled_scan->input_dtype || output.getDataType() != compiled_scan->output_dtype) {
        throw std::runtime_error("StampedScan tensor dtypes do not match the compiled scan descriptor.");
    }
    const bool arg_scan = isArgScanOp(compiled_scan->op);
    if (arg_scan) {
        if (output.getDataType() != DataType::UINT32) {
            throw std::runtime_error("Expression arg scan output dtype must be UINT32.");
        }
        if (has_value_output) {
            if (value_output.value().getDataType() != input.getDataType()) {
                throw std::runtime_error("Expression paired arg scan value output dtype must match input dtype.");
            }
            if (value_output.value().getPlacement() != input.getPlacement()) {
                throw std::runtime_error("Expression paired arg scan value output must be on the same GPU placement as input.");
            }
            if (value_output.value().getDimensions() != input.getDimensions()) {
                throw std::runtime_error("Expression paired arg scan value output shape must match input shape.");
            }
        }
    }
    if (input.getPlacement() != output.getPlacement()) {
        throw std::runtime_error("Expression scan input and output must be on the same GPU placement.");
    }
    if (input.getDimensions() != output.getDimensions()) {
        throw std::runtime_error("Expression scan output shape must match input shape.");
    }
    if (compiled_scan->segmented_by_offsets != this->segment_offsets.has_value()) {
        throw std::runtime_error("StampedScan segmented-offset input does not match the compiled scan descriptor.");
    }

    const std::vector<uint64_t> dims = input.getDimensions();
    checkedFinalScanAxis(dims, compiled_scan->axis);

    // Thor's scan kernel; its constructor refuses what it does not take (SegmentedScan.h).
    const SegmentedScanOp op = segmentedScanOpFor(compiled_scan->op);
    const SegmentedScanMode mode = segmentedScanModeFor(compiled_scan->mode);
    const SegmentedScanDirection direction = segmentedScanDirectionFor(compiled_scan->reverse);
    if (compiled_scan->segmented_by_offsets) {
        const Tensor& offsets = this->segment_offsets.value();
        if (!compiled_scan->offset_dtype.has_value() || offsets.getDataType() != compiled_scan->offset_dtype.value()) {
            throw std::runtime_error("StampedScan segment-offset dtype does not match the compiled scan descriptor.");
        }
        if (offsets.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Expression segmented_scan input and offsets must be on the same GPU placement.");
        }
        const std::vector<uint64_t> offset_dims = offsets.getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] == 0) {
            throw std::runtime_error("Expression segmented_scan offsets must be a non-empty rank-1 tensor of shape [num_segments + 1].");
        }
        segmented_scan = std::make_shared<const SegmentedScan>(op, mode, direction, input, output, offsets, value_output);
    } else {
        const uint64_t row_length = dims.empty() ? input.getTotalNumElements() : dims.back();
        segmented_scan = std::make_shared<const SegmentedScan>(op, mode, direction, input, output, row_length, value_output);
    }
}

std::optional<uint64_t> StampedScan::runtimeLogicalElementCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_scan || !compiled_scan->segmented_by_offsets || !segment_offsets.has_value()) {
            return std::nullopt;
        }
        const std::vector<uint64_t> offset_dims = segment_offsets->getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        return runtimeRaggedActiveValueCount(
            segment_offsets.value(), batch_size, input.getTotalNumElements(), valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedScan::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    return runtimeLogicalElementCount(valid_example_count);
}

std::optional<uint64_t> StampedScan::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_elements = runtimeLogicalElementCount(valid_example_count);
        if (!active_elements.has_value()) {
            return std::nullopt;
        }
        if (active_elements.value() == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_elements.value(), input, "StampedScan::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements.value(), output, "StampedScan::runtimeLogicalByteCount output"),
            "StampedScan::runtimeLogicalByteCount");
        if (has_value_output) {
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(
                    active_elements.value(), value_output, "StampedScan::runtimeLogicalByteCount value output"),
                "StampedScan::runtimeLogicalByteCount");
        }
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

StageIoDiagnostic StampedScan::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = "op " + std::to_string(static_cast<int>(compiled_scan->op)) + ", mode " + std::to_string(static_cast<int>(compiled_scan->mode)) +
                        ", axis " + std::to_string(compiled_scan->axis) + (compiled_scan->reverse ? ", reverse" : "");
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
    detail::addStageTensor(diagnostic.reads, "offsets", segment_offsets);
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
    if (has_value_output) detail::addStageTensor(diagnostic.writes, "values", value_output);
    return diagnostic;
}

void StampedScan::run() { runOn(stream); }

void StampedScan::runOn(Stream& run_stream) const { segmented_scan->runOn(run_stream); }

StampedScanMinMaxBackward::StampedScanMinMaxBackward(std::shared_ptr<CompiledScanMinMaxBackward> compiled,
                                                     const Tensor& input,
                                                     const Tensor& grad_output,
                                                     const Tensor& output,
                                                     const Stream& stream,
                                                     std::optional<Tensor> segment_offsets)
    : compiled_scan_minmax_backward(std::move(compiled)),
      input(input),
      grad_output(grad_output),
      output(output),
      segment_offsets(std::move(segment_offsets)),
      stream(stream) {
    if (!compiled_scan_minmax_backward) {
        throw std::runtime_error("StampedScanMinMaxBackward requires a compiled descriptor.");
    }
    if (input.getDataType() != compiled_scan_minmax_backward->input_dtype ||
        grad_output.getDataType() != compiled_scan_minmax_backward->grad_output_dtype ||
        output.getDataType() != compiled_scan_minmax_backward->output_dtype) {
        throw std::runtime_error("StampedScanMinMaxBackward tensor dtypes do not match the compiled descriptor.");
    }
    if (grad_output.getDimensions() != input.getDimensions() || output.getDimensions() != input.getDimensions()) {
        throw std::runtime_error("StampedScanMinMaxBackward expects input, grad and output with matching shapes.");
    }
    if (compiled_scan_minmax_backward->segmented_by_offsets != this->segment_offsets.has_value()) {
        throw std::runtime_error("StampedScanMinMaxBackward segmented-offset input does not match the compiled descriptor.");
    }
    const std::vector<uint64_t> dims = input.getDimensions();
    checkedFinalScanAxis(dims, compiled_scan_minmax_backward->axis);

    // Thor's fused kernel; its constructor refuses what it does not take (ScanMinMaxBackward.h).
    const bool min = compiled_scan_minmax_backward->value_op == ScanOp::Min;
    const SegmentedScanMode mode = segmentedScanModeFor(compiled_scan_minmax_backward->mode);
    const SegmentedScanDirection direction = segmentedScanDirectionFor(compiled_scan_minmax_backward->reverse);
    if (this->segment_offsets.has_value()) {
        backward = std::make_shared<const ScanMinMaxBackward>(min, mode, direction, input, grad_output, output, this->segment_offsets.value());
    } else {
        const uint64_t row_length = dims.empty() ? input.getTotalNumElements() : dims.back();
        backward = std::make_shared<const ScanMinMaxBackward>(min, mode, direction, input, grad_output, output, row_length);
    }
}

std::optional<uint64_t> StampedScanMinMaxBackward::runtimeLogicalElementCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_scan_minmax_backward || !compiled_scan_minmax_backward->segmented_by_offsets ||
            !segment_offsets.has_value()) {
            return std::nullopt;
        }
        const std::vector<uint64_t> offset_dims = segment_offsets->getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        return runtimeRaggedActiveValueCount(
            segment_offsets.value(), batch_size, input.getTotalNumElements(), valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedScanMinMaxBackward::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    const std::optional<uint64_t> active_elements = runtimeLogicalElementCount(valid_example_count);
    if (!active_elements.has_value()) {
        return std::nullopt;
    }
    return raggedFlopCheckedMul(active_elements.value(), 4, "StampedScanMinMaxBackward");
}

std::optional<uint64_t> StampedScanMinMaxBackward::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_elements = runtimeLogicalElementCount(valid_example_count);
        if (!active_elements.has_value()) {
            return std::nullopt;
        }
        if (active_elements.value() == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_elements.value(), input, "StampedScanMinMaxBackward::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements.value(), grad_output, "StampedScanMinMaxBackward::runtimeLogicalByteCount grad"),
            "StampedScanMinMaxBackward::runtimeLogicalByteCount grad");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements.value(), output, "StampedScanMinMaxBackward::runtimeLogicalByteCount output"),
            "StampedScanMinMaxBackward::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

StageIoDiagnostic StampedScanMinMaxBackward::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    const CompiledScanMinMaxBackward& compiled = *compiled_scan_minmax_backward;
    diagnostic.detail = "op " + std::to_string(static_cast<int>(compiled.value_op)) + ", mode " + std::to_string(static_cast<int>(compiled.mode)) + ", axis " +
                        std::to_string(compiled.axis) + (compiled.reverse ? ", reverse" : "");
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
    diagnostic.reads.push_back(detail::stageTensorDiagnostic("dOutput", grad_output));
    detail::addStageTensor(diagnostic.reads, "offsets", segment_offsets);
    diagnostic.writes.push_back(detail::stageTensorDiagnostic("dInput", output));
    return diagnostic;
}

void StampedScanMinMaxBackward::run() { runOn(stream); }

void StampedScanMinMaxBackward::runOn(Stream& run_stream) const { backward->runOn(run_stream); }

DataType CompiledScan::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    if (stage.outputs[output_idx].local_node_idx < stage.expr.nodes.size()) {
        const ExprNode& output_node = stage.expr.nodes[stage.outputs[output_idx].local_node_idx];
        if (output_node.output_dtype.has_value()) {
            return output_node.output_dtype.value();
        }
    }
    return output_dtype;
}

uint64_t CompiledScan::stageFlops(const CompiledExecutionStage& stage,
                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty())
        throw std::runtime_error("Scan stage missing input dims while computing FLOPs.");
    return numelFromDims(stage_input_dims[0]);
}

std::vector<uint64_t> CompiledScan::stageOutputDims(const CompiledExecutionStage& stage,
                                                    size_t output_idx,
                                                    const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput scan stage expected one input shape.");
    }
    return stage_input_dims[0];
}

void CompiledScan::checkStageArity(const CompiledExecutionStage& stage) const {
    const size_t expected_scan_inputs = segmented_by_offsets ? 2 : 1;
    if (stage.input_value_ids.size() != expected_scan_inputs || stage.outputs.empty() || stage.outputs.size() > 2) {
        throw std::runtime_error("Scan stage expected its compiled input count and one or two outputs.");
    }
}

DataType CompiledScanMinMaxBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

uint64_t CompiledScanMinMaxBackward::stageFlops(const CompiledExecutionStage& stage,
                                                const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (stage_input_dims.empty()) {
        throw std::runtime_error("ScanMinMaxBackward stage missing input dims while computing FLOPs.");
    }
    return checkedMulU64(numelFromDims(stage_input_dims[0]), 4, "computeScanMinMaxBackwardStageFlops");
}

std::vector<uint64_t> CompiledScanMinMaxBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                  size_t output_idx,
                                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    if (stage_input_dims.empty()) {
        throw std::runtime_error(
            "resolveOutputDimsForStageOutput scan-min/max-backward stage expected at least one input shape.");
    }
    return stage_input_dims[0];
}

void FusedEquation::StampContext::stampScanStage(const CompiledExecutionStage& stage,
                                                 std::vector<RuntimeInputValue>& stageInputs,
                                                 std::vector<uint32_t>& dependency_stage_indices,
                                                 uint64_t stage_flops,
                                                 uint64_t logical_stage_bytes) {
    if (!stage.scan) {
        throw std::runtime_error("Scan stage missing compiled payload.");
    }
    const size_t expected_scan_inputs = stage.scan->segmented_by_offsets ? 2 : 1;
    if (stageInputs.size() != expected_scan_inputs) {
        throw std::runtime_error("Scan stage expects its compiled input count.");
    }
    if (stage.outputs.empty() || stage.outputs.size() > 2) {
        throw std::runtime_error("Scan stage expects one output, or paired value/index outputs.");
    }

    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    auto allocateScanOutput = [&](size_t output_idx) -> Tensor {
        const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
        std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, output_idx, stageInputs);
        auto requested_it = effectiveRequestedOutputShapes.find(stageOutput.name);
        if (requested_it != effectiveRequestedOutputShapes.end() && !requested_it->second.empty()) {
            verifyRequestedOutputLayout(requested_it->second, output_dims);
            output_dims = requested_it->second;
        }

        if (const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims); preallocated.has_value()) {
            return preallocated.value();
        }
        TensorDescriptor outputDescriptor(stage.outputDType(output_idx), output_dims);
        return Tensor(inputTensor.getPlacement(), outputDescriptor);
    };

    std::vector<Tensor> outputTensors;
    outputTensors.reserve(stage.outputs.size());
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        outputTensors.push_back(allocateScanOutput(output_idx));
    }

    size_t index_output_idx = 0;
    std::optional<size_t> value_output_idx = std::nullopt;
    if (stage.outputs.size() == 2) {
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            const ExprNode& outputNode = stage.expr.nodes.at(stage.outputs[output_idx].local_node_idx);
            if (outputNode.scan_op == ScanOp::ArgMin || outputNode.scan_op == ScanOp::ArgMax) {
                index_output_idx = output_idx;
            } else {
                value_output_idx = output_idx;
            }
        }
        if (!value_output_idx.has_value()) {
            throw std::runtime_error("Paired scan stage is missing its value output.");
        }
    }

    std::optional<Tensor> segmentOffsets = std::nullopt;
    if (stage.scan->segmented_by_offsets) {
        segmentOffsets = runtimeInputTensor(stageInputs[1]);
    }
    std::optional<Tensor> valueOutput =
        value_output_idx.has_value() ? std::optional<Tensor>(outputTensors[*value_output_idx]) : std::nullopt;
    std::shared_ptr<StampedScan> stampedScan = std::make_shared<StampedScan>(
        stage.scan, inputTensor, outputTensors[index_output_idx], stream, segmentOffsets, valueOutput);

    const uint32_t producer_stage_idx = static_cast<uint32_t>(stampedStages.size());
    for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
        const CompiledStageOutput& stageOutput = stage.outputs[output_idx];
        values[stageOutput.value_id] = outputTensors[output_idx];
        producer_stage_by_value_id[stageOutput.value_id] = producer_stage_idx;
    }
    stampedStages.emplace_back(stampedScan, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledScan::stampStage(StageStampRequest& request) const {
    request.context.stampScanStage(request.stage,
                                   request.stage_inputs,
                                   request.dependency_stage_indices,
                                   request.stage_flops,
                                   request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampScanMinMaxBackwardStage(const CompiledExecutionStage& stage,
                                                               std::vector<RuntimeInputValue>& stageInputs,
                                                               std::vector<uint32_t>& dependency_stage_indices,
                                                               uint64_t stage_flops,
                                                               uint64_t logical_stage_bytes) {
    if (!stage.scan_minmax_backward) {
        throw std::runtime_error("Scan-min/max-backward stage missing compiled payload.");
    }
    const size_t expected_inputs = stage.scan_minmax_backward->segmented_by_offsets ? 3 : 2;
    if (stageInputs.size() != expected_inputs) {
        throw std::runtime_error("Scan-min/max-backward stage expects input, grad, and optional offsets inputs.");
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Scan-min/max-backward stage expects exactly one output.");
    }
    Tensor inputTensor = runtimeInputTensor(stageInputs[0]);
    Tensor gradOutputTensor = runtimeInputTensor(stageInputs[1]);
    std::optional<Tensor> offsetsTensor = std::nullopt;
    if (stage.scan_minmax_backward->segmented_by_offsets) {
        offsetsTensor = runtimeInputTensor(stageInputs[2]);
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    Tensor outputTensor;
    if (preallocated.has_value()) {
        outputTensor = preallocated.value();
    } else {
        TensorDescriptor outputDescriptor(stage.scan_minmax_backward->output_dtype, output_dims);
        outputTensor = Tensor(inputTensor.getPlacement(), outputDescriptor);
    }
    std::shared_ptr<StampedScanMinMaxBackward> stampedScanMinMaxBackward =
        equation.stampScanMinMaxBackward(stage.scan_minmax_backward, inputTensor, gradOutputTensor, offsetsTensor, outputTensor, stream);
    values[stageOutput.value_id] = outputTensor;
    producer_stage_by_value_id[stageOutput.value_id] = static_cast<uint32_t>(stampedStages.size());
    stampedStages.emplace_back(stampedScanMinMaxBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledScanMinMaxBackward::stampStage(StageStampRequest& request) const {
    request.context.stampScanMinMaxBackwardStage(request.stage,
                                                 request.stage_inputs,
                                                 request.dependency_stage_indices,
                                                 request.stage_flops,
                                                 request.logical_stage_bytes);
}

std::shared_ptr<StampedScanMinMaxBackward> FusedEquation::stampScanMinMaxBackward(
    const std::shared_ptr<CompiledScanMinMaxBackward>& compiledStage,
    Tensor& input,
    Tensor& grad_output,
    const std::optional<Tensor>& offsets,
    Tensor& output,
    const Stream& stream) const {
    if (!compiledStage) {
        throw std::runtime_error("stampScanMinMaxBackward requires non-null compiled stage.");
    }
    if (compiledStage->value_op != ScanOp::Min && compiledStage->value_op != ScanOp::Max) {
        throw std::runtime_error("stampScanMinMaxBackward supports only min/max scans.");
    }
    if (input.getDataType() != compiledStage->input_dtype) {
        throw std::runtime_error("Scan-min/max-backward input dtype does not match compiled dtype.");
    }
    if (grad_output.getDataType() != compiledStage->grad_output_dtype || output.getDataType() != compiledStage->output_dtype) {
        throw std::runtime_error("Scan-min/max-backward grad/output dtype does not match compiled dtype.");
    }
    if (grad_output.getDimensions() != input.getDimensions() || output.getDimensions() != input.getDimensions()) {
        throw std::runtime_error("Scan-min/max-backward grad/output dimensions must match input dimensions.");
    }
    if (input.getPlacement() != grad_output.getPlacement() || input.getPlacement() != output.getPlacement()) {
        throw std::runtime_error("Scan-min/max-backward tensors must be on the same placement.");
    }
    if (compiledStage->segmented_by_offsets != offsets.has_value()) {
        throw std::runtime_error("Scan-min/max-backward segmented-offset presence does not match compiled descriptor.");
    }
    if (offsets.has_value()) {
        if (!compiledStage->offset_dtype.has_value() || offsets->getDataType() != compiledStage->offset_dtype.value()) {
            throw std::runtime_error("Scan-min/max-backward offsets dtype does not match compiled descriptor.");
        }
        if (offsets->getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Scan-min/max-backward offsets placement must match input placement.");
        }
    }

    return std::make_shared<StampedScanMinMaxBackward>(compiledStage, input, grad_output, output, stream, offsets);
}

shared_ptr<CompiledScan> EquationCompiler::compileScan(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Scan stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isScanOp(node.op)) {
        throw std::runtime_error("Scan stage output node is not SCAN or SEGMENTED_SCAN.");
    }
    const bool segmented_by_offsets = node.op == ExprOp::SEGMENTED_SCAN;
    const uint64_t expected_inputs = segmented_by_offsets ? 2 : 1;
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("Scan stage has an unexpected number of inputs.");
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Scan node is missing its input.");
    }
    if (segmented_by_offsets && (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size())) {
        throw std::runtime_error("segmented_scan node is missing its offsets input.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Scan stage input must be a local INPUT node.");
    }

    if (!input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Scan input node missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Scan node missing resolved output_dtype.");
    }
    const DataType input_dtype = input_node.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    if (!SegmentedScan::isSupported(segmentedScanOpFor(node.scan_op), input_dtype, output_dtype)) {
        throw std::runtime_error("Expression scan from " + TensorDescriptor::getElementTypeName(input_dtype) + " to " +
                                 TensorDescriptor::getElementTypeName(output_dtype) +
                                 " is not supported: a scan writes its input's dtype, a float sum or product may "
                                 "write any float dtype, and an arg scan writes UINT32 indices.");
    }

    std::optional<DataType> offset_dtype = std::nullopt;
    if (segmented_by_offsets) {
        const ExprNode& offsets_node = expr.nodes[node.rhs];
        if (offsets_node.op != ExprOp::INPUT) {
            throw std::runtime_error("segmented_scan offsets must be a local INPUT node in the scan stage.");
        }
        if (!offsets_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error("segmented_scan offsets node missing resolved input_tensor_dtype.");
        }
        if (!SegmentedScan::isOffsetDataTypeSupported(offsets_node.input_tensor_dtype.value())) {
            throw std::runtime_error("Expression segmented_scan offsets must be UINT32 or UINT64.");
        }
        offset_dtype = offsets_node.input_tensor_dtype.value();
    }

    return make_shared<CompiledScan>(node.scan_op,
                                     node.scan_mode,
                                     node.scan_axis,
                                     node.scan_reverse,
                                     segmented_by_offsets,
                                     input_dtype,
                                     output_dtype,
                                     offset_dtype);
}

shared_ptr<CompiledScanMinMaxBackward> EquationCompiler::compileScanMinMaxBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("ScanMinMaxBackward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isScanMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("ScanMinMaxBackward stage output node is not a supported scan min/max backward op.");
    }

    const bool segmented = node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
    const uint32_t expected_inputs = segmented ? 3 : 2;
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("ScanMinMaxBackward stage has an unexpected number of inputs.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("ScanMinMaxBackward node is missing input or grad input.");
    }
    if (segmented && (node.aux == UINT32_MAX || node.aux >= expr.nodes.size())) {
        throw std::runtime_error("Segmented ScanMinMaxBackward node is missing offsets input.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& grad_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || grad_node.op != ExprOp::INPUT) {
        throw std::runtime_error("ScanMinMaxBackward stage input and grad nodes must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !grad_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("ScanMinMaxBackward local input nodes missing resolved dtypes.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("ScanMinMaxBackward node missing resolved output_dtype.");
    }

    const ScanOp value_op = (node.op == ExprOp::SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD) ? ScanOp::Min : ScanOp::Max;
    if (!ScanMinMaxBackward::isSupported(input_node.input_tensor_dtype.value(), grad_node.input_tensor_dtype.value(),
                                         node.output_dtype.value())) {
        throw std::runtime_error("ScanMinMaxBackward takes float x, dy and dx (FP32, FP16, BF16, FP8 E4M3 or E5M2), not " +
                                 TensorDescriptor::getElementTypeName(input_node.input_tensor_dtype.value()) + ", " +
                                 TensorDescriptor::getElementTypeName(grad_node.input_tensor_dtype.value()) + " and " +
                                 TensorDescriptor::getElementTypeName(node.output_dtype.value()) + ".");
    }

    std::optional<DataType> offset_dtype = std::nullopt;
    if (segmented) {
        const ExprNode& offsets_node = expr.nodes[node.aux];
        if (offsets_node.op != ExprOp::INPUT || !offsets_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error("Segmented ScanMinMaxBackward offsets must be a local INPUT node with a resolved dtype.");
        }
        if (!SegmentedScan::isOffsetDataTypeSupported(offsets_node.input_tensor_dtype.value())) {
            throw std::runtime_error("Segmented ScanMinMaxBackward offsets must be UINT32 or UINT64.");
        }
        offset_dtype = offsets_node.input_tensor_dtype.value();
    }

    return make_shared<CompiledScanMinMaxBackward>(value_op,
                                                   node.scan_mode,
                                                   node.scan_axis,
                                                   node.scan_reverse,
                                                   segmented,
                                                   input_node.input_tensor_dtype.value(),
                                                   grad_node.input_tensor_dtype.value(),
                                                   node.output_dtype.value(),
                                                   offset_dtype);
}

}  // namespace ThorImplementation

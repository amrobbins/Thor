#include "Utilities/Expression/InPlaceRopeStage.h"

#include <stdexcept>

#include "Utilities/Expression/FusedEquationInternal.h"

namespace ThorImplementation {

DataType CompiledInPlaceRope::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    return outputDType(output_idx);
}

uint64_t CompiledInPlaceRope::stageFlops(const CompiledExecutionStage& stage,
                                         const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    // RoPE FLOPs are intentionally approximate and are not part of the attention benchmark TFLOP estimate.
    return stage_input_dims.empty() ? 0 : checkedMulU64(numelFromDims(stage_input_dims[0]), 8, "computeInPlaceRopeStageFlops");
}

std::vector<uint64_t> CompiledInPlaceRope::stageOutputDims(const CompiledExecutionStage& stage,
                                                           size_t output_idx,
                                                           const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    if (output_idx >= tensors.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput in-place RoPE output index out of range.");
    }
    return tensors[output_idx].logical_dims;
}

void CompiledInPlaceRope::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.outputs.size() != tensors.size()) {
        throw std::runtime_error("In-place RoPE stage output count mismatch.");
    }
}

void FusedEquation::StampContext::stampInPlaceRopeStage(const CompiledExecutionStage& stage,
                                                        std::vector<RuntimeInputValue>& stageInputs,
                                                        std::vector<uint32_t>& dependency_stage_indices,
                                                        uint64_t stage_flops,
                                                        uint64_t logical_stage_bytes) {
    if (!stage.in_place_rope) {
        throw std::runtime_error("In-place RoPE stage missing compiled payload.");
    }
    if (stageInputs.size() != stage.in_place_rope->tensors.size() || stage.outputs.size() != stage.in_place_rope->tensors.size()) {
        throw std::runtime_error("In-place RoPE stage input/output count mismatch.");
    }

    std::vector<Tensor> ropeTensors;
    ropeTensors.reserve(stageInputs.size());
    for (size_t i = 0; i < stageInputs.size(); ++i) {
        Tensor tensor = runtimeInputTensor(stageInputs[i]);
        if (tensor.getDimensions() != stage.in_place_rope->tensors[i].logical_dims) {
            tensor.reshape(stage.in_place_rope->tensors[i].logical_dims);
        }
        if (tensor.getDataType() != stage.in_place_rope->tensors[i].dtype) {
            throw std::runtime_error("In-place RoPE tensor dtype mismatch.");
        }
        ropeTensors.push_back(tensor);
    }

    auto stampedRope = std::make_shared<StampedInPlaceRope>(stage.in_place_rope, ropeTensors, stream);
    const uint32_t rope_stage_idx = static_cast<uint32_t>(stampedStages.size());
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        values[stage.outputs[i].value_id] = stampedRope->outputTensor(i);
        producer_stage_by_value_id[stage.outputs[i].value_id] = rope_stage_idx;
    }
    stampedStages.emplace_back(stampedRope, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

}  // namespace ThorImplementation

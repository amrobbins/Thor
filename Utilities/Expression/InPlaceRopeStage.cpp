#include "Utilities/Expression/InPlaceRopeStage.h"

#include <stdexcept>

#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquationInternal.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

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

void CompiledInPlaceRope::stampStage(StageStampRequest& request) const {
    request.context.stampInPlaceRopeStage(request.stage,
                                          request.stage_inputs,
                                          request.dependency_stage_indices,
                                          request.stage_flops,
                                          request.logical_stage_bytes);
}

std::shared_ptr<CompiledInPlaceRope> EquationCompiler::compileInPlaceRope(const PhysicalExpression& expr,
                                                                          const std::vector<CompiledStageOutput>& outputs) {
    if (outputs.empty()) {
        throw std::runtime_error("In-place RoPE stage requires at least one output.");
    }
    auto compiled = std::make_shared<CompiledInPlaceRope>();
    compiled->tensors.reserve(outputs.size());

    for (const CompiledStageOutput& output : outputs) {
        if (output.local_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("In-place RoPE output node index out of range.");
        }
        const ExprNode& rope = expr.nodes.at(output.local_node_idx);
        if (rope.op != ExprOp::ROPE || rope.lhs == UINT32_MAX || rope.lhs >= expr.nodes.size()) {
            throw std::runtime_error("In-place RoPE stage output must be a ROPE node.");
        }
        const ExprNode& reshape = expr.nodes.at(rope.lhs);
        if (reshape.op != ExprOp::RESHAPE || reshape.lhs == UINT32_MAX || reshape.lhs >= expr.nodes.size()) {
            throw std::runtime_error("In-place RoPE stage expects ROPE(RESHAPE(INPUT)).");
        }
        const ExprNode& input = expr.nodes.at(reshape.lhs);
        if (input.op != ExprOp::INPUT || input.input_slot == UINT32_MAX) {
            throw std::runtime_error("In-place RoPE stage reshape source must be an INPUT node.");
        }
        if (!input.input_tensor_dtype.has_value() || !rope.output_dtype.has_value()) {
            throw std::runtime_error("In-place RoPE stage nodes must have resolved dtypes.");
        }
        if (input.input_tensor_dtype.value() != rope.output_dtype.value()) {
            throw std::runtime_error("In-place RoPE requires input and output dtype to match.");
        }
        RotaryPositionEmbeddingOptions options;
        options.sequence_axis = rope.rope_sequence_axis;
        options.head_dim_axis = rope.rope_head_dim_axis;
        options.rotary_dim = rope.rope_rotary_dim;
        options.base = rope.rope_base;
        options.position_offset = rope.rope_position_offset;
        options.interleaved = rope.rope_interleaved;
        options.inverse = rope.rope_inverse;
        options.scaling_kind = rope.rope_scaling_kind;
        options.scaling_factor = rope.rope_scaling_factor;
        options.original_max_position_embeddings = rope.rope_original_max_position_embeddings;
        options.attention_factor = rope.rope_attention_factor;
        options.yarn_beta_fast = rope.rope_yarn_beta_fast;
        options.yarn_beta_slow = rope.rope_yarn_beta_slow;
        options.llama3_low_freq_factor = rope.rope_llama3_low_freq_factor;
        options.llama3_high_freq_factor = rope.rope_llama3_high_freq_factor;
        options.long_rope_short_factors = rope.rope_long_rope_short_factors;
        options.long_rope_long_factors = rope.rope_long_rope_long_factors;
        options.output_dtype = rope.output_dtype;
        options.compute_dtype = rope.compute_dtype;
        compiled->tensors.push_back(CompiledInPlaceRopeTensor{
            .input_slot = input.input_slot,
            .logical_dims = reshape.reshape_dims,
            .options = options,
            .dtype = rope.output_dtype.value(),
        });
    }
    return compiled;
}

}  // namespace ThorImplementation

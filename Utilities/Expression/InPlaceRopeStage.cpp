#include "Utilities/Expression/InPlaceRopeStage.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/RopeFrequencies.h"
#include "Utilities/Expression/StageIoDiagnostic.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

StageIoDiagnostic StampedInPlaceRope::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = "in place";
    for (size_t t = 0; t < tensors.size(); ++t) {
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("tensor", tensors[t]));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("turns", turns_tables[t]));
        diagnostic.writes.push_back(detail::stageTensorDiagnostic("tensor", tensors[t]));
    }
    return diagnostic;
}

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

    // Each tensor's turns table goes to its GPU once, here; the small copy finishes before its host source goes.
    std::vector<Tensor> turnsTables;
    turnsTables.reserve(ropeTensors.size());
    Stream copy_stream = stream;
    for (size_t i = 0; i < ropeTensors.size(); ++i) {
        const std::vector<float>& turns = stage.in_place_rope->tensors[i].turns;
        const TensorDescriptor descriptor(DataType::FP32, {turns.size() / 2, 2});
        Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), descriptor);
        std::copy(turns.begin(), turns.end(), host.getMemPtr<float>());
        Tensor device(ropeTensors[i].getPlacement(), descriptor);
        device.copyFromAsync(host, copy_stream);
        turnsTables.push_back(device);
    }
    copy_stream.synchronize();

    auto stampedRope = std::make_shared<StampedInPlaceRope>(stage.in_place_rope, ropeTensors, std::move(turnsTables), stream);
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

bool inPlaceRopeSupports(const RopeAttributes& rope, const std::vector<uint64_t>& logical_dims) {
    constexpr uint64_t kU32Max = std::numeric_limits<uint32_t>::max();
    if (logical_dims.size() != 4 || rope.sequence_axis != 1 || rope.head_dim_axis != 3) {
        return false;
    }
    for (const uint64_t dim : logical_dims) {
        if (dim > kU32Max) {
            return false;
        }
    }
    const uint64_t head_dim = logical_dims[3];
    const uint64_t rotary_dim = rope.rotary_dim == 0 ? head_dim : rope.rotary_dim;
    if (rotary_dim == 0 || rotary_dim % 2 != 0 || rotary_dim > head_dim) {
        return false;
    }
    // B*S*H*(rotary/2) <= 2^32 - 1, built up so no product overflows 64 bits.
    uint64_t pairs = rotary_dim / 2;
    for (size_t axis = 0; axis < 3; ++axis) {
        if (logical_dims[axis] != 0 && pairs > kU32Max / logical_dims[axis]) {
            return false;
        }
        pairs *= logical_dims[axis];
    }
    if (rope.position_offset < std::numeric_limits<int32_t>::min() || rope.position_offset > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    if (rope.scaling_kind == RotaryScalingKind::LongRope &&
        (rope.long_rope_short_factors.size() < rotary_dim / 2 || rope.long_rope_long_factors.size() < rotary_dim / 2)) {
        return false;
    }
    return true;
}

std::vector<float> inPlaceRopeTurnsTable(const RopeAttributes& rope, const std::vector<uint64_t>& logical_dims) {
    if (!inPlaceRopeSupports(rope, logical_dims)) {
        throw std::runtime_error("In-place RoPE stage got a RoPE it does not support (dense BSHD, even rotary_dim <= head_dim).");
    }
    const uint64_t sequence_length = logical_dims[rope.sequence_axis];
    const uint64_t rotary_dim = rope.rotary_dim == 0 ? logical_dims[rope.head_dim_axis] : rope.rotary_dim;
    RopeAttributes resolved = rope;
    bool long_factors = false;
    if (rope.scaling_kind == RotaryScalingKind::DynamicNTK) {
        resolved = ropeWithDynamicNtkResolved(rope, rotary_dim, sequence_length);
    } else if (rope.scaling_kind == RotaryScalingKind::LongRope) {
        const double effective_length =
            std::max(static_cast<double>(sequence_length) + static_cast<double>(std::max<int64_t>(0, rope.position_offset)), 1.0);
        long_factors = effective_length > static_cast<double>(rope.original_max_position_embeddings);
    }
    std::vector<float> turns;
    turns.reserve(rotary_dim);
    for (const auto& [hi, lo] : ropeTurnsPerPosition(resolved, rotary_dim, long_factors)) {
        turns.push_back(hi);
        turns.push_back(lo);
    }
    return turns;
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
        if (!compiled->tensors.empty() && !(compiled->tensors.front().rope == *rope.rope)) {
            throw std::runtime_error("In-place RoPE stage tensors must share one set of RoPE attributes.");
        }
        compiled->tensors.push_back(CompiledInPlaceRopeTensor{
            .input_slot = input.input_slot,
            .logical_dims = reshape.reshape_dims,
            .rope = *rope.rope,
            .dtype = rope.output_dtype.value(),
            .turns = inPlaceRopeTurnsTable(*rope.rope, reshape.reshape_dims),
        });
    }
    return compiled;
}

}  // namespace ThorImplementation

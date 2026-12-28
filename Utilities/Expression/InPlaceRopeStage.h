#pragma once

// The in-place RoPE stage family: its compiled payload and its stamped stage. The kernel is InPlaceRopeKernel.{h,cu};
// compiling (EquationCompiler::compileInPlaceRope), the stamp function and the payload's answers are
// InPlaceRopeStage.cpp.

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/InPlaceRopeKernel.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

// Whether the in-place RoPE kernel can rotate a tensor of these logical dims with this RoPE: dense BSHD (sequence
// axis 1, head-dim axis 3), an even rotary_dim within head_dim, a pair count and dims within 32 bits, a position
// offset within 32 bits, and for LongRoPE factor lists covering every pair. The planner asks before choosing the
// in-place stage, so the kernel's own checks never refuse a planned stage.
[[nodiscard]] bool inPlaceRopeSupports(const RopeAttributes& rope, const std::vector<uint64_t>& logical_dims);

// The turns table the in-place stage rotates a tensor of these logical dims with, {hi, lo} interleaved per pair: the
// scaling resolved for the tensor's sequence length exactly as the emitted pair kernel resolves it (emitRopeSinCos
// with a static sequence length; LongRoPE's long factors past original_max_position_embeddings), so both rotate by
// the same angles. Requires inPlaceRopeSupports.
[[nodiscard]] std::vector<float> inPlaceRopeTurnsTable(const RopeAttributes& rope, const std::vector<uint64_t>& logical_dims);

struct CompiledInPlaceRopeTensor {
    uint32_t input_slot = UINT32_MAX;
    std::vector<uint64_t> logical_dims;
    // The ROPE node's attributes as resolved when it was built (attention_factor included: YaRN and LongRoPE derive it
    // when it is not given), not the user's RotaryPositionEmbeddingOptions.
    RopeAttributes rope;
    DataType dtype = DataType::FP32;
    // Turns per position of each rotation pair, {hi, lo} interleaved (RopeFrequencies.h), with the scaling resolved
    // for this tensor's sequence length: the same angles the emitted RoPE uses.
    std::vector<float> turns;
};

struct CompiledInPlaceRope : public CompiledStagePayload {
    std::vector<CompiledInPlaceRopeTensor> tensors;

    [[nodiscard]] DataType outputDType(size_t output_idx) const {
        if (output_idx >= tensors.size()) {
            throw std::runtime_error("CompiledInPlaceRope output index out of range.");
        }
        return tensors[output_idx].dtype;
    }

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
};

class StampedInPlaceRope final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::InPlaceRope;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    // turns_tables[i]: tensors[i]'s turns table on its GPU (FP32 [rotary_dim / 2, 2]), uploaded once while stamping.
    StampedInPlaceRope(std::shared_ptr<CompiledInPlaceRope> compiled,
                       std::vector<Tensor> tensors,
                       std::vector<Tensor> turns_tables,
                       const Stream& stream)
        : compiled(std::move(compiled)), tensors(std::move(tensors)), turns_tables(std::move(turns_tables)), stream(stream) {
        if (!this->compiled) {
            throw std::runtime_error("StampedInPlaceRope requires a compiled plan.");
        }
        if (this->compiled->tensors.size() != this->tensors.size() || this->turns_tables.size() != this->tensors.size()) {
            throw std::runtime_error("StampedInPlaceRope tensor count mismatch.");
        }
    }

    [[nodiscard]] uint32_t gpuNum() const override {
        if (tensors.empty()) {
            throw std::runtime_error("StampedInPlaceRope has no tensors.");
        }
        return static_cast<uint32_t>(tensors.front().getPlacement().getDeviceNum());
    }

    [[nodiscard]] const Tensor& outputTensor(size_t idx) const {
        if (idx >= tensors.size()) {
            throw std::runtime_error("StampedInPlaceRope output index out of range.");
        }
        return tensors[idx];
    }

    void runOn(Stream& run_stream) const override {
        // compileInPlaceRope requires every tensor of the stage to share one set of attributes.
        std::vector<Tensor> mutable_tensors = tensors;
        runGroupedInPlaceRotaryPositionEmbedding(mutable_tensors, compiled->tensors.front().rope, turns_tables, run_stream);
    }
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

   private:
    std::shared_ptr<CompiledInPlaceRope> compiled;
    std::vector<Tensor> tensors;
    std::vector<Tensor> turns_tables;
    Stream stream;
};

}  // namespace ThorImplementation

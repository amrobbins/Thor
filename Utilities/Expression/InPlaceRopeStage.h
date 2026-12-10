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

struct CompiledInPlaceRopeTensor {
    uint32_t input_slot = UINT32_MAX;
    std::vector<uint64_t> logical_dims;
    RotaryPositionEmbeddingOptions options;
    DataType dtype = DataType::FP32;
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

    StampedInPlaceRope(std::shared_ptr<CompiledInPlaceRope> compiled, std::vector<Tensor> tensors, const Stream& stream)
        : compiled(std::move(compiled)), tensors(std::move(tensors)), stream(stream) {
        if (!this->compiled) {
            throw std::runtime_error("StampedInPlaceRope requires a compiled plan.");
        }
        if (this->compiled->tensors.size() != this->tensors.size()) {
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
        std::vector<RotaryPositionEmbeddingOptions> options;
        options.reserve(compiled->tensors.size());
        for (const CompiledInPlaceRopeTensor& tensor : compiled->tensors) {
            options.push_back(tensor.options);
        }
        std::vector<Tensor> mutable_tensors = tensors;
        runGroupedInPlaceRotaryPositionEmbedding(mutable_tensors, options, run_stream);
    }

   private:
    std::shared_ptr<CompiledInPlaceRope> compiled;
    std::vector<Tensor> tensors;
    Stream stream;
};

}  // namespace ThorImplementation

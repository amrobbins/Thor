#pragma once

// The embedding lookup stage family: its compiled payload and its stamped stage. The kernels are
// Utilities/TensorOperations/Embedding/EmbeddingKernels.{h,cu}; compiling (EquationCompiler::compileEmbeddingLookup,
// with its fused epilogue), the stamped stage's definitions, the stamp function and the payload's answers are
// EmbeddingLookupStage.cpp.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingKernels.h"

namespace ThorImplementation {

struct CompiledEmbeddingLookup : public CompiledStagePayload {
    bool has_padding_index = false;
    uint64_t padding_index = 0;
    DataType index_dtype = DataType::UINT32;
    DataType weights_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    std::string debug_name = "thor_expr_embedding_lookup";
    EmbeddingForwardEpilogue epilogue;
    // The stage's expression (the lookup and its epilogue), for its output dims: the lookup broadcast with the
    // epilogue's inputs (stageOutputDims).
    PhysicalExpression stage_expr;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
};

class StampedEmbeddingLookup final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::EmbeddingLookup;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] EmbeddingForwardLaunchReport launchReport() const { return describePreparedEmbeddingForward(*prepared_forward); }

    StampedEmbeddingLookup(std::shared_ptr<CompiledEmbeddingLookup> compiled,
                           const Tensor& indices,
                           const Tensor& weights,
                           const Tensor& output,
                           const Stream& stream,
                           std::vector<Tensor> epilogue_inputs = {});

   private:
    const std::shared_ptr<CompiledEmbeddingLookup> compiled_embedding_lookup;
    const Tensor indices;
    const Tensor weights;
    mutable Tensor output;
    Stream stream;
    std::vector<Tensor> epilogue_inputs;
    std::shared_ptr<PreparedEmbeddingForward> prepared_forward;
};

}  // namespace ThorImplementation

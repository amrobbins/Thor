#pragma once

// The Fp8BlockStore stage: one quantized tensor's routes (FP8_BLOCKS_ALONG_* and FP8_BLOCK_SCALES_ALONG_*, which the
// planner's lowering makes from FP8_QUANTIZE_BLOCKS, Fp8BlockLowering.h), written by one launch of the block store
// (Fp8BlockStore.h). Compiling (EquationCompiler::compileFp8BlockStore), the stamped stage, the stamp function and the
// payload's answers are Fp8BlockStoreStage.cpp.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ExprOp.h"
#include "Utilities/Expression/Fp8BlockStore.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

// Stage inputs: the matrix quantized (0), [rows, columns], FP32, FP16 or BF16; or, where the store computes the matrix
// itself (fuseFp8BlockStoreProducers: a pointwise producer taken in), that producer's inputs, each the matrix's
// [rows, columns] or a row of it ([columns] or [1, columns]). Outputs: the routes the stage was merged from, in
// route_ops' order (a copy along an axis always comes with its scales), and, where another stage reads the computed
// matrix, the matrix itself (values_output).
struct CompiledFp8BlockStore : public CompiledStagePayload {
    std::vector<DataType> input_dtypes;
    std::optional<DataType> along_rows;     // the copy along rows: FP8_E4M3 or FP8_E5M2, where the stage stores it
    std::optional<DataType> along_columns;  // the copy down the columns, the same
    // Stage output i is route_ops[i]; the matrix itself (values_output) is ExprOp::FP8_QUANTIZE_BLOCKS there.
    std::vector<ExprOp> route_ops;
    std::optional<size_t> values_output;
    std::optional<DataType> values_dtype;
    // The producer the store computes, as epilogue text over FP32 values: input k is written {ink}, placed at stamp
    // as the kernel's {acc}, a channel operand {eN} or a value operand {vN} by its dims. Empty statements and a result
    // of {in0}: the matrix is input 0 as it is.
    std::vector<std::string> producer_statements;
    std::string producer_result = "{in0}";

    bool operator==(const CompiledFp8BlockStore& other) const = default;

    [[nodiscard]] bool computesItsMatrix() const { return producer_result != "{in0}" || !producer_statements.empty() || input_dtypes.size() != 1; }
    // The matrix's [rows, columns] for these input dims (throws where an input is not the matrix or a row of it).
    [[nodiscard]] std::vector<uint64_t> matrixDims(const std::vector<std::vector<uint64_t>>& input_dims) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
};

class StampedFp8BlockStore final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Fp8BlockStore;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return input.getPlacement().getDeviceNum(); }

    // inputs[k] is the stage's input k; outputs[i] its output i (compiled->route_ops[i]).
    StampedFp8BlockStore(std::shared_ptr<CompiledFp8BlockStore> compiled,
                         std::vector<Tensor> inputs,
                         std::vector<Tensor> outputs,
                         const Stream& stream);

   private:
    const std::shared_ptr<CompiledFp8BlockStore> compiled_fp8_block_store;
    const std::vector<Tensor> inputs;
    Tensor input;  // the kernel's z: the matrix, or the producer's input that is the matrix's [rows, columns]
    std::vector<Tensor> channel_operands;
    std::vector<Tensor> value_operands;
    mutable std::vector<Tensor> outputs;
    std::shared_ptr<const Fp8BlockStoreKernel> kernel;
    Fp8BlockStoreKernel::Outputs kernel_outputs;
    uint64_t rows = 0;
    Stream stream;
};

}  // namespace ThorImplementation

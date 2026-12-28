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

#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ExprOp.h"
#include "Utilities/Expression/Fp8BlockStore.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

// Stage inputs: the value quantized (0), [..., columns], FP32, FP16 or BF16, as its matrix (fp8BlockMatrixDimensions:
// its leading dimensions together by its last); or, where the store computes the value itself
// (fuseFp8BlockStoreProducers: a pointwise producer taken in), that producer's inputs, each of the value's dims or a
// row of it ([columns], or ones and then the columns). An input of the value's dims may be rows of a wider tensor at a
// pitch (a GLU's halves of its input), read where it is. Outputs: the routes the stage was merged from, in route_ops'
// order (a copy along an axis always comes with its scales), of the matrix, and, where another stage reads the computed
// value, the value itself in its own dims (values_output).
//
// A producer in column windows (fp8BlockStoreWindowsOf: a GLU's gradient, the sum of its halves' scatters): every input
// is of the windows' width ([..., width], or rows of a wider tensor at a pitch), and the value's columns are the
// scatters' (window_value_columns).
//
// A packed-row GEMM's copies (packed(): the routes carry the GEMM's row partition, Fp8BlockLowering.h): the matrix as it
// is (0), [capacity rows, columns], then the partition's offsets (1, a host-extent carrier). Each run stores the copies
// over the rows of the bucket the GEMM selects for the active rows (makeRaggedMatmulCapacityBuckets), after the rows
// between the active ones and the bucket's are zeroed (SanitizePackedTail): a copy down the columns is the GEMM's K, and
// its scales are laid out by the bucket's rows, as the GEMM reads them; nothing past the bucket is read.
//
// A tensor-scaled FP16 copy (tensorScaledFp16(): the routes' element type is FP16, Fp16TensorRoutes.h): the matrix as it
// is (0), and two outputs, the copy (FP16, the matrix's dims) and its scale (UINT32, Fp16TensorScale::kScaleElements),
// written by the FP16 tensor store (StampedFp16TensorStore), which computes nothing in front of the matrix, reads no
// packed rows and joins no other kernel.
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
    // A producer in windows: each window's epilogue over {ink} (producer_statements and producer_result unused).
    std::vector<Fp8BlockStore::Window> windows;
    uint64_t window_value_columns = 0;
    // A packed-row GEMM's copies: the partition's batch and row capacity (both 0 otherwise). Its offsets are the stage's
    // last input, after the value inputs (input_dtypes).
    uint64_t packed_batch_size = 0;
    uint64_t packed_row_capacity = 0;

    bool operator==(const CompiledFp8BlockStore& other) const = default;

    [[nodiscard]] bool packed() const { return packed_row_capacity != 0; }
    [[nodiscard]] bool tensorScaledFp16() const { return along_rows == DataType::FP16; }
    // The dims of the value inputs alone (input_dtypes'): without a packed store's offsets.
    [[nodiscard]] std::vector<std::vector<uint64_t>> valueInputDims(const std::vector<std::vector<uint64_t>>& stage_input_dims) const;
    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return packed() ? RaggedPartitionRequirement::HOST_EXTENT : RaggedPartitionRequirement::NONE;
    }

    [[nodiscard]] bool computesItsMatrix() const {
        return !windows.empty() || producer_result != "{in0}" || !producer_statements.empty() || input_dtypes.size() != 1;
    }
    // The value's dims for these input dims, and its matrix's [rows, columns] (throws where an input is not the value
    // or a row of it).
    [[nodiscard]] std::vector<uint64_t> valueDims(const std::vector<std::vector<uint64_t>>& input_dims) const;
    [[nodiscard]] std::vector<uint64_t> matrixDims(const std::vector<std::vector<uint64_t>>& input_dims) const;
    [[nodiscard]] bool stageInputTakesStridedSpan(const CompiledExecutionStage& stage, size_t input_idx, const StridedSpan& span) const override;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    // Opts in (StageFusion.h): the store is a loop of its own that a pointwise JIT kernel making its matrix (z) joins, across
    // layers, at z's load (Fp8BlockStore::fusableSource). No windows: its inputs are whole tensors.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
};

// A column window of a value: the scatter node `scatter` (STRIDED_VIEW_BACKWARD) puts its operand's [..., width] into
// columns [begin, begin + width) of the value [..., columns].
struct Fp8BlockStoreWindowOf {
    uint32_t scatter = UINT32_MAX;
    uint64_t begin = 0;
    uint64_t width = 0;
    uint64_t columns = 0;
};

// The windows of a value the FP8 block store computes in column windows (Fp8BlockStoreSource.h, Spec::windows): `root`
// is a STRIDED_VIEW_BACKWARD, or a sum (ADD) of them, each scattering a pointwise value of the stage's inputs into a
// column window of one value of rank 2 or more (its strides the value's own, its offset the window's first column), the
// windows of one width, apart, each on 32 columns. Sorted by column. Empty where root is not such a sum.
[[nodiscard]] std::vector<Fp8BlockStoreWindowOf> fp8BlockStoreWindowsOf(const PhysicalExpression& expr, uint32_t root);

class StampedFp8BlockStore final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Fp8BlockStore;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return input.getPlacement().getDeviceNum(); }

    // inputs[k] is the stage's value input k (a whole tensor, or rows at a pitch); outputs[i] its output i
    // (compiled->route_ops[i]). A packed store's row partition offsets (a host-extent carrier) come apart.
    StampedFp8BlockStore(std::shared_ptr<CompiledFp8BlockStore> compiled,
                         std::vector<StridedSpan> inputs,
                         std::vector<Tensor> outputs,
                         const Stream& stream,
                         std::optional<Tensor> row_partition_offsets = std::nullopt);

    // The rows a run stores: a packed store's bucket for the active rows, the matrix's rows otherwise.
    [[nodiscard]] uint64_t rowsOfRun() const;

   private:
    const std::shared_ptr<CompiledFp8BlockStore> compiled_fp8_block_store;
    const std::vector<StridedSpan> inputs;
    StridedSpan input;  // the kernel's z: the value, or the producer's input of the value's dims
    std::vector<StridedSpan> channel_operands;
    std::vector<StridedSpan> value_operands;
    mutable std::vector<Tensor> outputs;
    std::shared_ptr<const Fp8BlockStoreKernel> kernel;
    Fp8BlockStoreKernel::Outputs kernel_outputs;
    uint64_t rows = 0;
    Stream stream;
    std::optional<Tensor> row_partition_offsets;
    std::vector<uint64_t> capacity_buckets;
};

}  // namespace ThorImplementation

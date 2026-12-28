#pragma once

// The normalization stage family: RMSNorm and LayerNorm, forward and backward, with their compiled payloads, the
// runtime forward state a training forward keeps for its backward, and the stamped stages. Both run on Thor's kernels,
// the forward (NormForwardKernel, LayerNormForward.{h,cpp}) and the backward
// (PackedLayerNormBackwardKernel.{h,cu}; RMSNorm through launchPackedNormBackward), dense on every row and packed on
// the active rows only; compiling (EquationCompiler::compileRmsNorm, compileLayerNorm,
// compileRmsNormBackward, compileLayerNormBackward), the stamped stages' definitions, the stamp functions and the
// payloads' answers are NormStage.cpp.

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

// A norm stage that writes its rows as the FP8 operand along rows of the GEMM that reads them (ExecutionPlanner joins
// an FP8 block store of a norm's rows into the norm: NormForwardFp8RowsKernel): which of its outputs is which. The rows
// themselves are an output only where something else reads them.
struct NormFp8Rows {
    DataType fp8 = DataType::FP8_E4M3;
    std::optional<size_t> values_output;
    size_t copy_output = 0;
    size_t scales_output = 0;

    [[nodiscard]] size_t outputs() const { return values_output.has_value() ? 3 : 2; }
};
// Its tensors, as stamped; `values` uninitialized where the rows are not written.
struct NormFp8RowsTensors {
    Tensor copy;
    Tensor scales;
};

struct CompiledRmsNorm : public CompiledStagePayload {
    uint64_t normalized_feature_count = 0;
    // Non-zero for packed ragged values. The flattened outer dimension may
    // contain multiple RMSNorm samples per packed row; a run covers the active
    // packed rows the row partition reports.
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP16;
    DataType compute_dtype = DataType::FP32;
    std::string debug_name = "thor_expr_rms_norm";
    std::optional<NormFp8Rows> fp8_rows;  // the rows as an FP8 copy along rows (NormFp8Rows)

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // The stamped tensors against the compiled shapes and dtypes.
    void checkTensors(const Tensor& input, const Tensor& scale, const Tensor& output) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    // The dense forward: its one kernel, with the inverse RMS it writes where the stage keeps it for a backward.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
};

struct CompiledRmsNormBackward : public CompiledStagePayload {
    uint64_t normalized_feature_count = 0;
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType dy_dtype = DataType::FP16;
    DataType dx_dtype = DataType::FP16;
    DataType dscale_dtype = DataType::FP32;
    DataType compute_dtype = DataType::FP32;
    // Logical output routes authored for this backward operation. The kernel
    // physically materializes both gradients, but logical-work accounting must
    // charge only the requested model results.
    bool produces_dx = false;
    bool produces_dscale = false;
    std::string debug_name = "thor_expr_rms_norm_backward";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // The stamped tensors against the compiled shapes and dtypes.
    void checkTensors(const Tensor& input, const Tensor& scale, const Tensor& dy, const Tensor& dx, const Tensor& dscale) const;
    [[nodiscard]] DataType outputDTypeFor(ExprOp op) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
    // As CompiledLayerNormBackward's.
    [[nodiscard]] std::optional<size_t> onlyFusedOutput(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] bool restFinishesFused() const noexcept override { return true; }
};

struct CompiledLayerNorm : public CompiledStagePayload {
    uint64_t normalized_feature_count = 0;
    // Non-zero for packed ragged values. Runtime execution selects the same
    // finite row-capacity bucket family used by packed RMSNorm.
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType bias_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP16;
    DataType compute_dtype = DataType::FP32;
    std::string debug_name = "thor_expr_layer_norm";
    std::optional<NormFp8Rows> fp8_rows;  // as CompiledRmsNorm's

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // Throws unless the tensors are what the stage was compiled for and Thor's kernels take (rank-2 [outer, hidden]).
    void checkTensors(const Tensor& input, const Tensor& scale, const Tensor& bias, const Tensor& output) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    // The dense forward: its one kernel, with the statistics it writes where the stage keeps them for a backward.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
};

// Immutable expression contract for one LayerNorm backward pass. Three output routes share one launch of Thor's backward
// kernel; absent logical results do not imply absent physical scratch outputs, which the kernel always writes.
struct CompiledLayerNormBackward : public CompiledStagePayload {
    uint64_t normalized_feature_count = 0;
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType dy_dtype = DataType::FP16;
    DataType dx_dtype = DataType::FP16;
    DataType dscale_dtype = DataType::FP32;
    DataType dbias_dtype = DataType::FP32;
    DataType compute_dtype = DataType::FP32;
    bool produces_dx = false;
    bool produces_dscale = false;
    bool produces_dbias = false;
    std::string debug_name = "thor_expr_layer_norm_backward";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    [[nodiscard]] DataType outputDTypeFor(ExprOp op) const;
    // Throws unless the tensors are what the stage was compiled for and Thor's kernels take (x, dY, dX of one dtype).
    void checkTensors(const Tensor& input,
                      const Tensor& scale,
                      const Tensor& dy,
                      const Tensor& dx,
                      const Tensor& dscale,
                      const Tensor& dbias) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
    // A fused kernel writes dX, and partial rows of dScale and dBias, which the stage then makes of them. (Its kernels are
    // StampedLayerNormBackward::stageFusion's.)
    [[nodiscard]] std::optional<size_t> onlyFusedOutput(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] bool restFinishesFused() const noexcept override { return true; }
};

// A packed-row norm's finite family of physical row extents (the ragged matmul capacity buckets) and the active count a
// run takes from the row partition. The norms' stamped stages read its active rows; a dense norm leaves it empty
// (packed() is false).
class PackedRowNormBuckets {
   public:
    PackedRowNormBuckets() = default;
    // what names the stage in errors. Requires the row partition bound and the input [outer, hidden] with outer a
    // whole, non-zero number of samples per packed row.
    PackedRowNormBuckets(const char* what,
                         uint64_t packed_row_capacity,
                         uint64_t ragged_batch_size,
                         const Tensor& input,
                         const std::optional<Tensor>& row_partition_offsets);

    [[nodiscard]] bool packed() const noexcept { return packed_row_capacity != 0; }
    [[nodiscard]] uint64_t outerPerPackedRow() const noexcept { return outer_per_packed_row; }
    // Each bucket's outer extent: the plans to prepare.
    [[nodiscard]] std::vector<uint64_t> outerExtents() const;

    struct Selection {
        uint64_t active_rows = 0;
        // The smallest bucket holding the active rows (the smallest bucket when none are active).
        uint64_t selected_rows = 0;
        uint64_t selected_outer = 0;
    };
    // From the row partition's host active count.
    [[nodiscard]] Selection select() const;

   private:
    const char* what = "";
    uint64_t packed_row_capacity = 0;
    uint64_t ragged_batch_size = 0;
    uint64_t outer_per_packed_row = 0;
    std::vector<uint64_t> capacity_rows;
    std::optional<Tensor> row_partition_offsets;
};

struct RmsNormForwardState {
    Tensor inv_variance;
    bool retain_for_backward = false;
    bool has_valid_state = false;
    uint64_t packed_active_rows = 0;
    uint64_t packed_selected_rows = 0;
};

// Runtime-only statistics produced by the matching stamped training forward.
// This is never encoded in the saved model/expression. A backward stamp may
// share this state only after verifying the matching forward connection.
struct LayerNormForwardState {
    Tensor mean;
    Tensor inv_variance;
    bool retain_for_backward = false;
    bool has_valid_state = false;
    uint64_t packed_active_rows = 0;
    uint64_t packed_selected_rows = 0;
};

class StampedRmsNorm final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::RmsNorm;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::RmsNorm;
    }

    void run();
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] std::vector<Tensor> alsoWrites() const override;
    void ranFused() const override;

    uint32_t gpuNum() const override { return input.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;
    std::shared_ptr<RmsNormForwardState> getForwardState() const { return forward_state; }
    bool canProvideForwardStateFor(const CompiledRmsNormBackward& backward,
                                   const Tensor& input_tensor,
                                   const Tensor& scale_tensor,
                                   const Tensor& dy_tensor,
                                   const std::optional<Tensor>& backward_row_partition_offsets) const;
    void retainForwardStateForBackward();

    // fp8_rows: the compiled stage's FP8 copy and its scales; output is then uninitialized where the rows are not written.
    StampedRmsNorm(std::shared_ptr<CompiledRmsNorm> compiled,
                   const Tensor& input,
                   const Tensor& scale,
                   const Tensor& output,
                   const Stream& stream,
                   std::optional<Tensor> row_partition_offsets = std::nullopt,
                   std::shared_ptr<RmsNormForwardState> forward_state = nullptr,
                   std::optional<NormFp8RowsTensors> fp8_rows = std::nullopt);

    [[nodiscard]] const std::optional<NormFp8RowsTensors>& fp8RowsTensors() const { return fp8_rows; }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = fp8_rows.has_value() ? "rms norm, fp8 rows" : "rms norm";
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("scale", scale));
        if (output.isInitialized()) diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
        if (fp8_rows.has_value()) {
            diagnostic.writes.push_back(detail::stageTensorDiagnostic("fp8_rows", fp8_rows->copy));
            diagnostic.writes.push_back(detail::stageTensorDiagnostic("fp8_rows_scales", fp8_rows->scales));
        }
        return diagnostic;
    }

   private:
    const std::shared_ptr<CompiledRmsNorm> compiled_rms_norm;
    const Tensor input;
    const Tensor scale;
    const std::optional<Tensor> row_partition_offsets;
    Tensor output;
    Stream stream;
    std::shared_ptr<RmsNormForwardState> forward_state;
    PackedRowNormBuckets packed_buckets;
    std::optional<NormForwardKernel> kernel;  // made when it is stamped
    std::optional<NormFp8RowsTensors> fp8_rows;
    std::optional<NormForwardFp8RowsKernel> fp8_kernel;  // in place of `kernel` where it writes them
};

class StampedRmsNormBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::RmsNormBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::RmsNorm;
    }

    void run();
    void runOn(Stream& run_stream) const override;
    // As StampedLayerNormBackward's.
    void runRestOn(Stream& run_stream) const override;
    void ranFused() const override { (void)forwardState(); }
    [[nodiscard]] std::vector<Tensor> alsoReads() const override;
    [[nodiscard]] std::vector<Tensor> alsoWrites() const override;
    void releaseFusionMemory() const override { fused_partials.reset(); }
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { backward_workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { backward_workspace.privatize("rmsnorm_backward_graph_capture"); }

    uint32_t gpuNum() const override { return dX.getPlacement().getDeviceNum(); }
    const std::vector<Tensor>& getOutputTensors() const { return outputs; }

    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;
    [[nodiscard]] uint64_t backwardWorkspaceSizeInBytes() const {
        return backward_workspace.bytes();
    }
    [[nodiscard]] const PackedLayerNormBackwardPlan& backwardPlan() const noexcept { return backward_plan; }
    bool tryLinkForwardStateFrom(const std::shared_ptr<StampedRmsNorm>& forward);

    StampedRmsNormBackward(std::shared_ptr<CompiledRmsNormBackward> compiled,
                           const Tensor& input,
                           const Tensor& scale,
                           const Tensor& dY,
                           const Tensor& dX,
                           const Tensor& dScale,
                           const Stream& stream,
                           std::optional<Tensor> row_partition_offsets = std::nullopt,
                           std::shared_ptr<RmsNormForwardState> saved_forward_state = nullptr);

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "rms norm backward";
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("scale", scale));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("dY", dY));
        for (size_t index = 0; index < outputs.size(); ++index)
            if (outputs[index].isInitialized())
                diagnostic.writes.push_back(detail::stageTensorDiagnostic("output" + std::to_string(index), outputs[index]));
        return diagnostic;
    }

   private:
    // The statistic of the real training forward; throws where it has not run.
    [[nodiscard]] const RmsNormForwardState& forwardState() const;
    [[nodiscard]] Tensor workspaceFor(const Stream& run_stream) const;

    const std::shared_ptr<CompiledRmsNormBackward> compiled_rms_norm_backward;
    const Tensor input;
    const Tensor scale;
    const Tensor dY;
    Tensor dX;
    Tensor dScale;
    const std::optional<Tensor> row_partition_offsets;
    Stream stream;
    std::vector<Tensor> outputs;
    std::shared_ptr<RmsNormForwardState> saved_forward_state;
    PackedRowNormBuckets packed_buckets;
    // Thor's backward kernel and its workspace (the dScale partial rows). The inverse-RMS statistic comes from the
    // matching real training forward (tryLinkForwardStateFrom); the backward never recomputes it.
    PackedLayerNormBackwardPlan backward_plan;
    mutable StageScratch backward_workspace;
    mutable std::optional<FusedNormBackwardTensors> fused_partials;  // as StampedLayerNormBackward's
};

// LayerNorm's forward on Thor's kernel (LayerNormForward.h, every width): dense, every row; packed, the active rows only.
class StampedLayerNorm final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::LayerNorm;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] std::vector<Tensor> alsoWrites() const override;
    void ranFused() const override;
    uint32_t gpuNum() const override { return input.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;
    // The kernel form its launches take (LayerNormForward.h).
    [[nodiscard]] LayerNormForwardKernelForm kernelForm() const { return kernel.value().form(); }
    // Called during placement/linking, never from runOn(): the forward writes the statistics a backward reads.
    void retainForwardStateForBackward();
    [[nodiscard]] std::shared_ptr<LayerNormForwardState> trainingForwardState() const noexcept {
        return forward_state;
    }
    [[nodiscard]] bool canProvideForwardStateFor(const CompiledLayerNormBackward& backward,
                                                const Tensor& backward_input,
                                                const Tensor& backward_scale,
                                                const Tensor& backward_dy,
                                                const std::optional<Tensor>& backward_row_partition_offsets) const;

    // fp8_rows: as StampedRmsNorm's.
    StampedLayerNorm(std::shared_ptr<CompiledLayerNorm> compiled,
                     Tensor input,
                     Tensor scale,
                     Tensor bias,
                     Tensor output,
                     const Stream& stream,
                     std::optional<Tensor> row_partition_offsets = std::nullopt,
                     std::shared_ptr<LayerNormForwardState> forward_state = nullptr,
                     std::optional<NormFp8RowsTensors> fp8_rows = std::nullopt);

    [[nodiscard]] const std::optional<NormFp8RowsTensors>& fp8RowsTensors() const { return fp8_rows; }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = fp8_rows.has_value() ? "layer norm, fp8 rows" : "layer norm";
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("scale", scale));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("bias", bias));
        if (output.isInitialized()) diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
        if (fp8_rows.has_value()) {
            diagnostic.writes.push_back(detail::stageTensorDiagnostic("fp8_rows", fp8_rows->copy));
            diagnostic.writes.push_back(detail::stageTensorDiagnostic("fp8_rows_scales", fp8_rows->scales));
        }
        return diagnostic;
    }

   private:
    const std::shared_ptr<CompiledLayerNorm> compiled_layer_norm;
    const Tensor input;
    const Tensor scale;
    const Tensor bias;
    const std::optional<Tensor> row_partition_offsets;
    Tensor output;
    Stream stream;
    PackedRowNormBuckets packed_buckets;
    std::optional<NormForwardKernel> kernel;  // made when it is stamped
    bool prepared_training_forward = false;
    std::shared_ptr<LayerNormForwardState> forward_state;
    std::optional<NormFp8RowsTensors> fp8_rows;
    std::optional<NormForwardFp8RowsKernel> fp8_kernel;  // in place of `kernel` where it writes them
};

// Stamp-local backward for the three LayerNorm gradient routes, on Thor's LayerNorm backward kernel
// (PackedLayerNormBackwardKernel.h): dense, every row; packed, the active rows only. A backward must link to the
// *actual* forward stamp before it can execute; statistics are never recomputed from a shadow forward.
class StampedLayerNormBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::LayerNormBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedLayerNormBackward(std::shared_ptr<CompiledLayerNormBackward> compiled,
                             const Tensor& input,
                             const Tensor& scale,
                             const Tensor& dY,
                             const Tensor& dX,
                             const Tensor& dScale,
                             const Tensor& dBias,
                             const Stream& stream,
                             std::optional<Tensor> row_partition_offsets = std::nullopt);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    // dScale and dBias, from the partial rows a fused kernel has left (dense rows only).
    void runRestOn(Stream& run_stream) const override;
    void ranFused() const override { (void)forwardState(); }
    [[nodiscard]] std::vector<Tensor> alsoReads() const override;   // the forward's mean and inverse deviation
    [[nodiscard]] std::vector<Tensor> alsoWrites() const override;  // a fused kernel's partial rows
    void releaseFusionMemory() const override { fused_partials.reset(); }
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("layernorm_backward_graph_capture"); }
    uint32_t gpuNum() const override { return input.getPlacement().getDeviceNum(); }
    const std::vector<Tensor>& getOutputTensors() const noexcept { return outputs; }
    [[nodiscard]] const PackedLayerNormBackwardPlan& backwardPlan() const noexcept { return backward_plan; }
    [[nodiscard]] bool tryLinkForwardStateFrom(const std::shared_ptr<StampedLayerNorm>& forward);

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "layer norm backward";
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("scale", scale));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("dY", dY));
        for (size_t index = 0; index < outputs.size(); ++index)
            if (outputs[index].isInitialized())
                diagnostic.writes.push_back(detail::stageTensorDiagnostic("output" + std::to_string(index), outputs[index]));
        return diagnostic;
    }

   private:
    // The statistics of the real training forward; throws where it has not run.
    [[nodiscard]] const LayerNormForwardState& forwardState() const;
    [[nodiscard]] Tensor workspaceFor(const Stream& run_stream) const;

    const std::shared_ptr<CompiledLayerNormBackward> compiled;
    const Tensor input;
    const Tensor scale;
    const Tensor dY;
    Tensor dX;
    Tensor dScale;
    Tensor dBias;
    const std::optional<Tensor> row_partition_offsets;
    Stream stream;
    const std::vector<Tensor> outputs;
    std::shared_ptr<LayerNormForwardState> saved_forward_state;
    PackedLayerNormBackwardPlan backward_plan;
    mutable StageScratch workspace;
    // Not in the workspace, which other stages of the stream use: a fused kernel is launched at the turn of its first stage,
    // which may be of another layer.
    mutable std::optional<FusedNormBackwardTensors> fused_partials;
};

}  // namespace ThorImplementation

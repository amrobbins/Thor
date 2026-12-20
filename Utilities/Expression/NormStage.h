#pragma once

// The normalization stage family: RMSNorm and LayerNorm, forward and backward, with their compiled payloads, the
// runtime forward state a training forward keeps for its backward, and the stamped stages. The kernels are cuDNN's,
// through Utilities/TensorOperations/DeepLearning/{CudnnRmsNorm,CudnnLayerNorm}.{h,cpp}, and Thor's packed LayerNorm
// backward (PackedLayerNormBackwardKernel.{h,cu}); compiling (EquationCompiler::compileRmsNorm, compileLayerNorm,
// compileRmsNormBackward, compileLayerNormBackward), the stamped stages' definitions, the stamp functions and the
// payloads' answers are NormStage.cpp.

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/CudnnFrontendPlan.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnLayerNorm.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnRmsNorm.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

struct CompiledRmsNorm : public CompiledStagePayload {
    uint64_t normalized_feature_count = 0;
    // Non-zero for packed ragged values. The flattened outer dimension may
    // contain multiple RMSNorm samples per packed row; runtime execution selects
    // a cached row-capacity bucket from this packed-row domain.
    uint64_t packed_row_capacity = 0;
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    double epsilon = 1.0e-5;
    DataType input_dtype = DataType::FP16;
    DataType scale_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP16;
    DataType compute_dtype = DataType::FP32;
    CudnnRmsNormFusedActivation fused_activation = CudnnRmsNormFusedActivation::NONE;
    std::string debug_name = "thor_expr_rms_norm";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // leading_outer: build the descriptor for only the first leading_outer rows (a capacity bucket run
    // on the full-capacity tensors); all rows when unset.
    [[nodiscard]] CudnnRmsNormDescriptor descriptorFor(const Tensor& input,
                                                       const Tensor& scale,
                                                       const Tensor& output,
                                                       std::optional<uint64_t> leading_outer = std::nullopt) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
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
    // Logical output routes authored for this backward operation. cuDNN may
    // physically materialize both gradients, but logical-work accounting must
    // charge only the requested model results.
    bool produces_dx = false;
    bool produces_dscale = false;
    std::string debug_name = "thor_expr_rms_norm_backward";

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // leading_outer: build the descriptor for only the first leading_outer rows (a capacity bucket run
    // on the full-capacity tensors); all rows when unset.
    [[nodiscard]] CudnnRmsNormDescriptor descriptorFor(const Tensor& input,
                                                       const Tensor& scale,
                                                       const Tensor& dy,
                                                       const Tensor& dx,
                                                       const Tensor& dscale,
                                                       std::optional<uint64_t> leading_outer = std::nullopt) const;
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

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged_offsets_input_slot != UINT32_MAX ? RaggedPartitionRequirement::HOST_EXTENT
                                                       : RaggedPartitionRequirement::NONE;
    }

    // leading_outer: build the descriptor for only the first leading_outer rows (a capacity bucket run
    // on the full-capacity tensors); all rows when unset.
    [[nodiscard]] CudnnLayerNormDescriptor descriptorFor(const Tensor& input,
                                                         const Tensor& scale,
                                                         const Tensor& bias,
                                                         const Tensor& output,
                                                         std::optional<uint64_t> leading_outer = std::nullopt) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
};

// Immutable expression/descriptor contract for one LayerNorm backward pass.
// Three output routes share the same cuDNN operation; absent logical results
// do not imply absent physical scratch outputs required by cuDNN.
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
    [[nodiscard]] CudnnLayerNormDescriptor descriptorFor(const Tensor& input,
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
};

// A packed-row norm's finite family of physical row extents, each with its own cuDNN plan (the ragged matmul capacity
// buckets), and the one a run takes from the row partition's active count. RMSNorm forward and backward and LayerNorm
// forward share it; a dense norm leaves it empty (packed() is false).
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
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("rmsnorm_forward_graph_capture"); }

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;
    std::shared_ptr<RmsNormForwardState> getForwardState() const { return forward_state; }
    [[nodiscard]] uint64_t workspaceSizeInBytes() const {
        return workspace.bytes();
    }
    [[nodiscard]] const void* workspaceAddress() const {
        return reinterpret_cast<const void*>(workspace.identity());
    }
    [[nodiscard]] size_t executablePlanCount() const noexcept { return forward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> executablePlanIds() const;
    [[nodiscard]] std::vector<CudnnFrontendPlanSelection> planSelections() const;
    [[nodiscard]] std::optional<PackedRowConsumerDiagnostic> packedRowConsumerDiagnostic() const;
    bool canProvideForwardStateFor(const CompiledRmsNormBackward& backward,
                                   const Tensor& input_tensor,
                                   const Tensor& scale_tensor,
                                   const Tensor& dy_tensor,
                                   const std::optional<Tensor>& backward_row_partition_offsets) const;
    void retainForwardStateForBackward();

    StampedRmsNorm(std::shared_ptr<CompiledRmsNorm> compiled,
                   const Tensor& input,
                   const Tensor& scale,
                   const Tensor& output,
                   const Stream& stream,
                   std::optional<Tensor> row_partition_offsets = std::nullopt,
                   std::shared_ptr<RmsNormForwardState> forward_state = nullptr);

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "rms norm";
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("scale", scale));
        diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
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
    // Dense RMSNorm has one entry. Packed RMSNorm owns the entire finite
    // outer-size family selected by runtime row capacity. Global state contains
    // only immutable selections; every executable here belongs to this stamp.
    std::unordered_map<uint64_t, CudnnRmsNormExecutablePlan> forward_executable_plans;
    bool prepared_training_forward = false;
    // One workspace is sized to the maximum requirement across the
    // operation-local finite executable family.
    mutable StageScratch workspace;

    void prepareForwardExecutableFamily(bool training);
    [[nodiscard]] const CudnnRmsNormExecutablePlan& forwardExecutableForOuter(uint64_t outer) const;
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
    [[nodiscard]] size_t backwardExecutablePlanCount() const noexcept { return backward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> backwardExecutablePlanIds() const;
    [[nodiscard]] std::vector<CudnnFrontendPlanSelection> backwardPlanSelections() const;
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
    // Dense backward has one plan. Packed backward owns one local executable
    // per finite selected outer size. Backward never owns a private forward
    // executable: the cuDNN invVariance statistic must come from the matching
    // real training forward via linkRmsNormBackwardStatesFrom().
    std::unordered_map<uint64_t, CudnnRmsNormExecutablePlan> backward_executable_plans;
    mutable StageScratch backward_workspace;

    void prepareBackwardExecutableFamilies();
    [[nodiscard]] const CudnnRmsNormExecutablePlan& backwardExecutableForOuter(uint64_t outer) const;
};

class StampedLayerNorm final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::LayerNorm;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("layernorm_forward_graph_capture"); }
    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;
    [[nodiscard]] uintptr_t executablePlanId() const;
    [[nodiscard]] CudnnFrontendPlanSelection planSelection() const;
    [[nodiscard]] size_t executablePlanCount() const noexcept { return forward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> executablePlanIds() const;
    [[nodiscard]] std::vector<CudnnFrontendPlanSelection> planSelections() const;
    // Called during placement/linking, never from runOn(). Replaces the local
    // inference executable family with training plans that produce statistics.
    void retainForwardStateForBackward();
    [[nodiscard]] std::shared_ptr<LayerNormForwardState> trainingForwardState() const noexcept {
        return forward_state;
    }
    [[nodiscard]] bool canProvideForwardStateFor(const CompiledLayerNormBackward& backward,
                                                const Tensor& backward_input,
                                                const Tensor& backward_scale,
                                                const Tensor& backward_dy,
                                                const std::optional<Tensor>& backward_row_partition_offsets) const;

    StampedLayerNorm(std::shared_ptr<CompiledLayerNorm> compiled,
                     Tensor input,
                     Tensor scale,
                     Tensor bias,
                     Tensor output,
                     const Stream& stream,
                     std::optional<Tensor> row_partition_offsets = std::nullopt,
                     std::shared_ptr<LayerNormForwardState> forward_state = nullptr);

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "layer norm";
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("scale", scale));
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("bias", bias));
        diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
        return diagnostic;
    }

   private:
    void prepareForwardExecutableFamily(bool training);
    [[nodiscard]] const CudnnLayerNormExecutablePlan& forwardExecutableForOuter(uint64_t outer) const;

    const std::shared_ptr<CompiledLayerNorm> compiled_layer_norm;
    const Tensor input;
    const Tensor scale;
    const Tensor bias;
    const std::optional<Tensor> row_partition_offsets;
    Tensor output;
    Stream stream;
    PackedRowNormBuckets packed_buckets;
    std::unordered_map<uint64_t, CudnnLayerNormExecutablePlan> forward_executable_plans;
    bool prepared_training_forward = false;
    std::shared_ptr<LayerNormForwardState> forward_state;
    mutable StageScratch workspace;
};

// Stamp-local executable backward for the three LayerNorm gradient routes.
// A backward must link to the *actual* forward stamp before it can execute;
// cuDNN statistics are never recomputed from a shadow forward.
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
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("layernorm_backward_graph_capture"); }
    uint32_t gpuNum() const override { return input.getPlacement().getDeviceNum(); }
    const std::vector<Tensor>& getOutputTensors() const noexcept { return outputs; }
    [[nodiscard]] size_t backwardExecutablePlanCount() const noexcept { return backward_executable_plans.size(); }
    [[nodiscard]] std::vector<uintptr_t> backwardExecutablePlanIds() const;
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
    std::unordered_map<uint64_t, CudnnLayerNormExecutablePlan> backward_executable_plans;
    std::optional<PackedLayerNormBackwardPlan> packed_backward_plan;
    mutable StageScratch workspace;
};

}  // namespace ThorImplementation

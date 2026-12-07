#pragma once

// The cuDNN convolution stage family: 2-D and 3-D convolution and its data / filter backward, run through cuDNN
// Frontend graphs. It holds the compiled payloads, the built (stamp-local) executable, the ownership diagnostic,
// the selection-cache test hooks and the stamped stages. Building (graph, candidate plans, autotune with Thor's
// independent correctness oracle, the immutable selection cache), the stamped stages' definitions, the stamp
// functions and the payloads' answers are ConvolutionStage.cpp. The direct 1-D convolution is DirectConv1dStage.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"
#include "Utilities/Common/CudnnFrontendPlan.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

struct CompiledConvolution : public CompiledStagePayload {
    const bool is_3d;
    const ConvolutionSpatial2d spatial_2d;
    const ConvolutionSpatial3d spatial_3d;
    const uint64_t groups;
    const DataType input_dtype;
    const DataType filter_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;

    bool operator==(const CompiledConvolution& other) const = default;

    CompiledConvolution(ConvolutionSpatial2d spatial_2d,
                        DataType input_dtype,
                        DataType filter_dtype,
                        DataType output_dtype,
                        std::optional<DataType> compute_dtype,
                        uint64_t groups = 1)
        : is_3d(false),
          spatial_2d(spatial_2d),
          spatial_3d(),
          groups(groups),
          input_dtype(input_dtype),
          filter_dtype(filter_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32) {}

    CompiledConvolution(ConvolutionSpatial3d spatial_3d,
                        DataType input_dtype,
                        DataType filter_dtype,
                        DataType output_dtype,
                        std::optional<DataType> compute_dtype,
                        uint64_t groups = 1)
        : is_3d(true),
          spatial_2d(),
          spatial_3d(spatial_3d),
          groups(groups),
          input_dtype(input_dtype),
          filter_dtype(filter_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32) {}

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void addStageParameterFans(StageParameterFanContext& context) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
};

struct CompiledConvolutionBackward : public CompiledStagePayload {
    const ExprOp op;
    const ConvolutionSpatial2d spatial_2d;
    const ConvolutionSpatial3d spatial_3d;
    const uint64_t groups;
    const DataType input_dtype;
    const DataType grad_output_dtype;
    const DataType output_dtype;
    const DataType compute_dtype;
    const std::vector<uint64_t> explicit_output_dims;

    bool operator==(const CompiledConvolutionBackward& other) const = default;

    CompiledConvolutionBackward(ExprOp op,
                                ConvolutionSpatial2d spatial_2d,
                                DataType input_dtype,
                                DataType grad_output_dtype,
                                DataType output_dtype,
                                std::optional<DataType> compute_dtype,
                                std::vector<uint64_t> explicit_output_dims = {},
                                uint64_t groups = 1)
        : op(op),
          spatial_2d(spatial_2d),
          spatial_3d(),
          groups(groups),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          explicit_output_dims(std::move(explicit_output_dims)) {}

    CompiledConvolutionBackward(ExprOp op,
                                ConvolutionSpatial3d spatial_3d,
                                DataType input_dtype,
                                DataType grad_output_dtype,
                                DataType output_dtype,
                                std::optional<DataType> compute_dtype,
                                std::vector<uint64_t> explicit_output_dims = {},
                                uint64_t groups = 1)
        : op(op),
          spatial_2d(),
          spatial_3d(spatial_3d),
          groups(groups),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          explicit_output_dims(std::move(explicit_output_dims)) {}

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
};

struct BuiltConvolution final : AcceleratorBackendLocalExecutionStateTag {
    // A process-global cache may supply only the immutable engine/knob/serialized replay recipe.
    // Every stamped convolution recreates its own move-only Frontend executable from that recipe;
    // no graph, execution plan, descriptor, handle, or workspace is shared through the cache.
    std::optional<CudnnFrontendExecutablePlan> frontend_plan;
    // True only when frontend_plan was replayed from a recipe that either just passed Thor's
    // independent convolution oracle or was retrieved from the cache populated exclusively by
    // such validated recipes.
    bool correctness_validated = false;
    size_t workspace_bytes = 0;

    BuiltConvolution() = default;
    BuiltConvolution(const BuiltConvolution&) = delete;
    BuiltConvolution& operator=(const BuiltConvolution&) = delete;
    ~BuiltConvolution() = default;
};

// Read-only convolution ownership diagnostics. The selection is copied value
// metadata; executable/workspace ids are observation-only addresses used to
// prove independently stamped operations do not alias local backend state.
struct CudnnFrontendConvolutionOwnershipDiagnostic {
    CudnnFrontendPlanSelection selection;
    uintptr_t executable_id = 0;
    // The workspace address the next launch would use.
    uintptr_t workspace_id = 0;
    uint64_t workspace_bytes = 0;
    // The stream whose shared scratch the workspace is leased from, or 0 for a private buffer.
    uint64_t workspace_scratch_stream_id = 0;
};

// Diagnostics for the process-global immutable convolution-selection cache.
// These functions never expose or mutate stamped executable state.
void clearCudnnFrontendConvolutionSelectionCacheForTests();
[[nodiscard]] size_t cachedCudnnFrontendConvolutionSelectionCountForTests();
[[nodiscard]] uint64_t cudnnFrontendConvolutionSelectionCacheHitCountForTests();
[[nodiscard]] uint64_t cudnnFrontendConvolutionSelectionCacheMissCountForTests();

class StampedConvolution final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Convolution;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Convolution;
    }
    [[nodiscard]] bool requiresStampedStream() const override { return true; }

    void run();
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] CudnnFrontendConvolutionOwnershipDiagnostic ownershipDiagnostic() const;

    StampedConvolution(std::shared_ptr<CompiledConvolution> compiled,
                       std::shared_ptr<BuiltConvolution> built,
                       const Tensor& input,
                       const Tensor& filter,
                       const Tensor& output,
                       const Stream& stream,
                       StageScratch workspace);

    // A captured graph node keeps its workspace address, so it cannot share the stream's scratch.
    void privatizeScratchForGraphCapture() const override { workspace.privatize("convolution_forward_graph_capture"); }

   private:
    const std::shared_ptr<CompiledConvolution> compiled_convolution;
    const std::shared_ptr<BuiltConvolution> built_convolution;
    const Tensor input;
    const Tensor filter;
    const Tensor output;
    Stream stream;
    const StageScratch workspace;
};

class StampedConvolutionBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::ConvolutionBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Convolution;
    }
    [[nodiscard]] bool requiresStampedStream() const override { return true; }

    void run();
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] CudnnFrontendConvolutionOwnershipDiagnostic ownershipDiagnostic() const;

    StampedConvolutionBackward(std::shared_ptr<CompiledConvolutionBackward> compiled,
                               std::shared_ptr<BuiltConvolution> built,
                               const Tensor& input,
                               const Tensor& grad_output,
                               const Tensor& output,
                               const Stream& stream,
                               StageScratch workspace);

    void privatizeScratchForGraphCapture() const override { workspace.privatize("convolution_backward_graph_capture"); }

   private:
    const std::shared_ptr<CompiledConvolutionBackward> compiled_convolution_backward;
    const std::shared_ptr<BuiltConvolution> built_convolution;
    const Tensor input;
    const Tensor grad_output;
    const Tensor output;
    Stream stream;
    const StageScratch workspace;
};

}  // namespace ThorImplementation

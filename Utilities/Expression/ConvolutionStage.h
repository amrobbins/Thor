#pragma once

// The cuDNN convolution stage family: 2-D and 3-D convolution and its data / filter backward, run through cuDNN
// Frontend graphs. It holds the compiled payloads, the built (stamp-local) executable, the ownership diagnostic,
// the selection-cache test hooks and the stamped stages. Compiling (EquationCompiler::compileConvolution,
// compileConvolutionBackward), building (graph, candidate plans, autotune with Thor's
// independent correctness oracle, the immutable selection cache), the stamped stages' definitions, the stamp
// functions and the payloads' answers are ConvolutionStage.cpp. The direct 1-D convolution is DirectConv1dStage.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <variant>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"
#include "Utilities/Common/CudnnFrontendPlan.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ConvolutionForms.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ScaledFp16.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Copy/DenseCopyPlan.h"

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
    const bool fp8 = false;  // ExprNode::conv_fp8: Fp8ConvolutionStage.h has a say in what runs it

    bool operator==(const CompiledConvolution& other) const = default;

    CompiledConvolution(ConvolutionSpatial2d spatial_2d,
                        DataType input_dtype,
                        DataType filter_dtype,
                        DataType output_dtype,
                        std::optional<DataType> compute_dtype,
                        uint64_t groups = 1,
                        bool fp8 = false)
        : is_3d(false),
          spatial_2d(spatial_2d),
          spatial_3d(),
          groups(groups),
          input_dtype(input_dtype),
          filter_dtype(filter_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          fp8(fp8) {}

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
    void stampStage(StageStampRequest& request) const override;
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
    const bool fp8 = false;  // as CompiledConvolution's

    bool operator==(const CompiledConvolutionBackward& other) const = default;

    CompiledConvolutionBackward(ExprOp op,
                                ConvolutionSpatial2d spatial_2d,
                                DataType input_dtype,
                                DataType grad_output_dtype,
                                DataType output_dtype,
                                std::optional<DataType> compute_dtype,
                                std::vector<uint64_t> explicit_output_dims = {},
                                uint64_t groups = 1,
                                bool fp8 = false)
        : op(op),
          spatial_2d(spatial_2d),
          spatial_3d(),
          groups(groups),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          compute_dtype(compute_dtype.has_value() ? compute_dtype.value() : DataType::FP32),
          explicit_output_dims(std::move(explicit_output_dims)),
          fp8(fp8) {}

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
    void stampStage(StageStampRequest& request) const override;
};

// A tensor that a plan has otherwise than the layer (ConvolutionForms.h): in another order, the filter of a convolution turned round or
// any of the three where the examples are the channels; or, of an FP16 convolution's filter gradient, scaled. The plan's lies in front of its own workspace, made from the layer's
// before each run, or made into it after the run where the plan writes it.
struct MovedPlanTensor {
    int64_t uid = 0;
    bool written = false;
    // What makes the plan's tensor from the layer's, or the layer's from the plan's. An UnscaledFilter reads the exponents of the pass's
    // ScaledOperands as well.
    std::variant<FilterTurn, DenseCopyPlan, ScaledOperand, UnscaledFilter> move;
    uint64_t elements = 0;       // the plan's
    uint32_t element_bytes = 0;

    // Up to the next 256, where the next one or the plan's workspace begins.
    [[nodiscard]] uint64_t bytes() const {
        const auto* const scaled = std::get_if<ScaledOperand>(&move);
        return ((scaled != nullptr ? scaled->bytes() : elements * element_bytes) + 255) / 256 * 256;
    }
};
[[nodiscard]] uint64_t bytesOf(const std::vector<MovedPlanTensor>& moved);

struct BuiltConvolution final : AcceleratorBackendLocalExecutionStateTag {
    // A process-global cache may supply only the immutable engine/knob/serialized replay recipe.
    // Every stamped convolution recreates its own move-only Frontend executable from that recipe;
    // no graph, execution plan, descriptor, handle, or workspace is shared through the cache.
    std::optional<CudnnFrontendExecutablePlan> frontend_plan;
    // True only when frontend_plan was replayed from a recipe that either just passed Thor's
    // independent convolution oracle or was retrieved from the cache populated exclusively by
    // such validated recipes.
    bool correctness_validated = false;
    // The plan's, and in front of it the tensors that it has in another order.
    size_t workspace_bytes = 0;
    std::vector<MovedPlanTensor> moved;
    // The form of the convolution that the plan runs. Not set for a graph with an epilogue, which takes the forward's.
    ConvolutionForm form;
    // Held while the executable queues its work: layers of one size may share one whose kernels cuDNN compiled for that size
    // (CudnnFusedConvolution), each with a launch of its own (CudnnConvolutionLaunch).
    mutable std::mutex queueing;

    BuiltConvolution() = default;
    BuiltConvolution(const BuiltConvolution&) = delete;
    BuiltConvolution& operator=(const BuiltConvolution&) = delete;
    ~BuiltConvolution() = default;
};

// How a stamped convolution launches its plan, built at stamp: cuDNN's variant pack (its operands' addresses, fixed for
// the stage's life) and, where it pays, the plan captured as a CUDA graph. cuDNN's fastest grouped engines queue work
// per group: 100-500 us of host time a run on grouped Conv1d, more than the GPU time on some shapes (Convolution1d Close
// log 6). A graph replays the same kernels with one launch: same results, host time of one launch, and 2-4 us more GPU
// time than a kernel launch (log 8), which a plan of one or two launches doesn't win back.
// - The first run executes the plan directly (a fresh executable's one-time setup stays out of the graph).
// - AUTO (the default): the second run executes directly too, timed. A plan that queued for at least
//   kCudnnConvolutionGraphMinHostMicroseconds replays as a graph from the third run; one that queued less executes
//   directly from then on.
// - ALWAYS: the second run captures the plan's execution (thread-local capture mode) and replays it; later runs replay.
// - The workspace is leased from the stream's scratch and a later lease can move it, so the graph keeps the address it
//   was captured with and is captured again when the address changes.
// - A run on a stream that is already capturing (a conditional stage's graph) executes the plan into that capture.
// - A plan whose capture fails executes directly from then on (the diagnostics say why).
// - THOR_CONVOLUTION_CUDA_GRAPH at stamp: 0 OFF, 1 ALWAYS, unset AUTO (to compare, and as a safety switch).
enum class CudnnConvolutionGraphMode { OFF, AUTO, ALWAYS };
inline constexpr double kCudnnConvolutionGraphMinHostMicroseconds = 20.0;
// AUTO's rule: a graph when the plan's direct execution queued for at least kCudnnConvolutionGraphMinHostMicroseconds.
[[nodiscard]] bool cudnnConvolutionGraphWorthwhile(double direct_host_us);
struct CudnnConvolutionLaunch;

// Read-only convolution ownership diagnostics. The selection is copied value
// metadata; executable/workspace ids are observation-only addresses used to
// prove independently stamped operations do not alias local backend state.
struct CudnnFrontendConvolutionOwnershipDiagnostic {
    CudnnFrontendPlanSelection selection;
    std::string form;  // the convolution's, by its name (ConvolutionForms.h)
    uintptr_t executable_id = 0;
    // The workspace address the next launch would use.
    uintptr_t workspace_id = 0;
    uint64_t workspace_bytes = 0;
    // The stream whose shared scratch the workspace is leased from, or 0 for a private buffer.
    uint64_t workspace_scratch_stream_id = 0;
    // CudnnConvolutionLaunch: the mode set at stamp; AUTO's timed direct run (-1 until the second run) and its decision;
    // captures so far (more than 1 after workspace moves); the workspace address of the current graph (0: none);
    // whether a capture failed (direct execution from then on).
    CudnnConvolutionGraphMode cuda_graph_mode = CudnnConvolutionGraphMode::OFF;
    double cuda_graph_direct_host_us = -1.0;
    bool cuda_graph_worthwhile = false;
    uint64_t cuda_graph_captures = 0;
    uintptr_t cuda_graph_workspace_id = 0;
    bool cuda_graph_capture_failed = false;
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

    // For CudnnFusedConvolution, which runs it with what follows it in one graph.
    [[nodiscard]] const CompiledConvolution& compiled() const { return *compiled_convolution; }
    [[nodiscard]] const Tensor& inputTensor() const { return input; }
    [[nodiscard]] const Tensor& filterTensor() const { return filter; }
    [[nodiscard]] const ConvolutionForm& form() const { return built_convolution->form; }
    [[nodiscard]] const Stream& stampingStream() const { return stream; }
    // What a run queues on other tensors of the same dtypes and elements, on the stamping stream. Outlives the stage.
    [[nodiscard]] std::function<void(Stream&)> launchOn(const Tensor& x, const Tensor& w, const Tensor& sums) const;

    StampedConvolution(std::shared_ptr<CompiledConvolution> compiled,
                       std::shared_ptr<BuiltConvolution> built,
                       const Tensor& input,
                       const Tensor& filter,
                       const Tensor& output,
                       const Stream& stream,
                       StageScratch workspace);

    // A captured graph node keeps its workspace address, so it cannot share the stream's scratch.
    void privatizeScratchForGraphCapture() const override { workspace.privatize("convolution_forward_graph_capture"); }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "convolution";
        detail::addStageTensor(diagnostic.reads, "input", input);
        detail::addStageTensor(diagnostic.reads, "filter", filter);
        detail::addStageTensor(diagnostic.writes, "output", output);
        return diagnostic;
    }

   private:
    const std::shared_ptr<CompiledConvolution> compiled_convolution;
    const std::shared_ptr<BuiltConvolution> built_convolution;
    const Tensor input;
    const Tensor filter;
    const Tensor output;
    Stream stream;
    const StageScratch workspace;
    const std::shared_ptr<CudnnConvolutionLaunch> launch;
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
    [[nodiscard]] const ConvolutionForm& form() const { return built_convolution->form; }

    StampedConvolutionBackward(std::shared_ptr<CompiledConvolutionBackward> compiled,
                               std::shared_ptr<BuiltConvolution> built,
                               const Tensor& input,
                               const Tensor& grad_output,
                               const Tensor& output,
                               const Stream& stream,
                               StageScratch workspace);

    void privatizeScratchForGraphCapture() const override { workspace.privatize("convolution_backward_graph_capture"); }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "convolution backward " + opName(compiled_convolution_backward->op);
        detail::addStageTensor(diagnostic.reads, "input", input);
        detail::addStageTensor(diagnostic.reads, "dY", grad_output);
        detail::addStageTensor(diagnostic.writes, "output", output);
        return diagnostic;
    }

   private:
    const std::shared_ptr<CompiledConvolutionBackward> compiled_convolution_backward;
    const std::shared_ptr<BuiltConvolution> built_convolution;
    const Tensor input;
    const Tensor grad_output;
    const Tensor output;
    Stream stream;
    const StageScratch workspace;
    const std::shared_ptr<CudnnConvolutionLaunch> launch;
};

}  // namespace ThorImplementation

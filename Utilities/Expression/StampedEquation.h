#pragma once

#include "DeepLearning/Implementation/ThorError.h"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <memory>
#include <variant>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"
#include "Utilities/Common/CudnnFrontendPlan.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/CudaDriver/CudaGraph.h"

#include "Utilities/Cache/LruCache.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/Expression/AttentionStage.h"
#include "Utilities/Expression/ConditionalStage.h"
#include "Utilities/Expression/CudaKernelStage.h"
#include "Utilities/Expression/MatmulStage.h"
#include "Utilities/Expression/PlanAudit.h"
#include "Utilities/Expression/ReductionStage.h"
#include "Utilities/Expression/SoftmaxStage.h"
#include "Utilities/Expression/ConvolutionStage.h"
#include "Utilities/Expression/Fp16TensorStoreStage.h"
#include "Utilities/Expression/Fp8ConvolutionStage.h"
#include "Utilities/Expression/NormStage.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/PreparationStage.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BucketedCublasGemm.h"

namespace ThorImplementation {
struct EmbeddingForwardLaunchReport;

class StampedExecutionPlan;

namespace detail {
struct ConditionalGraphCaptureAccess;
}

class StampedEquation final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::FusedKernel;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::FusedKernel;
    }

    StampedEquation(std::shared_ptr<CompiledEquation> compiledEquation,
                    std::vector<std::string> inputNames,
                    const std::vector<RuntimeInputValue>& inputs,
                    const std::vector<Tensor>& outputs,
                    const Stream& stream)
        : compiledEquation(std::move(compiledEquation)),
          inputNames(std::move(inputNames)),
          inputs(inputs),
          outputs(outputs),
          stream(stream) {
        if (this->compiledEquation == nullptr) {
            throw std::invalid_argument("StampedEquation requires a compiled equation.");
        }
        if (this->inputNames.size() != this->compiledEquation->numInputs()) {
            throw std::invalid_argument("StampedEquation input-name count does not match compiled equation input count.");
        }
    }

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);

    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const override;
    // Whether runtime_scalars names exactly the runtime scalars this equation takes: none missing, none extra.
    [[nodiscard]] bool takesExactlyRuntimeScalars(const std::unordered_map<std::string, float>& runtime_scalars) const;
    void runOn(Stream& run_stream) const override;
    void runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const override;

    uint32_t gpuNum() const override {
        if (!outputs.empty()) {
            return outputs[0].getPlacement().getDeviceNum();
        }
        for (const RuntimeInputValue& input : inputs) {
            if (std::holds_alternative<Tensor>(input)) {
                return std::get<Tensor>(input).getPlacement().getDeviceNum();
            }
            if (const StridedSpan* span = std::get_if<StridedSpan>(&input)) {
                return span->getPlacement().getDeviceNum();
            }
        }
        throw std::runtime_error("StampedEquation::gpuNum() requires at least one input or output tensor.");
    }

    Tensor getOutputTensor() const {
        if (outputs.size() != 1)
            throw std::runtime_error("getOutputTensor called but there are " + std::to_string(outputs.size()) +
                                     "outputs. This function is only valid for single output equations.");
        return outputs[0];
    }

    const std::vector<Tensor>& getOutputTensors() const { return outputs; }

    // A stage launched one broadcast group at a time (CompiledEquation::group_launches): one stamped launch per group,
    // over this stamp's inputs and that group's outputs, in launch order. Empty for every other stamp. A conditional
    // branch captures each as its own kernel node.
    [[nodiscard]] std::vector<std::shared_ptr<StampedEquation>> groupLaunches() const;

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return compiledEquation->raggedPartitionRequirement();
    }

    // Diagnostic/introspection only: benchmarks and tests that need to report
    // the kernel selected after runtime-shape specialization must inspect the
    // compiled equation bound into the stamp, not the stage's flat fallback.
    [[nodiscard]] const std::shared_ptr<CompiledEquation>& compiledEquationForDiagnostics() const noexcept {
        return compiledEquation;
    }

    // The kernel, its launch, and its tensor inputs (by binding name) and outputs.
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    static std::vector<uint64_t> computeReductionOutputDims(const std::vector<uint64_t>& input_dims,
                                                            const std::vector<uint64_t>& reduction_axes,
                                                            const std::vector<uint64_t>& squeeze_axes);

    static std::shared_ptr<BuiltReduction> buildReduction(const std::shared_ptr<CompiledReduction>& compiled_reduction,
                                                          const StridedSpan& input,
                                                          int device_num);

    static std::shared_ptr<BuiltReduction> buildReduction(ExprOp op,
                                                          const std::vector<uint64_t>& reduction_axes,
                                                          const std::vector<uint64_t>& squeeze_axes,
                                                          DataType input_dtype,
                                                          DataType output_dtype,
                                                          DataType compute_dtype,
                                                          ReductionResultKind result_kind,
                                                          const StridedSpan& input,
                                                          int device_num);

    static std::unique_ptr<BuiltSoftmax> buildSoftmax(const std::shared_ptr<CompiledSoftmax>& compiled_softmax,
                                                      const Tensor& input,
                                                      const Tensor& output);

    // lhs / rhs: whole tensors (which convert) or, for a plain MATMUL, strided spans of them.
    static std::unique_ptr<BuiltMatmul> buildMatmul(const std::shared_ptr<CompiledMatmul>& compiled_matmul,
                                                    const StridedSpan& lhs,
                                                    const StridedSpan& rhs,
                                                    const std::optional<Tensor>& addend,
                                                    const Tensor& output,
                                                    int device_num,
                                                    const std::optional<MatmulOperands>& group = std::nullopt);

    // The cuDNN graph and its autotune buffers use each operand's dims; the autotuner's real-memory run uses its storage.
    static std::shared_ptr<BuiltConvolution> buildConvolution(const std::shared_ptr<CompiledConvolution>& compiled_convolution,
                                                              const Tensor& input,
                                                              const Tensor& filter,
                                                              const Tensor& output,
                                                              const Stream& stream,
                                                              int device_num);
    static std::shared_ptr<BuiltConvolution> buildConvolutionBackward(
        const std::shared_ptr<CompiledConvolutionBackward>& compiled_convolution_backward,
        const Tensor& input,
        const Tensor& grad_output,
        const Tensor& output,
        const Stream& stream,
        int device_num);

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    std::shared_ptr<CompiledEquation> compiledEquation;
    // CompiledEquation objects are globally cached by structural expression shape.
    // Semantic binding names belong to this stamp, not to the cached kernel.
    std::vector<std::string> inputNames;
    std::vector<RuntimeInputValue> inputs;
    std::vector<Tensor> outputs;
    Stream stream;
};

// THOR_RAGGED_POISON_TAILS=2 (RaggedTailPoison.h): a caller-provided output of a stage bounded by a ragged runtime
// extent. Before the stages, StampedExecutionPlan::runOn fills its values past the partition's active ones (read from the
// offsets carrier's host state; skipped when that is not published).
struct PoisonedRaggedTail {
    Tensor tensor;
    Tensor row_partition_offsets;
    uint64_t batch_size = 0;
    uint64_t max_values = 0;
};

struct RuntimeRaggedFusedFlopAccounting {
    Tensor row_partition_offsets;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t flops_per_active_value = 0;
    uint64_t fixed_flops_when_nonempty = 0;

    // valid_example_count==0 means the complete logical row partition.  A
    // non-zero prefix uses authoritative hostOffsets[valid_example_count]; no
    // device payload is inspected for telemetry.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept;
};

struct RuntimeRaggedFusedByteAccounting {
    Tensor row_partition_offsets;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t bytes_per_active_value = 0;
    uint64_t fixed_bytes_when_nonempty = 0;

    // Mirrors RuntimeRaggedFusedFlopAccounting over logical tensor bytes.  The
    // runtime extent is resolved exclusively from authoritative host row-
    // partition metadata, so this accounting never introduces D2H traffic or a
    // synchronization point.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;
};

struct StampedExecutionStage {
    const StampedStageKind kind;

    std::vector<uint32_t> dependency_stage_indices;
    const uint32_t gpu_num;
    const uint64_t flop_count = 0;
    const std::optional<RuntimeRaggedFusedFlopAccounting> runtime_ragged_fused_flop_accounting = std::nullopt;

    // Pre-CSE logical FLOPs for the authored model computation represented by this physical stage. flopCount() is the
    // post-CSE physical-plan estimate.
    const std::optional<uint64_t> logical_flop_count = std::nullopt;
    const std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_ragged_fused_flop_accounting = std::nullopt;

    // Runtime-active authored logical bytes for fused/valuewise
    // ragged work.  The fixed logical_byte_count remains the fallback for dense
    // work or when no authoritative host partition has been published.
    const std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_ragged_fused_byte_accounting = std::nullopt;

    // Authored fixed-shape logical tensor bytes for fused
    // and dedicated expression work. Runtime-active ragged stages override this
    // fallback using authoritative host semantic extent. This is model-work
    // accounting, not physical memory traffic; workspace/scratch/cache effects
    // do not belong here.
    const uint64_t logical_byte_count = 0;
#ifdef THOR_DEBUG
    // Provenance is stamped from the source PhysicalExpression after the
    // stage object is constructed. It is diagnostic-only and intentionally
    // does not participate in compilation/cache keys or runtime semantics.
    ExpressionExecutionProvenance execution_provenance = ExpressionExecutionProvenance::Forward;
#endif

    // The stamped operation, of class T where kind == T::kStageKind (stageAs<T>()). Never null.
    const std::shared_ptr<StampedStage> stage;

    // What asking the stage for its kernels takes, to fuse them (PlanFusion.h). Null where the stamp kept none.
    std::shared_ptr<const StageFusionOffer> fusion_offer;

    explicit StampedExecutionStage(
        const std::shared_ptr<StampedEquation>& fused,
        std::vector<uint32_t> dependency_stage_indices = {},
        uint64_t flop_count = 0,
        std::optional<RuntimeRaggedFusedFlopAccounting> runtime_ragged_fused_flop_accounting = std::nullopt,
        std::optional<uint64_t> logical_flop_count = std::nullopt,
        std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_ragged_fused_flop_accounting = std::nullopt,
        uint64_t logical_byte_count = 0,
        std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_ragged_fused_byte_accounting = std::nullopt)
        : kind(StampedStageKind::FusedKernel),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(requireStage(fused).gpuNum()),
          flop_count(flop_count),
          runtime_ragged_fused_flop_accounting(std::move(runtime_ragged_fused_flop_accounting)),
          logical_flop_count(logical_flop_count),
          logical_runtime_ragged_fused_flop_accounting(std::move(logical_runtime_ragged_fused_flop_accounting)),
          logical_runtime_ragged_fused_byte_accounting(std::move(logical_runtime_ragged_fused_byte_accounting)),
          logical_byte_count(logical_byte_count),
          stage(fused) {}

    // The accounting is a copy stage's own when it stands in for a fused copy kernel (FusedEquationStamp.cpp's
    // denseCopySourceForFusedStage); a copy Expression inserts for a dense-storage consumer counts none.
    explicit StampedExecutionStage(const std::shared_ptr<StampedDenseCopy>& dense_copy,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   std::optional<uint64_t> logical_flop_count = std::nullopt,
                                   uint64_t logical_byte_count = 0)
        : kind(StampedStageKind::DenseCopy),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(requireStage(dense_copy).gpuNum()),
          flop_count(flop_count),
          logical_flop_count(logical_flop_count),
          logical_byte_count(logical_byte_count),
          stage(dense_copy) {}

    // Every other kind of stage.
    explicit StampedExecutionStage(const std::shared_ptr<StampedStage>& stamped,
                                   std::vector<uint32_t> dependency_stage_indices = {},
                                   uint64_t flop_count = 0,
                                   uint64_t logical_byte_count = 0)
        : kind(requireStage(stamped).kind()),
          dependency_stage_indices(std::move(dependency_stage_indices)),
          gpu_num(stamped->gpuNum()),
          flop_count(flop_count),
          logical_byte_count(logical_byte_count),
          stage(stamped) {}

    static StampedExecutionStage dependencyBarrier(uint32_t gpu_num,
                                                   std::vector<uint32_t> dependency_stage_indices,
                                                   uint64_t logical_byte_count = 0) {
        return StampedExecutionStage(std::make_shared<StampedDependencyBarrier>(gpu_num),
                                     std::move(dependency_stage_indices),
                                     0,
                                     logical_byte_count);
    }

    // The stamped operation as its class, or null when the stage is of another kind.
    template <typename T>
    [[nodiscard]] T* stageAs() const {
        static_assert(std::is_base_of_v<StampedStage, T>);
        return kind == T::kStageKind ? static_cast<T*>(stage.get()) : nullptr;
    }
    // The same, sharing ownership: for a stage another stage keeps (a forward state provider).
    template <typename T>
    [[nodiscard]] std::shared_ptr<T> sharedStageAs() const {
        static_assert(std::is_base_of_v<StampedStage, T>);
        return kind == T::kStageKind ? std::static_pointer_cast<T>(stage) : nullptr;
    }

    [[nodiscard]] uint64_t flopCount() const {
        if (runtime_ragged_fused_flop_accounting.has_value()) {
            if (const std::optional<uint64_t> runtime_flops = runtime_ragged_fused_flop_accounting->runtimeLogicalFlopCount();
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (const std::optional<uint64_t> runtime_flops = stage->runtimeFlopCount(); runtime_flops.has_value()) {
            return runtime_flops.value();
        }
        return flop_count;
    }

    [[nodiscard]] uint64_t logicalFlopCount(uint64_t valid_example_count = 0) const {
        if (const std::optional<uint64_t> runtime_flops = stage->runtimeLogicalFlopCount(valid_example_count);
            runtime_flops.has_value()) {
            return runtime_flops.value();
        }
        if (logical_runtime_ragged_fused_flop_accounting.has_value()) {
            if (const std::optional<uint64_t> runtime_flops =
                    logical_runtime_ragged_fused_flop_accounting->runtimeLogicalFlopCount(valid_example_count);
                runtime_flops.has_value()) {
                return runtime_flops.value();
            }
        }
        if (logical_flop_count.has_value()) {
            return logical_flop_count.value();
        }
        return flopCount();
    }

    [[nodiscard]] uint64_t logicalByteCount(uint64_t valid_example_count = 0) const noexcept {
        if (const std::optional<uint64_t> runtime_bytes = stage->runtimeLogicalByteCount(valid_example_count);
            runtime_bytes.has_value()) {
            return runtime_bytes.value();
        }
        if (logical_runtime_ragged_fused_byte_accounting.has_value()) {
            if (const std::optional<uint64_t> runtime_bytes =
                    logical_runtime_ragged_fused_byte_accounting->runtimeLogicalByteCount(valid_example_count);
                runtime_bytes.has_value()) {
                return runtime_bytes.value();
            }
        }
        return logical_byte_count;
    }

    [[nodiscard]] bool requiresStampedStream() const { return stage->requiresStampedStream(); }
    void privatizeScratchForGraphCapture() const { stage->privatizeScratchForGraphCapture(); }
    // Convolution stages lease when stamped and need no binding.
    void bindScratchToStream(const Stream& scratch_stream) const { stage->bindScratchToStream(scratch_stream); }
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const { return stage->runtimeScalarNames(); }

    void runOn(Stream& run_stream) const { runOn(run_stream, {}); }

    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
#ifdef THOR_DEBUG
        if (const std::optional<detail::ExpressionPhysicalExecutionKind> counter = stage->testExecutionCounterKind();
            counter.has_value()) {
            detail::recordExpressionPhysicalExecutionForTests(counter.value(), execution_provenance);
        }
#endif
        if (runtime_scalars.empty())
            stage->runOn(run_stream);
        else
            stage->runOnWithRuntimeScalars(run_stream, runtime_scalars);
    }

   private:
    static const StampedStage& requireStage(const std::shared_ptr<StampedStage>& stamped) {
        if (stamped == nullptr) {
            throw std::invalid_argument("StampedExecutionStage requires a stamped operation.");
        }
        return *stamped;
    }
};

namespace detail {

// Logical stream assignment for a stamped execution DAG. Lane 0 is the caller stream. Additional lanes represent
// genuine parallel branches and are mapped to Expression helper streams by StampedExecutionPlan::runOn(). Keeping
// this topology pass separate from CUDA submission makes the intended scheduling policy explicit and unit-testable.
struct StampedExecutionSchedule {
    std::vector<uint32_t> stage_lane_indices;
    std::vector<uint32_t> lane_gpu_nums;
    std::vector<bool> stage_has_downstream_dependency;
    std::vector<bool> stage_needs_completion_event;
    bool needs_caller_ready_event = false;
};

// in_order: every stage on lane 0, one after another in their order, where all are on the caller's GPU
// (StampedExecutionPlan::runStagesInOrder).
[[nodiscard]] StampedExecutionSchedule buildStampedExecutionSchedule(const std::vector<StampedExecutionStage>& steps,
                                                                      uint32_t caller_gpu_num,
                                                                      bool in_order = false);

// Whether `reader`, which waits for `stage`, also waits for work that the schedule may run at the same time as `stage`: what
// `stage` launches would then start later at the reader's turn than at its own.
[[nodiscard]] bool readerWaitsForWorkBeside(const std::vector<StampedExecutionStage>& steps, const StampedExecutionSchedule& schedule, size_t stage, size_t reader);

}  // namespace detail

// A final output destination is part of the public execution contract. The
// destination may be caller-provided or allocated while stamping to satisfy an
// explicit output-ownership requirement. When a producer cannot write that
// destination directly, materialize the logical value after all stages complete.
struct StampedOutputMaterialization {
    StridedSpan source;
    Tensor destination;
    DenseCopyPlan plan = {};  // stamped by StampedExecutionPlan (StridedCopy.h)
    // Why the value is copied (diagnostics): a strided view handed out, into the caller's tensor, distinct storage.
    const char* reason = "";
};

class StampedExecutionPlan {
   public:
    StampedExecutionPlan(std::vector<StampedExecutionStage> steps,
                         std::unordered_map<std::string, Tensor> final_outputs,
                         const Stream& stream,
                         std::vector<StampedOutputMaterialization> output_materializations = {},
                         std::unordered_map<uint32_t, Tensor> retained_forward_values = {},
                         std::unordered_map<uint32_t, Tensor> retained_forward_preactivation_values = {},
                         bool uses_stream_plan_temporaries = false)
        : steps(std::move(steps)),
          final_outputs(std::move(final_outputs)),
          stream(stream),
          output_materializations(std::move(output_materializations)),
          retained_forward_values(std::move(retained_forward_values)),
          retained_forward_preactivation_values(std::move(retained_forward_preactivation_values)),
          uses_stream_plan_temporaries(uses_stream_plan_temporaries),
          execution_schedule(
              detail::buildStampedExecutionSchedule(this->steps, static_cast<uint32_t>(stream.getGpuNum()))) {
        for (StampedOutputMaterialization& materialization : this->output_materializations)
            materialization.plan = planCopyToDense(materialization.source, materialization.destination);
        // Stages the schedule runs on the plan's own stream (lane 0) share that stream's scratch; helper-lane stages
        // keep their private workspaces, since their stream changes from run to run.
        for (size_t stage_index = 0; stage_index < this->steps.size(); ++stage_index) {
            if (execution_schedule.stage_lane_indices.at(stage_index) == 0 &&
                this->steps[stage_index].gpu_num == static_cast<uint32_t>(stream.getGpuNum())) {
                this->steps[stage_index].bindScratchToStream(stream);
            }
        }
        detail::auditStampedPlanIfEnabled(*this);  // THOR_EXPRESSION_PLAN_AUDIT (PlanAudit.h)
    }

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream) const;
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;
    // The plan on its stamping stream with some of its work fused with other plans' (NetworkKernelFusion), by a
    // PlanFusion of its own. runtime_scalars: run's.
    void runFused(const PlanFusion& fusion, const std::unordered_map<std::string, float>& runtime_scalars = {});
    // Whether the plan's stages run one after another on one stream.
    [[nodiscard]] bool runsInOrder() const { return execution_schedule.lane_gpu_nums.size() <= 1; }
    // From now on the stages run one after another, in their order, on the stream the plan runs on: no helper streams
    // (a layer's backward, where its network's gradient work is on its data streams: Network::setGradientStreamsEnabled).
    // A plan with stages on another GPU keeps its lanes. The stages that ran on helper lanes keep their own scratch.
    void runStagesInOrder();
    [[nodiscard]] bool stageTakesRuntimeScalars(size_t stage_index) const { return !steps.at(stage_index).runtimeScalarNames().empty(); }
    [[nodiscard]] size_t stageCount() const { return steps.size(); }
    [[nodiscard]] StampedStageKind stageKind(size_t stage_index) const { return steps.at(stage_index).kind; }
    // Whether a stage reads, or writes, some of the tensor's memory. Unknown: the kind of stage does not describe itself
    // (StampedStage::ioDiagnostic).
    enum class StageAccess { No, Yes, Unknown };
    [[nodiscard]] StageAccess stageReads(size_t stage_index, const Tensor& tensor) const;
    [[nodiscard]] StageAccess stageWrites(size_t stage_index, const Tensor& tensor) const;
    // Whether it is one of the plan's outputs.
    [[nodiscard]] bool isOutput(const Tensor& tensor) const;
    // Whether an output is copied from it after the stages.
    [[nodiscard]] bool outputCopiesRead(const Tensor& tensor) const;
    // Whether anything the plan runs reads it, or may.
    [[nodiscard]] bool mayRead(const Tensor& tensor) const;
    // Null where the stage's stamp kept none, or one that is for its own plan only.
    [[nodiscard]] const StageFusionOffer* fusionOffer(size_t stage_index) const {
        const StageFusionOffer* const offer = steps.at(stage_index).fusion_offer.get();
        return offer != nullptr && !offer->within_plan ? offer : nullptr;
    }
    // From now on each reduction runs as one kernel with the expression that makes its input, where the two can be fused
    // (ReductionFusion.cpp): the input is then not written. Where one expression alone reads the reduction, a value at a time
    // (a mean's division), it is in that kernel too, or in a Split's finishing one, and the reduction is not written either: the
    // first only where that expression waits for nothing that runs beside the reduction. Of a plan stamped under a ScopedKernelFusion, once, before it
    // runs, and one that no other pass fuses (runFused): a metric's. Returns how many. THOR_EXPRESSION_PLAN_AUDIT says why
    // one is not. `just_written`: what the layer before writes just before the plan runs (a metric's predictions), which a
    // timed choice of the fused kernel finds in the cache as far as it fits; the plan's other operands, cold.
    size_t fuseReductions(const std::vector<Tensor>& just_written);
    // How many of those are one with what reads them.
    [[nodiscard]] size_t reductionsFusedWithTheirReader() const;
    // How the plan runs (runFused) with its convolution of cuDNN's and the one kernel behind it, its next stage, as one graph of
    // cuDNN's (CudnnFusedConvolution.h), as a network runs a layer's: where cuDNN has the kernel's operations and is faster so,
    // which is timed once a configuration, by the same cudnnFusedGraphSetting. The sums between them are written only where they
    // are an output (a value the backward reads is one). Null where they run apart, and of a plan stamped under no
    // ScopedKernelFusion. `just_written` as fuseReductions' (the layer's input).
    [[nodiscard]] std::shared_ptr<const PlanFusion> fusionWithConvolution(const std::vector<Tensor>& just_written) const;
    // How the plan runs (runFused) where `sum`, a reduction of its output `values`, is made as they are: one kernel in place of
    // the stage that makes them writes that stage's other outputs and `sums` (StampedReducer::fusableSum's, at `scale`), and
    // not `values`. For a loss and its shaper (Loss::fuseSum). Null where the two cannot be fused;
    // THOR_EXPRESSION_PLAN_AUDIT says why. `just_written` as fuseReductions' (a loss's predictions).
    [[nodiscard]] std::shared_ptr<const PlanFusion> fusionWithSumOf(const Tensor& values,
                                                                    const StampedReducer& sum,
                                                                    const Tensor& sums,
                                                                    float scale,
                                                                    const std::vector<Tensor>& just_written) const;

    // The plan's temporaries live in its stamping stream's PlanTemporaryArena, which the stream's other plans reuse,
    // so it runs only on that stream.
    [[nodiscard]] bool usesStreamPlanTemporaries() const { return uses_stream_plan_temporaries; }

    // THOR_RAGGED_POISON_TAILS (RaggedTailPoison.h): tensors runOn fills with all-ones bytes on the run stream before
    // any stage runs. The stamp sets them: the plan's temporaries in its stream's arena, and the outputs it allocated
    // for fused stages bounded by a ragged runtime extent. Empty when the mode is off.
    void setPoisonedBeforeRun(std::vector<Tensor> tensors) { poisoned_before_run = std::move(tensors); }
    [[nodiscard]] const std::vector<Tensor>& poisonedBeforeRun() const { return poisoned_before_run; }
    // THOR_RAGGED_POISON_TAILS=2: caller-provided outputs whose values past the active ones runOn fills.
    void setPoisonedTailsBeforeRun(std::vector<PoisonedRaggedTail> tails) { poisoned_tails_before_run = std::move(tails); }
    [[nodiscard]] const std::vector<PoisonedRaggedTail>& poisonedTailsBeforeRun() const { return poisoned_tails_before_run; }

    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const;

    // Link RMSNorm backward stages to the invVariance retained by the matching real training forward.
// Unlinked RMSNorm backward execution is invalid; backward never regenerates this state.
    void linkRmsNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan);
    void linkLayerNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan);
    // Link each min / max backward stage (dense or segmented) to the winner indices of its forward reduction, which
    // then keeps them (StampedReduction / StampedSegmentedReduction::retainWinnerIndicesForBackward). A stage with no
    // matching forward reduction stays as stamped and reduces its input itself. Call after the links above.
    void linkReduceMinMaxBackwardWinnersFrom(const StampedExecutionPlan& forward_plan);
    // A sanitize of a packed tail that the linked training forward already does (the same tensor, row partition and
    // capacity: a retained forward value both plans read through one row partition, as the output projection's matmuls
    // read attention's O) runs nothing here, when no forward stage after the forward's sanitize and no backward stage
    // before this one writes the tensor. Top-level stages only. Call with the links above.
    void linkPackedTailSanitizationsFrom(const StampedExecutionPlan& forward_plan);
    // Tells each of the linked training forward's direct Conv1D stages that keeps a pre-activation whether a stage of
    // this plan reads it, so that one nothing reads is not stored (StampedDirectConv1d::linkPreactivationReaders: a
    // mixing convolution on the kernels whose backward sums Z again, where the store is as much memory traffic as the
    // output's). Read: by a direct Conv1D backward stage that takes its derivative there as stored
    // (StampedDirectConv1dBackward::readsDerivativeAt), by any other stage that names the tensor among its reads, or,
    // not looked into, by a conditional. A forward stage whose tensor no stage of this plan is given is told nothing.
    // Either way the stage's kernels are compiled here where it waited for this (StampedDirectConv1d::prepareKernels:
    // a mixing stage on the kernels that keeps its pre-activation compiles the one kernel it runs at its first link).
    // Every plan that reads a kept pre-activation is linked, as for the states above. Top-level stages only. Call with
    // the links above.
    void linkDirectConv1dKeptPreactivationsFrom(const StampedExecutionPlan& forward_plan);
    // The min / max backward stages (dense and segmented), in order: {reads the forward's winners, writes the gradient
    // in one pass}.
    [[nodiscard]] std::vector<std::pair<bool, bool>> reduceMinMaxBackwardRoutes() const;

    // Link Attention backward stages to the exact Q/K/V/O/stats provider from the
    // real forward plan. A linked backward discards its legacy fallback-forward
    // executable/workspace and must consume the retained state at runtime.
    void linkAttentionBackwardStatesFrom(const StampedExecutionPlan& forward_plan);

    // Rebuild every graph-level conditional CUDA graph recursively after child
    // plans have been mutated by cross-plan forward-state linking. Nested child
    // graphs are rebuilt before their parent graph is captured. Flat plans are
    // unchanged.
    void rebuildConditionalGraphsAfterCrossPlanLinking();

    struct AttentionBackwardStateDiagnostic {
        bool linked_forward_state = false;
        uintptr_t linked_forward_state_id = 0;
        uintptr_t backward_executable_id = 0;
        uintptr_t fallback_forward_executable_id = 0;
        uint64_t backward_workspace_bytes = 0;
        uint64_t fallback_forward_workspace_bytes = 0;
        bool fallback_forward_scratch_present = false;
    };

    [[nodiscard]] std::vector<AttentionBackwardStateDiagnostic> attentionBackwardStateDiagnostics() const {
        std::vector<AttentionBackwardStateDiagnostic> out;
        for (const StampedExecutionStage& step : steps) {
            StampedAttentionBackward* const backward = step.stageAs<StampedAttentionBackward>();
            if (backward == nullptr) {
                continue;
            }
            out.push_back(AttentionBackwardStateDiagnostic{
                .linked_forward_state = backward->hasLinkedForwardState(),
                .linked_forward_state_id = backward->linkedForwardStateId(),
                .backward_executable_id = backward->backwardExecutableId(),
                .fallback_forward_executable_id = backward->fallbackForwardExecutableId(),
                .backward_workspace_bytes = backward->backwardWorkspaceSizeInBytes(),
                .fallback_forward_workspace_bytes = backward->fallbackForwardWorkspaceSizeInBytes(),
                .fallback_forward_scratch_present = backward->hasFallbackForwardScratchState(),
            });
        }
        return out;
    }

    // Retain the values/state produced by every physical Attention forward stage
    // in this already-stamped plan. No graph is restamped and no activation is
    // copied; the returned Tensor handles extend the lifetime of the exact stage
    // values while retainForwardStateForBackward() allocates cuDNN stats/storage
    // during stamping.
    [[nodiscard]] std::vector<RetainedAttentionForwardValues> retainAttentionForwardValuesForBackward();

    [[nodiscard]] uint64_t flopCount() const {
        uint64_t total = 0;
        for (const StampedExecutionStage& step : steps) {
            const uint64_t f = step.flopCount();
            if (std::numeric_limits<uint64_t>::max() - total < f) {
                throw std::runtime_error("StampedExecutionPlan::flopCount overflow.");
            }
            total += f;
        }
        return total;
    }

    [[nodiscard]] uint64_t logicalFlopCount(uint64_t valid_example_count = 0) const {
        uint64_t total = 0;
        for (const StampedExecutionStage& step : steps) {
            const uint64_t f = step.logicalFlopCount(valid_example_count);
            if (std::numeric_limits<uint64_t>::max() - total < f) {
                throw std::runtime_error("StampedExecutionPlan::logicalFlopCount overflow.");
            }
            total += f;
        }
        return total;
    }

    [[nodiscard]] uint64_t logicalByteCount(uint64_t valid_example_count = 0) const {
        uint64_t total = 0;
        for (const StampedExecutionStage& step : steps) {
            const uint64_t bytes = step.logicalByteCount(valid_example_count);
            if (std::numeric_limits<uint64_t>::max() - total < bytes) {
                throw std::runtime_error("StampedExecutionPlan::logicalByteCount overflow.");
            }
            total += bytes;
        }
        return total;
    }

    [[nodiscard]] std::vector<uint64_t> stageFlopCounts() const {
        std::vector<uint64_t> out;
        out.reserve(steps.size());
        for (const StampedExecutionStage& step : steps) {
            out.push_back(step.flopCount());
        }
        return out;
    }

    // The stream the plan was stamped on: a plan with cuDNN convolution or stream plan temporaries runs only there.
    [[nodiscard]] const Stream& stampingStream() const { return stream; }
    // For a stage that runs this plan inside another plan captured as a CUDA graph (an einsum stage): each stage's
    // scratch made its own (StampedStage::privatizeScratchForGraphCapture). Allocates: outside capture only.
    void privatizeScratchForGraphCapture() const {
        for (const StampedExecutionStage& stage : steps) {
            stage.privatizeScratchForGraphCapture();
        }
    }
    // Whether runOn takes only the stamping stream (a cuDNN convolution stage, or temporaries in that stream's arena).
    [[nodiscard]] bool runsOnlyOnStampingStream() const {
        if (uses_stream_plan_temporaries) return true;
        for (const StampedExecutionStage& stage : steps) {
            if (stage.requiresStampedStream()) return true;
        }
        return false;
    }

    // Diagnostics (benchmarks): the plan's stage count, and one stage run by itself on run_stream, given the runtime
    // scalars it takes from `runtime_scalars` (which may hold others; a missing one throws). The stage reads whatever
    // its inputs hold, so run the whole plan once first. Stages the plan runs on helper lanes run on run_stream here,
    // so per-stage times add up to at least the plan's time.
    [[nodiscard]] size_t stageCountForDiagnostics() const { return steps.size(); }
    void runStageForDiagnostics(size_t stage_index,
                                Stream& run_stream,
                                const std::unordered_map<std::string, float>& runtime_scalars) const;

    // Each EmbeddingLookup stage's launch, in stage order (the fused-kernel census). Defined in EmbeddingLookupStage.cpp.
    [[nodiscard]] std::vector<EmbeddingForwardLaunchReport> embeddingLookupLaunchReportsForDiagnostics() const;

    [[nodiscard]] std::vector<std::string> stageKindNames() const {
        std::vector<std::string> out;
        out.reserve(steps.size());
        for (const StampedExecutionStage& step : steps) {
            out.push_back(stampedStageKindName(step.kind));
        }
        return out;
    }
    // Diagnostics: the outputs the plan copies into their destinations after its stages, because no stage could write
    // the destination itself (StampedOutputMaterialization). Each is a copy of the output every run.
    [[nodiscard]] size_t outputCopyCountForDiagnostics() const { return output_materializations.size(); }

    // Diagnostics (benchmarks): each stage's StampedStage::ioDiagnostic, in stage order (stageKindNames,
    // stageLaneIndices and stageDependencyIndices give the rest); and each output copy's, in the order the plan runs them
    // after its stages. runOutputCopiesForDiagnostics runs the copies alone, on
    // run_stream (the plan's stream when it uses stream plan temporaries).
    [[nodiscard]] std::vector<StageIoDiagnostic> stageIoDiagnostics() const;
    [[nodiscard]] std::vector<StageIoDiagnostic> outputCopyIoDiagnostics() const;
    void runOutputCopiesForDiagnostics(Stream& run_stream) const;

    [[nodiscard]] std::vector<std::shared_ptr<CompiledEquation>> fusedKernelCompiledEquationsForDiagnostics() const {
        std::vector<std::shared_ptr<CompiledEquation>> out;
        for (const StampedExecutionStage& step : steps) {
            if (StampedEquation* const kernel = step.stageAs<StampedEquation>(); kernel != nullptr) {
                out.push_back(kernel->compiledEquationForDiagnostics());
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<std::vector<uint32_t>> stageDependencyIndices() const {
        std::vector<std::vector<uint32_t>> out;
        out.reserve(steps.size());
        for (const StampedExecutionStage& step : steps) {
            out.push_back(step.dependency_stage_indices);
        }
        return out;
    }

    [[nodiscard]] std::vector<uint32_t> stageLaneIndices() const { return execution_schedule.stage_lane_indices; }

    [[nodiscard]] std::vector<CudnnFrontendConvolutionOwnershipDiagnostic> convolutionOwnershipDiagnostics() const {
        std::vector<CudnnFrontendConvolutionOwnershipDiagnostic> out;
        for (const StampedExecutionStage& step : steps) {
            if (StampedConvolution* const convolution = step.stageAs<StampedConvolution>();
                convolution != nullptr) {
                out.push_back(convolution->ownershipDiagnostic());
            } else if (StampedConvolutionBackward* const backward = step.stageAs<StampedConvolutionBackward>();
                       backward != nullptr) {
                out.push_back(backward->ownershipDiagnostic());
            }
        }
        return out;
    }

    // The plan's FP8 convolutions (Fp8ConvolutionStage.h).
    [[nodiscard]] std::vector<const StampedFp8Convolution*> fp8Convolutions() const {
        std::vector<const StampedFp8Convolution*> out;
        for (const StampedExecutionStage& step : steps) {
            if (const StampedFp8Convolution* const convolution = step.stageAs<StampedFp8Convolution>(); convolution != nullptr) {
                out.push_back(convolution);
            }
        }
        return out;
    }

    // The plan's stores of tensor-scaled FP16 copies (Fp16TensorStoreStage.h).
    [[nodiscard]] std::vector<const StampedFp16TensorStore*> fp16TensorStores() const {
        std::vector<const StampedFp16TensorStore*> out;
        for (const StampedExecutionStage& step : steps) {
            if (const StampedFp16TensorStore* const store = step.stageAs<StampedFp16TensorStore>(); store != nullptr) {
                out.push_back(store);
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<StampedMatmulStageDiagnostic> matmulStageDiagnostics() const {
        std::vector<StampedMatmulStageDiagnostic> out;
        for (size_t stage_index = 0; stage_index < steps.size(); ++stage_index) {
            const StampedExecutionStage& step = steps[stage_index];
            StampedMatmul* const matmul = step.stageAs<StampedMatmul>();
            if (matmul == nullptr) {
                continue;
            }
            StampedMatmulStageDiagnostic diagnostic;
            diagnostic.stage_index = static_cast<uint32_t>(stage_index);
            diagnostic.lane_index = execution_schedule.stage_lane_indices.at(stage_index);
            diagnostic.dependency_count = static_cast<uint32_t>(step.dependency_stage_indices.size());
            diagnostic.kernel = matmul->kernelDiagnostic();
            out.push_back(diagnostic);
        }
        return out;
    }

    [[nodiscard]] std::vector<PackedRowConsumerDiagnostic> packedRowConsumerDiagnostics() const {
        std::vector<PackedRowConsumerDiagnostic> out;
        for (size_t stage_index = 0; stage_index < steps.size(); ++stage_index) {
            const StampedExecutionStage& step = steps[stage_index];
            std::optional<PackedRowConsumerDiagnostic> diagnostic;
            if (StampedMatmul* const matmul = step.stageAs<StampedMatmul>(); matmul != nullptr) {
                diagnostic = matmul->packedRowConsumerDiagnostic();
            }
            if (diagnostic.has_value()) {
                diagnostic->stage_index = static_cast<uint32_t>(stage_index);
                out.push_back(diagnostic.value());
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<ReductionLayout> reductionPaths() const {
        std::vector<ReductionLayout> out;
        for (const StampedExecutionStage& step : steps) {
            if (StampedReduction* const reduction = step.stageAs<StampedReduction>(); reduction != nullptr) {
                out.push_back(reduction->getPath());
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<StampedReductionStageDiagnostic> reductionStageDiagnostics() const {
        std::vector<StampedReductionStageDiagnostic> out;
        for (size_t stage_index = 0; stage_index < steps.size(); ++stage_index) {
            StampedReduction* const reduction = steps[stage_index].stageAs<StampedReduction>();
            if (reduction == nullptr) {
                continue;
            }
            if (stage_index > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                throw std::overflow_error("Reduction stage index exceeds uint32 diagnostic representation.");
            }
            out.push_back(reduction->diagnostic(static_cast<uint32_t>(stage_index)));
        }
        return out;
    }

    Tensor output(const std::string& name) const {
        auto it = final_outputs.find(name);
        if (it == final_outputs.end()) {
            throw std::runtime_error("No such output in stamped execution plan: " + name);
        }
        return it->second;
    }

    Tensor output() const {
        if (final_outputs.size() != 1)
            throw std::runtime_error("StampedEquation.output() called to return the single output tensor, but there are " +
                                     std::to_string(final_outputs.size()) + "output tensors.");
        return final_outputs.begin()->second;
    }

    std::vector<std::string> outputNames() const {
        std::vector<std::string> output_names;
        output_names.reserve(final_outputs.size());

        for (const auto& [key, value] : final_outputs) {
            output_names.push_back(key);
        }
        return output_names;
    }

    std::unordered_map<std::string, Tensor> getFinalOutputs() const { return final_outputs; }

    [[nodiscard]] bool hasRetainedForwardValue(uint32_t logical_node_index) const {
        return retained_forward_values.contains(logical_node_index);
    }

    [[nodiscard]] Tensor retainedForwardValue(uint32_t logical_node_index) const {
        auto it = retained_forward_values.find(logical_node_index);
        if (it == retained_forward_values.end()) {
            throw std::runtime_error("StampedExecutionPlan has no retained forward value for logical node " +
                                     std::to_string(logical_node_index) + ".");
        }
        return it->second;
    }

    [[nodiscard]] const std::unordered_map<uint32_t, Tensor>& retainedForwardValues() const {
        return retained_forward_values;
    }

    // Resolve retained state inside a graph-level conditional. Each path element
    // selects 0=then or 1=else at one nesting level. An empty path addresses
    // this plan's ordinary flat retained-value map.
    [[nodiscard]] Tensor retainedForwardValue(const std::vector<uint8_t>& conditional_branch_path,
                                              uint32_t logical_node_index) const;

    [[nodiscard]] bool hasRetainedForwardPreactivation(uint32_t logical_node_index) const {
        return retained_forward_preactivation_values.contains(logical_node_index);
    }

    [[nodiscard]] Tensor retainedForwardPreactivation(uint32_t logical_node_index) const {
        auto it = retained_forward_preactivation_values.find(logical_node_index);
        if (it == retained_forward_preactivation_values.end()) {
            throw std::runtime_error(
                "StampedExecutionPlan has no retained forward pre-activation for logical node " +
                std::to_string(logical_node_index) + ".");
        }
        return it->second;
    }

    [[nodiscard]] const std::unordered_map<uint32_t, Tensor>& retainedForwardPreactivationValues() const {
        return retained_forward_preactivation_values;
    }

    [[nodiscard]] Tensor retainedForwardPreactivation(const std::vector<uint8_t>& conditional_branch_path,
                                                    uint32_t logical_node_index) const;

    // Return the exact boolean predicate tensor produced by the real forward
    // conditional at conditional_branch_path. An empty path addresses this
    // plan's root conditional; {0,1}, for example, addresses the conditional in
    // then->else. This is used by backward to replay the branch decision without
    // replaying the predicate computation.
    [[nodiscard]] Tensor retainedConditionalPredicate(const std::vector<uint8_t>& conditional_branch_path) const;

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    void poisonBeforeRunOn(Stream& run_stream) const;
    // The stages by the schedule and the outputs' copies; fusion: runFused's or own_fusion, else null.
    void runScheduledOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars, const PlanFusion* fusion) const;
    void materializeOutputsOn(Stream& run_stream) const;
    // Fuses the reduction at `sum` with the stage that makes its input, into `fusion`. Returns why it cannot; empty: it did.
    [[nodiscard]] std::string fuseReduction(size_t sum, const std::vector<Tensor>& just_written, PlanFusion& fusion) const;
    // The stage that alone reads the reduction at `sum`, whose input the stage at `values` makes, where it may be fused with them.
    [[nodiscard]] std::optional<size_t> readerOfSums(size_t sum, size_t values, const PlanFusion& fusion) const;
    [[nodiscard]] std::string fuseSumOf(const Tensor& values,
                                        const StampedReducer& sum,
                                        const Tensor& sums,
                                        float scale,
                                        const std::vector<Tensor>& just_written,
                                        PlanFusion& fusion) const;

    const std::vector<StampedExecutionStage> steps;
    std::unordered_map<std::string, Tensor> final_outputs;
    Stream stream;
    std::vector<StampedOutputMaterialization> output_materializations;
    std::unordered_map<uint32_t, Tensor> retained_forward_values;
    std::unordered_map<uint32_t, Tensor> retained_forward_preactivation_values;
    bool uses_stream_plan_temporaries = false;
    std::vector<Tensor> poisoned_before_run;
    std::vector<PoisonedRaggedTail> poisoned_tails_before_run;
    detail::StampedExecutionSchedule execution_schedule;
    bool stages_in_order = false;  // runStagesInOrder
    std::shared_ptr<const PlanFusion> own_fusion;  // fuseReductions's; null where nothing is fused
};

}  // namespace ThorImplementation

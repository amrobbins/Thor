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
#include "Utilities/Expression/MatmulStage.h"
#include "Utilities/Expression/ReductionStage.h"
#include "Utilities/Expression/SoftmaxStage.h"
#include "Utilities/Expression/ConvolutionStage.h"
#include "Utilities/Expression/NormStage.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BatchedDot.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/BucketedCublasGemm.h"

namespace ThorImplementation {

class StampedExecutionPlan;

namespace detail {
struct ConditionalGraphCaptureAccess;

struct ConditionalRuntimeScalarKernelArgument {
    uint32_t kernel_argument_index = 0;
    std::string name;
    float multiplier = 1.0f;
};

struct ConditionalRuntimeScalarKernelBinding {
    cudaGraphNode_t source_node = nullptr;
    bool use_driver_api = false;
    cudaKernelNodeParams runtime_template_params{};
    CUDA_KERNEL_NODE_PARAMS driver_template_params{};
    std::vector<void*> template_kernel_params;
    std::vector<void*> launch_kernel_params;
    std::vector<float> runtime_values;
    std::vector<ConditionalRuntimeScalarKernelArgument> runtime_arguments;
};
}

struct CompiledCudaKernel : public CompiledStagePayload {
    std::string cache_key;
    std::string kernel_name;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr;
    int device_num = 0;

    CompiledCudaKernel() = default;
    CompiledCudaKernel(const CompiledCudaKernel&) = delete;
    CompiledCudaKernel& operator=(const CompiledCudaKernel&) = delete;
    CompiledCudaKernel(CompiledCudaKernel&&) = default;
    CompiledCudaKernel& operator=(CompiledCudaKernel&&) = default;

    ~CompiledCudaKernel() {
        if (module != nullptr) {
            try {
                CU_CHECK(cuModuleUnload(module));
            } catch (...) {
            }
        }
    }

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
};

struct CudaKernelLaunchConfig {
    dim3 grid{1, 1, 1};
    dim3 block{1, 1, 1};
    uint32_t dynamic_shared_bytes = 0;
};

using CudaKernelScalarValue = std::variant<int32_t, uint32_t, int64_t, uint64_t, float, double>;

struct StampedCudaKernelParam {
    enum class Kind : uint8_t { TensorInput, TensorRuntimeScalar, HostRuntimeScalar, TensorOutput, Scalar };

    Kind kind = Kind::TensorInput;
    std::string name;
    size_t tensor_index = 0;
    CudaKernelScalarValue scalar_value = int32_t{0};
};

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
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const override;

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

    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return compiledEquation->raggedPartitionRequirement();
    }

    // Diagnostic/introspection only: benchmarks and tests that need to report
    // the kernel selected after runtime-shape specialization must inspect the
    // compiled equation bound into the stamp, not the stage's flat fallback.
    [[nodiscard]] const std::shared_ptr<CompiledEquation>& compiledEquationForDiagnostics() const noexcept {
        return compiledEquation;
    }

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
                                                    const std::optional<Tensor>& epilogue_aux = std::nullopt,
                                                    const std::optional<Tensor>& bgrad_output = std::nullopt,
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

class StampedCudaKernel final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::CudaKernel;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedCudaKernel(std::shared_ptr<CompiledCudaKernel> compiled,
                      std::vector<Tensor> inputs,
                      std::vector<TensorScalarBinding> tensor_runtime_scalars,
                      std::vector<Tensor> outputs,
                      std::vector<StampedCudaKernelParam> params,
                      CudaKernelLaunchConfig launch_config,
                      const Stream& stream);

    void run();
    void runOn(Stream& run_stream) const override;
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const override;

    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const override;
    [[nodiscard]] uint32_t gpuNum() const override;
    [[nodiscard]] const std::vector<Tensor>& getOutputTensors() const { return outputs; }
    [[nodiscard]] Tensor getOutputTensor() const;

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    std::shared_ptr<CompiledCudaKernel> compiled;
    std::vector<Tensor> inputs;
    std::vector<TensorScalarBinding> tensor_runtime_scalars;
    std::vector<Tensor> outputs;
    std::vector<StampedCudaKernelParam> params;
    CudaKernelLaunchConfig launch_config;
    Stream stream;
};


// Physical preparation stage for packed-row consumers that execute a larger
// capacity bucket than the current logical active-row count. This stage mutates
// only the inactive bucket slack of an existing packed tensor; it does not
// produce a new logical value. Expression inserts and shares one such stage per
// physical packed value so read-only consumers never hide in-place writes in
// their own run methods.
class StampedSanitizePackedTail final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::SanitizePackedTail;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedSanitizePackedTail(const Tensor& tensor,
                              const Tensor& row_partition_offsets,
                              uint64_t ragged_batch_size,
                              uint64_t packed_row_capacity,
                              const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return tensor.getPlacement().getDeviceNum(); }
    [[nodiscard]] static constexpr RaggedPartitionRequirement raggedPartitionRequirement() noexcept {
        return RaggedPartitionRequirement::HOST_EXTENT;
    }

   private:
    const Tensor tensor;
    const Tensor row_partition_offsets;
    const uint64_t ragged_batch_size;
    const uint64_t packed_row_capacity;
    const uint64_t elements_per_packed_row;
    const std::vector<uint64_t> capacity_buckets;
    Stream stream;
};

// Copies a strided span into a dense tensor of its own, for a consumer that reads dense storage (every stage but fused
// kernels, plain MATMUL operands and reductions). Expression inserts one per span value that such a consumer reads, and
// shares it among them.
class StampedDenseCopy final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::DenseCopy;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedDenseCopy(const StridedSpan& source, const Tensor& destination, const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return destination.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return destination; }

   private:
    const StridedSpan source;
    Tensor destination;
    Stream stream;
    DenseCopyPlan plan;  // 1388: stamped once (StridedCopy.h)
};

// A plain MATMUL whose matrices are a row by a column (M = N = 1), stamped as Thor's batched dot product
// (BatchedDot.h) instead of cuBLASLt. The operands are the matmul's own spans; the output is its dense tensor.
class StampedBatchedDot final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::BatchedDot;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedBatchedDot(const BatchedDotPlan& plan,
                      const StridedSpan& lhs,
                      const StridedSpan& rhs,
                      const Tensor& output,
                      const Stream& stream)
        : plan(plan), lhs(lhs), rhs(rhs), output(output), stream(stream) {}

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override { launchBatchedDot(plan, lhs, rhs, output, run_stream); }

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] const BatchedDotPlan& getPlan() const { return plan; }

   private:
    const BatchedDotPlan plan;
    const StridedSpan lhs;
    const StridedSpan rhs;
    Tensor output;
    Stream stream;
};




class StampedConditional final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Conditional;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedConditional(std::shared_ptr<StampedExecutionPlan> predicate_plan,
                       std::shared_ptr<StampedExecutionPlan> then_plan,
                       std::shared_ptr<StampedExecutionPlan> else_plan,
                       std::vector<std::string> output_names,
                       const Stream& stream,
                       bool defer_graph_build = false);

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream) const override;
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const override;
    [[nodiscard]] bool requiresRuntimeScalars() const;
    [[nodiscard]] std::unordered_set<std::string> runtimeScalarNames() const override;
    uint32_t gpuNum() const override;

    // Graph-level conditional retained-forward state is owned by the exact
    // stamped child plan that produces it. These accessors let the enclosing
    // execution plan resolve a branch-qualified retained value recursively.
    [[nodiscard]] StampedExecutionPlan& predicatePlan() { return *predicate_plan; }
    [[nodiscard]] const StampedExecutionPlan& predicatePlan() const { return *predicate_plan; }
    [[nodiscard]] StampedExecutionPlan& thenPlan() { return *then_plan; }
    [[nodiscard]] const StampedExecutionPlan& thenPlan() const { return *then_plan; }
    [[nodiscard]] StampedExecutionPlan& elsePlan() { return *else_plan; }
    [[nodiscard]] const StampedExecutionPlan& elsePlan() const { return *else_plan; }

    // Re-capture the conditional CUDA graph after stamp-time mutation of child
    // execution state (for example, linking RMSNorm/Attention backward to its
    // matching real-forward provider). This is a stamping operation; runOn()
    // never prepares or rebuilds graphs.
    void rebuildGraph();

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    std::shared_ptr<StampedExecutionPlan> predicate_plan;
    std::shared_ptr<StampedExecutionPlan> then_plan;
    std::shared_ptr<StampedExecutionPlan> else_plan;
    std::vector<std::string> output_names;
    Stream stream;
    mutable CudaGraphExecutable conditional_graph;
    mutable std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_kernel_bindings;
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

    // LWA-2A sidecar: pre-CSE logical FLOPs for the authored model
    // computation represented by this physical stage. Existing flopCount()
    // remains the post-CSE physical-plan estimate until the later telemetry
    // migration explicitly switches consumers.
    const std::optional<uint64_t> logical_flop_count = std::nullopt;
    const std::optional<RuntimeRaggedFusedFlopAccounting> logical_runtime_ragged_fused_flop_accounting = std::nullopt;

    // LWA-4A sidecar: runtime-active authored logical bytes for fused/valuewise
    // ragged work.  The fixed logical_byte_count remains the fallback for dense
    // work or when no authoritative host partition has been published.
    const std::optional<RuntimeRaggedFusedByteAccounting> logical_runtime_ragged_fused_byte_accounting = std::nullopt;

    // LWA-3A/3B sidecar: authored fixed-shape logical tensor bytes for fused
    // and dedicated expression work. Runtime-active ragged stages override this
    // fallback using authoritative host semantic extent. This is model-work
    // accounting, not physical memory traffic; workspace/scratch/cache effects
    // do not belong here.
    const uint64_t logical_byte_count = 0;
#ifdef THOR_DEBUG
    // BR0: provenance is stamped from the source PhysicalExpression after the
    // stage object is constructed. It is diagnostic-only and intentionally
    // does not participate in compilation/cache keys or runtime semantics.
    ExpressionExecutionProvenance execution_provenance = ExpressionExecutionProvenance::Forward;
#endif

    // The stamped operation, of class T where kind == T::kStageKind (stageAs<T>()). Never null.
    const std::shared_ptr<StampedStage> stage;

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

    // The accounting is a copy stage's own when it stands in for a fused copy kernel (FusedEquation.cpp's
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
            stage->runOn(run_stream, runtime_scalars);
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

[[nodiscard]] StampedExecutionSchedule buildStampedExecutionSchedule(const std::vector<StampedExecutionStage>& steps,
                                                                      uint32_t caller_gpu_num);

}  // namespace detail

// A final output destination is part of the public execution contract. The
// destination may be caller-provided or allocated while stamping to satisfy an
// explicit output-ownership requirement. When a producer cannot write that
// destination directly, materialize the logical value after all stages complete.
struct StampedOutputMaterialization {
    StridedSpan source;
    Tensor destination;
    DenseCopyPlan plan = {};  // 1388: stamped by StampedExecutionPlan (StridedCopy.h)
};

class StampedExecutionPlan {
   public:
    StampedExecutionPlan(std::vector<StampedExecutionStage> steps,
                         std::unordered_map<std::string, Tensor> final_outputs,
                         const Stream& stream,
                         std::vector<StampedOutputMaterialization> output_materializations = {},
                         std::unordered_map<uint32_t, Tensor> retained_forward_values = {},
                         std::unordered_map<uint32_t, Tensor> retained_forward_epilogue_aux_values = {},
                         bool uses_stream_plan_temporaries = false)
        : steps(std::move(steps)),
          final_outputs(std::move(final_outputs)),
          stream(stream),
          output_materializations(std::move(output_materializations)),
          retained_forward_values(std::move(retained_forward_values)),
          retained_forward_epilogue_aux_values(std::move(retained_forward_epilogue_aux_values)),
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
    }

    void run();
    void run(const std::unordered_map<std::string, float>& runtime_scalars);
    void runOn(Stream& run_stream) const;
    void runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const;

    // The plan's temporaries live in its stamping stream's PlanTemporaryArena, which the stream's other plans reuse,
    // so it runs only on that stream.
    [[nodiscard]] bool usesStreamPlanTemporaries() const { return uses_stream_plan_temporaries; }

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

    [[nodiscard]] std::vector<std::string> stageKindNames() const {
        std::vector<std::string> out;
        out.reserve(steps.size());
        for (const StampedExecutionStage& step : steps) {
            out.push_back(stampedStageKindName(step.kind));
        }
        return out;
    }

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
            } else if (StampedRmsNorm* const rms_norm = step.stageAs<StampedRmsNorm>(); rms_norm != nullptr) {
                diagnostic = rms_norm->packedRowConsumerDiagnostic();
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

    [[nodiscard]] bool hasRetainedForwardEpilogueAux(uint32_t logical_node_index) const {
        return retained_forward_epilogue_aux_values.contains(logical_node_index);
    }

    [[nodiscard]] Tensor retainedForwardEpilogueAux(uint32_t logical_node_index) const {
        auto it = retained_forward_epilogue_aux_values.find(logical_node_index);
        if (it == retained_forward_epilogue_aux_values.end()) {
            throw std::runtime_error(
                "StampedExecutionPlan has no retained forward matmul epilogue auxiliary value for logical node " +
                std::to_string(logical_node_index) + ".");
        }
        return it->second;
    }

    [[nodiscard]] const std::unordered_map<uint32_t, Tensor>& retainedForwardEpilogueAuxValues() const {
        return retained_forward_epilogue_aux_values;
    }

    [[nodiscard]] Tensor retainedForwardEpilogueAux(const std::vector<uint8_t>& conditional_branch_path,
                                                    uint32_t logical_node_index) const;

    // Return the exact boolean predicate tensor produced by the real forward
    // conditional at conditional_branch_path. An empty path addresses this
    // plan's root conditional; {0,1}, for example, addresses the conditional in
    // then->else. This is used by backward to replay the branch decision without
    // replaying the predicate computation.
    [[nodiscard]] Tensor retainedConditionalPredicate(const std::vector<uint8_t>& conditional_branch_path) const;

   private:
    friend struct detail::ConditionalGraphCaptureAccess;

    void materializeOutputsOn(Stream& run_stream) const;

    const std::vector<StampedExecutionStage> steps;
    std::unordered_map<std::string, Tensor> final_outputs;
    Stream stream;
    std::vector<StampedOutputMaterialization> output_materializations;
    std::unordered_map<uint32_t, Tensor> retained_forward_values;
    std::unordered_map<uint32_t, Tensor> retained_forward_epilogue_aux_values;
    bool uses_stream_plan_temporaries = false;
    const detail::StampedExecutionSchedule execution_schedule;
};

}  // namespace ThorImplementation

#pragma once

// The softmax stage family: dense softmax through classic cuDNN (stamp-local tensor descriptors in BuiltSoftmax) and
// ragged softmax through CudnnRaggedSoftmax (Utilities/TensorOperations/DeepLearning). It holds the compiled payload,
// the built descriptors and the stamped stage. Compiling (EquationCompiler::compileSoftmax), building
// (StampedEquation::buildSoftmax), the stamped stage's definitions, the stamp functions and the payload's answers are
// SoftmaxStage.cpp.

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <cudnn.h>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnRaggedSoftmax.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

struct CompiledSoftmax : public CompiledStagePayload {
    const cudnnSoftmaxAlgorithm_t algorithm;
    const cudnnSoftmaxMode_t mode;
    const DataType input_dtype;
    const DataType output_dtype;
    const bool backward;
    const uint32_t ragged_offsets_input_slot;
    const uint64_t ragged_batch_size;
    const uint64_t ragged_max_active_values;
    const uint64_t ragged_elements_per_value;

    [[nodiscard]] bool isRagged() const noexcept { return ragged_offsets_input_slot != UINT32_MAX; }
    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return isRagged() ? RaggedPartitionRequirement::HOST_EXTENT : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledSoftmax& other) const = default;

    CompiledSoftmax(cudnnSoftmaxAlgorithm_t algorithm,
                    cudnnSoftmaxMode_t mode,
                    DataType input_dtype,
                    DataType output_dtype,
                    bool backward = false,
                    uint32_t ragged_offsets_input_slot = UINT32_MAX,
                    uint64_t ragged_batch_size = 0,
                    uint64_t ragged_max_active_values = 0,
                    uint64_t ragged_elements_per_value = 0)
        : algorithm(algorithm),
          mode(mode),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          backward(backward),
          ragged_offsets_input_slot(ragged_offsets_input_slot),
          ragged_batch_size(ragged_batch_size),
          ragged_max_active_values(ragged_max_active_values),
          ragged_elements_per_value(ragged_elements_per_value) {}

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
};

/**
 * Stamp-local classic-cuDNN softmax execution state.
 *
 * Tensor descriptors are mutable backend objects and therefore may not be
 * process-global or shared across independently executable stamps. Immutable
 * algorithm/mode/dtype metadata remains on CompiledSoftmax.
 */
struct BuiltSoftmax final : AcceleratorBackendLocalExecutionStateTag {
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;

    BuiltSoftmax() = default;

    ~BuiltSoftmax() {
        if (x_desc)
            cudnnDestroyTensorDescriptor(x_desc);
        if (y_desc)
            cudnnDestroyTensorDescriptor(y_desc);
    }

    BuiltSoftmax(const BuiltSoftmax&) = delete;
    BuiltSoftmax& operator=(const BuiltSoftmax&) = delete;
    BuiltSoftmax(BuiltSoftmax&&) = delete;
    BuiltSoftmax& operator=(BuiltSoftmax&&) = delete;
};

class StampedSoftmax final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Softmax;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Softmax;
    }

    void run();
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                   std::unique_ptr<BuiltSoftmax> built,
                   const Tensor& input,
                   const Tensor& output,
                   const Stream& stream);
    StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                   CudnnRaggedSoftmaxExecutionState ragged_state,
                   const Tensor& input,
                   const Tensor& output,
                   const Tensor& row_partition_offsets,
                   const Stream& stream);
    StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                   CudnnRaggedSoftmaxExecutionState ragged_state,
                   const Tensor& y,
                   const Tensor& dy,
                   const Tensor& dx,
                   const Tensor& row_partition_offsets,
                   const Stream& stream);

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        const char* algorithm = compiled_softmax->algorithm == CUDNN_SOFTMAX_LOG    ? "log"
                                : compiled_softmax->algorithm == CUDNN_SOFTMAX_FAST ? "fast"
                                                                                     : "accurate";
        diagnostic.detail = std::string(grad_output.has_value() ? "softmax backward " : "softmax ") + algorithm +
                            (compiled_softmax->mode == CUDNN_SOFTMAX_MODE_CHANNEL ? ", channel" : ", instance");
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("input", input));
        if (grad_output.has_value())
            diagnostic.reads.push_back(detail::stageTensorDiagnostic("grad_output", grad_output.value()));
        diagnostic.writes.push_back(detail::stageTensorDiagnostic("output", output));
        return diagnostic;
    }

   private:
    const std::shared_ptr<CompiledSoftmax> compiled_softmax;
    const std::unique_ptr<BuiltSoftmax> built_softmax;
    mutable std::optional<CudnnRaggedSoftmaxExecutionState> ragged_state;
    mutable Tensor input;
    std::optional<Tensor> grad_output;
    std::optional<Tensor> row_partition_offsets;
    Tensor output;
    Stream stream;

    const float alpha_1 = 1.0f;
    const float beta_0 = 0.0f;
    const void* alpha = &alpha_1;
    const void* beta = &beta_0;
};

}  // namespace ThorImplementation

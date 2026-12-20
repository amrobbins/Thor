#pragma once

// The segmented stage family: the segmented reduction (segment sum / mean / min / max over a ragged row partition) and
// the segmented broadcast (each segment's value written to its rows), with their compiled payloads and stamped stages.
// The kernels are reached through Utilities/TensorOperations/Reduction/SegmentedReducer.{h,cpp} and
// SegmentedBroadcastKernel.{h,cu}; compiling (EquationCompiler::compileSegmentedReduction, compileSegmentedBroadcast),
// the stamped stages' definitions, the stamp functions and the payloads' answers are SegmentedStage.cpp.

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"
#include "Utilities/TensorOperations/Reduction/ReductionTypes.h"
#include "Utilities/TensorOperations/Reduction/SegmentedReducer.h"

namespace ThorImplementation {

struct CompiledSegmentedReduction : public CompiledStagePayload {
    ExprOp op = ExprOp::SEGMENTED_REDUCE_SUM;
    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t elements_per_value = 1;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    bool operator==(const CompiledSegmentedReduction& other) const = default;

    CompiledSegmentedReduction(ExprOp op,
                               DataType input_dtype,
                               DataType output_dtype,
                               DataType offset_dtype,
                               uint64_t elements_per_value)
        : op(op),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype),
          elements_per_value(elements_per_value) {}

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

struct CompiledSegmentedBroadcast : public CompiledStagePayload {
    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType offset_dtype = DataType::UINT32;
    uint64_t max_output_values = 0;
    uint64_t elements_per_value = 1;
    bool normalize_by_segment_length = false;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return RaggedPartitionRequirement::DEVICE_OFFSETS;
    }

    bool operator==(const CompiledSegmentedBroadcast& other) const = default;

    CompiledSegmentedBroadcast(DataType input_dtype,
                               DataType output_dtype,
                               DataType offset_dtype,
                               uint64_t max_output_values,
                               uint64_t elements_per_value,
                               bool normalize_by_segment_length)
        : input_dtype(input_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype),
          max_output_values(max_output_values),
          elements_per_value(elements_per_value),
          normalize_by_segment_length(normalize_by_segment_length) {}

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

class StampedSegmentedReduction final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::SegmentedReduction;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Reduction;
    }

    void run();
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    StampedSegmentedReduction(std::shared_ptr<CompiledSegmentedReduction> compiled,
                              const Tensor& input,
                              const Tensor& output,
                              const Tensor& segment_offsets,
                              const Stream& stream);

    // A training segment min / max keeps its winners for its backward, with no change to the reducers: the forward
    // then runs SegmentedArgReducer (packed winner indices row x D + component) and launchSegmentedMinMaxWinnerValues
    // writes each output from its winner, and the backward reads those indices instead of reducing the input again.
    // The values are the VALUE reduction's (where -0 ties +0 the lowest index's sign). True when this reduction is the
    // min / max of exactly `backward_input` under `backward_offsets`, with winner indices of `index_dtype`.
    [[nodiscard]] bool canProvideWinnerIndicesFor(ArgReductionOp backward_op,
                                                  const Tensor& backward_input,
                                                  const Tensor& backward_offsets,
                                                  DataType index_dtype) const;
    // A placement-time transition (it stamps the ARG reduction and allocates the indices); idempotent.
    [[nodiscard]] Tensor retainWinnerIndicesForBackward(DataType index_dtype);
    [[nodiscard]] bool retainsWinnerIndices() const noexcept { return segmented_arg_reduction != nullptr; }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "segmented reduction " + opName(compiled_segmented_reduction->op);
        detail::addStageTensor(diagnostic.reads, "input", input);
        detail::addStageTensor(diagnostic.reads, "offsets", segment_offsets);
        detail::addStageTensor(diagnostic.writes, "output", output);
        detail::addStageTensor(diagnostic.writes, "winner_indices", winner_indices);
        return diagnostic;
    }

   private:
    const std::shared_ptr<CompiledSegmentedReduction> compiled_segmented_reduction;
    const Tensor input;
    const Tensor segment_offsets;
    mutable Tensor output;
    // Exactly one runs: the value reduction, or (once a backward keeps the winners) the ARG reduction and the values
    // from its winners.
    std::shared_ptr<StampedSegmentedReducer> cub_segmented_reduction;
    std::shared_ptr<StampedSegmentedArgReducer> segmented_arg_reduction;
    std::optional<Tensor> winner_indices;
    Stream stream;
};

class StampedSegmentedBroadcast final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::SegmentedBroadcast;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    void run();
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    StampedSegmentedBroadcast(std::shared_ptr<CompiledSegmentedBroadcast> compiled,
                              const Tensor& per_segment_values,
                              const Tensor& segment_offsets,
                              const Tensor& output,
                              const Stream& stream);

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "segmented broadcast";
        detail::addStageTensor(diagnostic.reads, "values", per_segment_values);
        detail::addStageTensor(diagnostic.reads, "offsets", segment_offsets);
        detail::addStageTensor(diagnostic.writes, "output", output);
        return diagnostic;
    }

   private:
    const std::shared_ptr<CompiledSegmentedBroadcast> compiled_segmented_broadcast;
    const Tensor per_segment_values;
    const Tensor segment_offsets;
    mutable Tensor output;
    Stream stream;
};

}  // namespace ThorImplementation

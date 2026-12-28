#pragma once

// The scan stage family: the scan and the min/max scan's backward, with their compiled payloads and stamped stages.
// The kernels are Utilities/TensorOperations/Scan/{SegmentedScan,ScanMinMaxBackward}.{h,cu}; compiling
// (EquationCompiler::compileScan, compileScanMinMaxBackward), the stamped stages' definitions, the stamp functions and
// the payloads' answers are ScanStage.cpp.

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"
#include "Utilities/TensorOperations/Scan/ScanMinMaxBackward.h"
#include "Utilities/TensorOperations/Scan/SegmentedScan.h"

namespace ThorImplementation {

struct CompiledScan : public CompiledStagePayload {
    const ScanOp op;
    const ScanMode mode;
    const uint64_t axis;
    const bool reverse;
    const bool segmented_by_offsets;
    const DataType input_dtype;
    const DataType output_dtype;
    const std::optional<DataType> offset_dtype;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return segmented_by_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledScan& other) const = default;

    CompiledScan(ScanOp op,
                 ScanMode mode,
                 uint64_t axis,
                 bool reverse,
                 bool segmented_by_offsets,
                 DataType input_dtype,
                 DataType output_dtype,
                 std::optional<DataType> offset_dtype = std::nullopt)
        : op(op),
          mode(mode),
          axis(axis),
          reverse(reverse),
          segmented_by_offsets(segmented_by_offsets),
          input_dtype(input_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype) {}

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
};

struct CompiledScanMinMaxBackward : public CompiledStagePayload {
    const ScanOp value_op;
    const ScanMode mode;
    const uint64_t axis;
    const bool reverse;
    const bool segmented_by_offsets;
    const DataType input_dtype;
    const DataType grad_output_dtype;
    const DataType output_dtype;
    const std::optional<DataType> offset_dtype;

    [[nodiscard]] constexpr RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return segmented_by_offsets ? RaggedPartitionRequirement::DEVICE_OFFSETS : RaggedPartitionRequirement::NONE;
    }

    bool operator==(const CompiledScanMinMaxBackward& other) const = default;

    CompiledScanMinMaxBackward(ScanOp value_op,
                               ScanMode mode,
                               uint64_t axis,
                               bool reverse,
                               bool segmented_by_offsets,
                               DataType input_dtype,
                               DataType grad_output_dtype,
                               DataType output_dtype,
                               std::optional<DataType> offset_dtype = std::nullopt)
        : value_op(value_op),
          mode(mode),
          axis(axis),
          reverse(reverse),
          segmented_by_offsets(segmented_by_offsets),
          input_dtype(input_dtype),
          grad_output_dtype(grad_output_dtype),
          output_dtype(output_dtype),
          offset_dtype(offset_dtype) {}

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
};

// The scan kernel's op for an Expression scan op.
[[nodiscard]] SegmentedScanOp segmentedScanOpFor(ScanOp op);

class StampedScan final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Scan;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    void run();
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    Tensor getValueOutputTensor() const { return value_output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalElementCount(uint64_t valid_example_count = 0) const noexcept;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    StampedScan(std::shared_ptr<CompiledScan> compiled,
                const Tensor& input,
                const Tensor& output,
                const Stream& stream,
                std::optional<Tensor> segment_offsets = std::nullopt,
                std::optional<Tensor> value_output = std::nullopt);

   private:
    const std::shared_ptr<CompiledScan> compiled_scan;
    const Tensor input;
    mutable Tensor output;
    mutable Tensor value_output;
    const std::optional<Tensor> segment_offsets;
    bool has_value_output = false;
    Stream stream;
    std::shared_ptr<const SegmentedScan> segmented_scan;  // Thor's scan kernel, which runs every scan
};

class StampedScanMinMaxBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::ScanMinMaxBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    void run();
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    StampedScanMinMaxBackward(std::shared_ptr<CompiledScanMinMaxBackward> compiled,
                              const Tensor& input,
                              const Tensor& grad_output,
                              const Tensor& output,
                              const Stream& stream,
                              std::optional<Tensor> segment_offsets = std::nullopt);

   private:
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalElementCount(uint64_t valid_example_count) const noexcept;

    const std::shared_ptr<CompiledScanMinMaxBackward> compiled_scan_minmax_backward;
    const Tensor input;
    const Tensor grad_output;
    Tensor output;
    const std::optional<Tensor> segment_offsets;
    Stream stream;
    std::shared_ptr<const ScanMinMaxBackward> backward;  // Thor's fused kernel: x and dy in, dx out
};

}  // namespace ThorImplementation

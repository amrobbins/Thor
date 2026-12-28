#pragma once

// The TAKE_ALONG_AXIS_BACKWARD stage: its compiled payload and its stamped stage. The kernel is
// TakeAlongAxisBackwardKernel.{h,cu}; compiling (EquationCompiler::compileTakeAlongAxisBackward), the stamped stage's
// definitions, the stamp function and the payload's answers are TakeAlongAxisBackwardStage.cpp.

#include <cstdint>
#include <memory>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/Expression/TakeAlongAxisBackwardKernel.h"

namespace ThorImplementation {

// Stage inputs: the gradient (0) and the indices (1), both in the indices' dims. One output: the gathered input's
// gradient, the indices' dims with the gather axis replaced by source_length.
struct CompiledTakeAlongAxisBackward : public CompiledStagePayload {
    // The node's reduction_axes: the gather axis, with none or UINT64_MAX the last axis.
    std::vector<uint64_t> gather_axes;
    uint64_t source_length = 0;
    DataType grad_dtype = DataType::FP32;
    DataType index_dtype = DataType::UINT32;
    DataType output_dtype = DataType::FP32;

    bool operator==(const CompiledTakeAlongAxisBackward& other) const = default;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;

    // The kernel's geometry for indices of these dims.
    [[nodiscard]] TakeAlongAxisBackwardGeometry geometryFor(const std::vector<uint64_t>& indices_dims) const;
};

class StampedTakeAlongAxisBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::TakeAlongAxisBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;
    // The plan binds a stage it runs on its own stream to that stream's scratch (StageScratch).
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("take_along_axis_backward_graph_capture"); }

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }

    StampedTakeAlongAxisBackward(std::shared_ptr<CompiledTakeAlongAxisBackward> compiled,
                                 const Tensor& grad,
                                 const Tensor& indices,
                                 const Tensor& output,
                                 const Stream& stream);

   private:
    const std::shared_ptr<CompiledTakeAlongAxisBackward> compiled_take_along_axis_backward;
    const Tensor grad;
    const Tensor indices;
    mutable Tensor output;
    TakeAlongAxisBackwardGeometry geometry;
    Stream stream;
    // The kernel's scratch (takeAlongAxisBackwardScratchBytes): the per-entry FP32 sums of its fiber walk into a result
    // narrower than FP32. Empty for every other launch.
    mutable StageScratch workspace;
};

}  // namespace ThorImplementation

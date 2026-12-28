#pragma once

// The upsampling stage, an UPSAMPLE's or an UPSAMPLE_BACKWARD's: its compiled payload and its stamped stage. The kernels
// are Thor's (Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h); compiling (EquationCompiler::compileUpsampling),
// the stamped stage's definitions, the stamp function and the payload's answers are UpsamplingStage.cpp. An upsampling
// that only repeats its input is no such stage but a broadcast (GeneralFormLowering.h).

#include <cstdint>
#include <memory>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/StageFusion.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h"

namespace ThorImplementation {

// One stage input: a forward's x, [N, spatial..., C], or a backward's gradient of the output. One output: y, or the
// input's gradient.
struct CompiledUpsampling : public CompiledStagePayload {
    bool backward = false;
    UpsamplingKind upsampling_kind = UpsamplingKind::Nearest;
    bool align_corners = false;
    // One of the two, one entry a spatial axis, outermost first (the node's upsample_* fields).
    std::vector<uint64_t> scale, size;
    // A backward's: the forward input's dims (the node's fill_dims).
    std::vector<uint64_t> input_dims;
    // A forward's x and y; a backward's dy and dx.
    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;

    bool operator==(const CompiledUpsampling& other) const = default;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;

    // The kernels' shape for an x and a y of these dims.
    [[nodiscard]] UpsamplingShape shapeFor(const std::vector<uint64_t>& x_dims, const std::vector<uint64_t>& y_dims, bool aligned) const;
};

class StampedUpsampling final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Upsampling;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    Tensor getOutputTensor() const { return output; }

    // Its kernel, fused with what reads its output, and a nearest backward with what makes its input too. The stamped stage's
    // to give: a slot is by its tensors' alignment.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;

    // The tensors it reads and writes. A stage that does not say keeps its neighbours in the plan apart too: it might read
    // what they write (NetworkKernelFusion).
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    // input: a forward's x, a backward's dy.
    StampedUpsampling(std::shared_ptr<CompiledUpsampling> compiled, const Tensor& input, const Tensor& output, const Stream& stream);

   private:
    const std::shared_ptr<CompiledUpsampling> compiled_upsampling;
    const Tensor input;
    mutable Tensor output;
    Stream stream;
    std::shared_ptr<UpsamplingForwardKernel> forward_kernel;
    std::shared_ptr<UpsamplingBackwardKernel> backward_kernel;
};

}  // namespace ThorImplementation

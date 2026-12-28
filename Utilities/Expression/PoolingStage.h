#pragma once

// The pooling stage, a POOL's or a POOL_BACKWARD's: its compiled payload and its stamped stage. The kernels are Thor's
// (Utilities/TensorOperations/DeepLearning/PoolingKernels.h); compiling (EquationCompiler::compilePooling), the stamped
// stage's definitions, the stamp function and the payload's answers are PoolingStage.cpp.

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/StageFusion.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/DeepLearning/PoolingKernels.h"

namespace ThorImplementation {

// A forward's stage input: x (0), [N, spatial..., C]. A backward's: the output's gradient (0) and, for a maximum, what
// tells where each maximum is (1): the forward's x where no two windows share a position, the places the forward kept
// where they do. One output: y, or the input's gradient.
struct CompiledPooling : public CompiledStagePayload {
    bool backward = false;
    bool average = false;
    // One entry a spatial axis, outermost first (the node's pool_* fields).
    std::vector<uint64_t> window, stride, padding_before, padding_after;
    // A backward's: the forward input's dims (the node's fill_dims).
    std::vector<uint64_t> input_dims;
    // A forward's x and y; a backward's dy and dx.
    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    // A maximum's backward: the type of what locates its maxima, x's or the kept places' (poolPlacesDType).
    std::optional<DataType> locator_dtype;
    // A forward that keeps each maximum's place beside y, and the node of the forward expression they are kept for
    // (the node's pool_keeps_places and pool_places_node).
    bool keep_places = false;
    uint32_t places_node = UINT32_MAX;

    bool operator==(const CompiledPooling& other) const = default;

    // A maximum whose windows share positions: its backward reads kept places and not x.
    [[nodiscard]] bool overlappingMaximum() const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;

    // The kernels' shape for an x and a y of these dims: every type the forward's, or every one the backward's with
    // x's where it is read.
    [[nodiscard]] PoolingShape shapeFor(const std::vector<uint64_t>& x_dims, const std::vector<uint64_t>& y_dims, bool aligned) const;
};

class StampedPooling final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Pooling;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }

    // Its kernel, fused with what reads its output and, where a thread alone reads an element of its input, with what makes
    // that (PoolingForwardKernel::fusable, PoolingBackwardKernel::fusable). The stamped stage's to give: a slot is by its
    // tensors' alignment. The places a forward keeps are the stage's own, after its output.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    [[nodiscard]] std::vector<Tensor> alsoWrites() const override;

    Tensor getOutputTensor() const { return output; }
    // A forward's kept places (poolPlacesDType, y's dims), where it keeps them.
    [[nodiscard]] std::optional<Tensor> getPlacesTensor() const { return compiled_pooling->backward ? std::nullopt : places; }

    // input: a forward's x, a backward's dy. locator: a maximum's backward's x or kept places.
    StampedPooling(std::shared_ptr<CompiledPooling> compiled,
                   const Tensor& input,
                   const std::optional<Tensor>& locator,
                   const Tensor& output,
                   const Stream& stream);

   private:
    const std::shared_ptr<CompiledPooling> compiled_pooling;
    const Tensor input;
    // A backward's x where its kernel reads it.
    std::optional<Tensor> forward_input;
    // A forward's own tensor where it keeps them; a backward's, the forward's.
    std::optional<Tensor> places;
    mutable Tensor output;
    Stream stream;
    std::shared_ptr<PoolingForwardKernel> forward_kernel;
    std::shared_ptr<PoolingBackwardKernel> backward_kernel;
};

}  // namespace ThorImplementation

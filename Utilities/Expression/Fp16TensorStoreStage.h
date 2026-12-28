#pragma once

// The stamped store of a tensor-scaled FP16 copy (Fp16TensorScale.h, Fp16TensorStore.h): the Fp8BlockStore stage of a
// quantization whose element type is FP16 (CompiledFp8BlockStore::tensorScaledFp16; the planner's routes are shared with
// the FP8 block store, Fp16TensorRoutes.h). One launch a run writes the copy and its scale; the tensor's state (the next
// write's exponent, and the blocks' amaxes of the write in progress) is the stage's own and lasts as long as it does.
// Its first run is made twice, so that the first copy is under its own values' exponent (a run later is under the
// exponent the run before it found).

#include <memory>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Fp16TensorStore.h"
#include "Utilities/Expression/StampedStage.h"

namespace ThorImplementation {

class StampedFp16TensorStore final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Fp16TensorStore;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    uint32_t gpuNum() const override { return input.getPlacement().getDeviceNum(); }

    // input: the matrix (FP32, BF16 or FP16); copy: FP16, of its elements; scale: UINT32, Fp16TensorScale::kScaleElements.
    StampedFp16TensorStore(Tensor input, Tensor copy, Tensor scale, const Stream& stream);

    // The next run stores under its own values' exponent again (two passes): for values that do not continue the last
    // run's (weights loaded).
    void valuesReplaced() const { written = false; }

   private:
    Tensor input;
    mutable Tensor copy;
    mutable Tensor scale;
    mutable Tensor state;
    std::shared_ptr<const Fp16TensorStoreKernel> kernel;
    Stream stream;
    mutable bool written = false;
};

}  // namespace ThorImplementation

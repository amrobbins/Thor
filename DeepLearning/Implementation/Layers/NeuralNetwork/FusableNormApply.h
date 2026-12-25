#pragma once

// How a normalization layer on BatchNormKernels takes part in fusing (OwnKernels.h). Forward and backward end in an apply: the
// launches before it leave it a few coefficients a channel, then it makes y from x, or dx from x and dy, and those. The
// applies are given to be fused. What comes before is not: the forward's statistics and the backward's sums read all of x
// and dy before the first element of a result is known. So a kernel that makes dy stays apart, and one that makes x too,
// but for a forward on running statistics, which has no statistics to make.

#include "DeepLearning/Implementation/Layers/OwnKernels.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace ThorImplementation {

class BatchNormEpilogueKernels;

class FusableNormApply : public OwnKernels {
   public:
    [[nodiscard]] std::vector<Launch> ownLaunchesIn(LayerPass pass) final;
    [[nodiscard]] Stream ownKernelsStream() const final { return normIn(LayerPass::Evaluation).value().stream; }
    [[nodiscard]] std::vector<Layer*> layersReadingOwnOutput(LayerPass pass, const Tensor& output) const final;
    [[nodiscard]] bool ownBackwardMayRead(const Tensor& tensor) const final;
    void setOwnKernelFusion(LayerPass pass, std::shared_ptr<const PlanFusion> fusion) final;
    void kernelFusionDone() final;
    [[nodiscard]] uint64_t ownKernelsGeneration() const final { return changes_; }

   protected:
    // What the layer launches in a pass, as it is compiled.
    struct NormInPass {
        const BatchNormKernelPlan* plan = nullptr;
        const BatchNormEpilogueKernels* epilogue = nullptr;  // null: no activation
        std::vector<Tensor> rows;                            // the apply reads: x, or x and dy
        Tensor result;                                       // and writes: y, or dx
        std::vector<Tensor> read_before, written_before;     // by the launches before it, beside the coefficients
        StageScratch workspace;
        Stream stream;
        std::optional<Layer*> next;  // where the result goes: the next layer, or the previous one
    };
    // Nothing where the layer takes no part in fusing: several connections, or no kernels of its own, or no gradient of x.
    [[nodiscard]] virtual std::optional<NormInPass> normIn(LayerPass pass) const = 0;

    // The layer has compiled: nothing is fused until NetworkKernelFusion says so again.
    void normCompiled();
    // Its gradients have been given other tensors.
    void normGradientsChanged() { ++changes_; }
    // Whether the pass's apply is in a fused kernel. The layer then launches that at the apply's turn: it is, where the kernel
    // is to run here.
    [[nodiscard]] bool applyIsFused(LayerPass pass) const;
    void launchFusedApply(LayerPass pass, Stream& stream) const;

   private:
    std::map<LayerPass, std::shared_ptr<const PlanFusion>> fusions_;
    uint64_t changes_ = 0;
};

}  // namespace ThorImplementation

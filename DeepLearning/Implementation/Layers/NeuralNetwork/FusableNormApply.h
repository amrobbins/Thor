#pragma once

// How a normalization layer on BatchNormKernels takes part in fusing (OwnKernels.h). A pass is three launches: the sums over the
// rows (the forward's statistics of x; the backward's sums of dy, which read x too), what finishes them into a few
// coefficients a channel, and an apply, which makes y from x, or dx from x and dy, and those. The sums and the apply are given to
// be fused. They are two kernels whatever is fused, for the sums read all of x or dy before the first element of a result is known:
// a kernel that makes x or dy is fused with the sums, and stores it for the apply; one that reads y or dx with the apply. A
// forward on running statistics sums nothing: what makes x is then fused with the apply.

#include "DeepLearning/Implementation/Layers/OwnKernels.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include <cstddef>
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
        bool sums = true;                                    // the rows are summed first
        std::vector<Tensor> read_by_sums;                    // a backward's, beside the rows: gamma, beta, the saved mean and 1 / std
        std::vector<Tensor> read_before, written_before;     // by what finishes them, beside the partials and the coefficients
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
    // Whether the pass's sums, or its apply, are in a fused kernel. The layer then launches that at their turn: it is, where
    // the kernel is to run here. (A batch that the layer does not sum launches the fused sums too: the kernel makes x.)
    [[nodiscard]] bool sumsAreFused(LayerPass pass) const;
    void launchFusedSums(LayerPass pass, Stream& stream) const;
    [[nodiscard]] bool applyIsFused(LayerPass pass) const;
    void launchFusedApply(LayerPass pass, Stream& stream) const;

   private:
    [[nodiscard]] bool isFused(LayerPass pass, size_t launch) const;
    void launchFused(LayerPass pass, size_t launch, Stream& stream) const;
    std::map<LayerPass, std::shared_ptr<const PlanFusion>> fusions_;
    uint64_t changes_ = 0;
};

}  // namespace ThorImplementation

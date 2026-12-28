#pragma once

// A layer that launches its kernels itself, with no stamped plan, and gives some of them to be fused with other layers'
// (NetworkKernelFusion): a fanout's sum of gradients, a normalization's apply, an input's part of a concatenation, a split, a dropout. (An expression layer's plan is asked for
// its stages.)

#include "DeepLearning/Implementation/Layers/MemoryTimeline.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/PlanFusion.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ThorImplementation {

class Layer;

// A layer runs in three passes, each fused by itself: the forward in training, which may be another than the one in
// validation and inference, and the backward.
enum class LayerPass { Training, Evaluation, Backward };

class OwnKernels {
   public:
    struct Launch {
        std::vector<Tensor> reads, writes;
        std::shared_ptr<const StageFusionOffer> offer;  // its kernel in the stitcher's form; null: it is not to be fused
        // Where it reads or writes part of a tensor, the memory it uses, as much as its part has. Empty: all of those tensors'.
        std::vector<MemoryTimeline::Use> read_parts, written_parts;
    };
    virtual ~OwnKernels() = default;

    // What the layer launches in the pass, in order, on ownKernelsStream(). Empty: nothing, or it takes no part in fusing as
    // it is (with several connections). The offers' tensors stay where they are until the next kernelFusionDone().
    [[nodiscard]] virtual std::vector<Launch> ownLaunchesIn(LayerPass pass) = 0;
    [[nodiscard]] virtual Stream ownKernelsStream() const = 0;
    [[nodiscard]] virtual std::string ownKernelsLabel() const = 0;
    // The layers that what it writes for another layer goes to.
    [[nodiscard]] virtual std::vector<Layer*> layersReadingOwnOutput(LayerPass pass, const Tensor& output) const = 0;
    // Whether its backward reads a tensor of the training forward, or may.
    [[nodiscard]] virtual bool ownBackwardMayRead(const Tensor& tensor) const = 0;

    // From now on the pass runs as `fusion` says, a plan of those launches (null: by itself).
    virtual void setOwnKernelFusion(LayerPass pass, std::shared_ptr<const PlanFusion> fusion) = 0;
    // Every pass has been fused: memory that was only for an offer can go.
    virtual void kernelFusionDone() {}
    // Counts the changes of its launches after it has compiled: what was fused is then fused again.
    [[nodiscard]] virtual uint64_t ownKernelsGeneration() const { return 0; }
};

}  // namespace ThorImplementation

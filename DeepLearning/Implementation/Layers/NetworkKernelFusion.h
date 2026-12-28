#pragma once

// Fuses a placed network's JIT kernels across its layers' stamped plans, by the kernel stitcher (StitchedKernels.h):
// [conv] [add] [relu], three layers, run as one kernel, and so do the gradient of x of a convolution, its sum with the
// gradient of a skip (TensorFanout's) and the gradient of the activation before them.
// Design: plans/Thor_Fusion_Sockets_Design_2026-12-22.md.
//
// After every layer has compiled, each kind of pass the placement runs is fused by itself (CustomLayer::Pass): a layer
// may run another plan in validation than in training, what must be stored differs, and the backward goes the other way.
//
//   1. A stage whose kernel is on offer (StageFusionOffer) joins the group of a stage before it where the stitcher takes
//      the two as one kernel. A group is so a chain: each kernel reads what the one before it writes. Of two stages it
//      could join, it joins the one with the most stages before it (of an add, the block's branch rather than its skip,
//      which has left the cache). Where several stages read what a stage writes, one of them can join it: in a forward the
//      first to run, in a backward the first whose kernel fits, before those that end a group (a sum). The group stores the
//      tensor for the others, unless they are in it too, and they must run after it by the order of the pass.
//      A sum (a bias's gradient, a normalization's) of a tensor that is stored anyway joins only where that is larger than the
//      device's L2: from the cache the reducer's own kernel is as fast or faster (whyNotSummed has what was measured).
//   2. A group is launched at the turn of one of its stages, by that layer, on its stream; at the others' turns nothing is
//      launched. The stages before that one run later than before. All they read is still there: a layer waits on the
//      streams of the layers before it, and a feature tensor is written once a pass. The stages after it run earlier.
//      They join only where all they read is there by then: what the group makes, and what their layer waits for, if that
//      has come before the launching layer starts.
//      A forward's is launched where its last stage was, unless a stage before that reads a temporary of its plan: then it
//      is that one's turn, for the temporary is there at no other. (The kernel that adds a bias to cuDNN's convolution, with
//      the residual sum and the activation after it.)
//      A backward's is launched where its first stage was, before what may write over that one's inputs: the layer's
//      optimizer writes the filter, and a gradient's memory is another's later. What is written earlier than before is
//      written to free memory, which the backward tensor pool sees to (StampedNetwork::poolBackwardTensors). A forward's
//      tensors are in no pool.
//   3. What only the group reads is not written. In a training forward a tensor that a backward reads, or may, is stored.
//   4. A group with a sensitive kernel is timed (StitchedKernels.h), its operands where the network has them: as far back
//      in the cache as what every layer uses, in the order the layers run, puts them (MemoryTimeline). Where its kernels
//      are fastest apart, the layers run as stamped.
//   5. A forward group, or a single kernel, that reads what a convolution of cuDNN's writes may run with it as one graph of
//      cuDNN's (CudnnFusedConvolution.h): the kernels cuDNN has the operations of, from the first; the others run after it. It is
//      timed against the convolution and the group's kernels and runs only where it is faster, at the group's turn, by the same
//      rules as another member.
//
// A convolution's backward is one stage of several kernels. Its gradient of x is fused, and it launches the others itself
// (CompiledStagePayload::onlyFusedOutput). A LayerNorm's or RMSNorm's backward gives its one large kernel,
// which makes the gradient of x and partial rows of its parameters' gradients, and at its own turn it adds these up
// (restFinishesFused). So does the sum that a bias's gradient is: the kernel that makes what it sums leaves partials
// (StampedReduction::isFusableInRows).
//
// A layer that launches its kernels itself takes part through OwnKernels.h: a fanout's sum, a normalization's sums and its
// apply, an input's part of a concatenation, a split, a dropout.
//
// Launching later is safe from the next batch too: a batch begins once every processing stream has finished the one
// before (StampedNetwork::joinProcessingDataStreams).
//
// THOR_EXPRESSION_PLAN_AUDIT reports every group, and why a kernel that is on offer did not join the one before it.
// KernelFusionCensus.h: the same of every tensor between two launches, on offer or not, with its bytes.

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/KernelFusionCensus.h"
#include "DeepLearning/Implementation/Layers/MemoryTimeline.h"
#include "DeepLearning/Implementation/Layers/OwnKernels.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {

// While one is alive, networks placed in the process are fused as on a device with an L2 of so many bytes (1. above: which
// sums join a kernel). For tests, whose tensors would all fit the cache there is.
class ScopedCacheForFusion final {
   public:
    explicit ScopedCacheForFusion(uint64_t bytes);
    ~ScopedCacheForFusion();
    ScopedCacheForFusion(const ScopedCacheForFusion&) = delete;
    ScopedCacheForFusion& operator=(const ScopedCacheForFusion&) = delete;

    [[nodiscard]] static uint64_t bytes(int device_num);

   private:
    std::optional<uint64_t> previous_;
};

class NetworkKernelFusion {
   public:
    // A tensor a layer waits for before it starts.
    struct Awaited {
        Tensor tensor;
        std::vector<size_t> written_by;  // the layers (indexes in the network) that write it, or hand it on
    };
    // A layer of the network. For one that is no expression layer, the memory its kernels use in a forward and in a
    // backward (empty where it has none, as a reshape): an expression layer's plans say it.
    struct NetworkLayer {
        Layer* layer = nullptr;
        std::string name;  // its type's
        std::vector<MemoryTimeline::Use> forward, backward;
        std::vector<Awaited> features;   // that its forward waits for
        std::vector<Awaited> gradients;  // that its backward waits for
        bool loads = false;              // its forward puts a batch in one of the network's inputs
    };
    // What a group reads that it does not make.
    struct Operand {
        uint64_t bytes = 0;
        std::optional<uint64_t> since;  // of other memory used since its last use; none: too much for it to be in the cache
    };
    struct Group {
        CustomLayer::Pass pass = CustomLayer::Pass::Evaluation;
        std::vector<std::string> layers;   // whose stages these are, in order (CustomLayer::diagnosticLabel)
        std::vector<std::string> kernels;  // their labels
        std::vector<Operand> operands;
        std::vector<StitchedKernels::Unit> units;  // what was timed
        size_t launches = 0;               // the kernels that run it
        bool fused = false;                // false: the layers run as stamped
        uint64_t unwritten_bytes = 0;      // of tensors between them that are no longer written
        std::string failure;               // why the group could not be made (also on stderr)
    };

    // A convolution of cuDNN's and the kernels behind it, which cuDNN may run as one graph (5).
    struct Convolution {
        CustomLayer::Pass pass = CustomLayer::Pass::Evaluation;
        std::string layer;                 // whose convolution it is
        std::vector<std::string> kernels;  // the labels of those behind it, a group's or a single one
        size_t in_graph = 0;               // how many of them cuDNN's graph has, from the first
        std::string engine;                // of the graph
        double apart_microseconds = 0.0, graph_microseconds = 0.0;  // the convolution and all of the kernels, both ways
        bool fused = false;                                         // it runs as the graph
        std::string why_not;                                        // there is none
    };

    // network: its layers as they are when it is asked, in the order a forward runs them: always the same layers, compiled
    // under a ScopedKernelFusion, which outlive this. A backward is taken to run them in the opposite order.
    // inference_only: the placement runs no training pass.
    NetworkKernelFusion(std::function<std::vector<NetworkLayer>()> network, bool inference_only);

    // Before each batch. A layer that would compile again in this batch's forward (a parameter frozen, a loss switched
    // off) does so now, while no kernel of the batch has been left to a group yet, and the network is fused again.
    void beforeForward();

    // For reports and tests: the groups of two or more kernels, and what finding, compiling and timing them took.
    [[nodiscard]] const std::vector<Group>& groups() const { return groups_; }
    [[nodiscard]] const std::vector<Convolution>& convolutions() const { return convolutions_; }
    [[nodiscard]] double milliseconds() const { return milliseconds_; }
    // Null where the network was placed with no ScopedKernelFusionCensus alive.
    [[nodiscard]] const KernelFusionCensus* census() const { return census_.has_value() ? &*census_ : nullptr; }

   private:
    void fuse();
    // Returns the pass's launches after `earlier`, those that ran before it.
    MemoryTimeline fusePass(CustomLayer::Pass pass, const std::vector<NetworkLayer>& layers, MemoryTimeline earlier);
    // Of the plans that can be fused: changed since, they are fused again.
    [[nodiscard]] std::vector<uint64_t> generationsNow() const;

    std::function<std::vector<NetworkLayer>()> network_;
    std::vector<CustomLayer*> expressions_;
    std::vector<OwnKernels*> own_kernels_;
    bool inference_only_;
    std::vector<uint64_t> generations_;  // when they were fused
    std::vector<Group> groups_;
    std::vector<Convolution> convolutions_;
    std::optional<KernelFusionCensus> census_;
    double milliseconds_ = 0.0;
};

}  // namespace ThorImplementation

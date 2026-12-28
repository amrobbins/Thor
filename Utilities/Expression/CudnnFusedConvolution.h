#pragma once

// A convolution of cuDNN's and the pointwise kernels behind it (its bias, a skip, an activation), run by cuDNN as one graph:
// the sums are then neither written nor read back, or written once where a backward reads them.
//
// Thor's kernel stitcher makes one kernel of the pointwise ones, but the convolution before them is cuDNN's, whose text it does
// not have. cuDNN takes them as operations into its own kernels instead. Measured on an RTX 5090 at a network's sizes
// (plans/Thor_Broad_JIT_Fusion_Scope_2026-12-26.md), the graph took 0.46 to 1.29 of the time of the two, so it is timed against
// them where the network is placed, and runs only where it is faster.
//
// What the graph writes is compared with what the convolution (proven by Thor's oracle when it was stamped) and the kernels
// write of the same tensors, before it is used. In between the values stay FP32, as they do in a fused kernel.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace ThorImplementation {

class StampedConvolution;

// THOR_CUDNN_FUSED_GRAPH: 0 never, always wherever cuDNN has it, else where it is faster. For tests and bisecting.
enum class CudnnFusedGraph { Never, WhereFaster, Always };
[[nodiscard]] CudnnFusedGraph cudnnFusedGraphSetting();

// While one is alive, it is so whatever the variable says. Scopes nest.
class ScopedCudnnFusedGraph final {
   public:
    explicit ScopedCudnnFusedGraph(CudnnFusedGraph setting);
    ~ScopedCudnnFusedGraph();
    ScopedCudnnFusedGraph(const ScopedCudnnFusedGraph&) = delete;
    ScopedCudnnFusedGraph& operator=(const ScopedCudnnFusedGraph&) = delete;

   private:
    std::optional<CudnnFusedGraph> previous_;
};

// A convolution and the sequence of kernels behind it, as they run now.
struct ConvolutionWithKernels {
    std::shared_ptr<const StampedConvolution> convolution;
    std::string x, w, sums;  // its tensors, by the names the kernels have for them
    const std::vector<FusableKernel>& kernels;
    const StitchedKernels& stitched;  // of `kernels`
    std::set<std::string> stored;     // of what the kernels make and the sums: what something else reads
    // Of what they read, at the convolution's turn; and, of what the kernels read, at theirs.
    StitchedKernels::LastUses last_uses, last_uses_of_kernels;
    const std::unordered_map<std::string, Tensor>& tensors;  // the network's, all of the names
};

struct FusedConvolution {
    // The graph and what of the kernels it does not do, in place of the convolution and the kernels. Null where they run as they
    // do now: why_not, or the times, say why.
    std::shared_ptr<const FusedLaunch> launch;
    size_t kernels = 0;  // how many of them the graph does, from the first
    std::string engine;
    double apart_microseconds = 0.0, graph_microseconds = 0.0;  // the convolution and all of the kernels, both ways
    std::string why_not;
};

// stream: what they are launched on.
[[nodiscard]] FusedConvolution fuseWithConvolution(const ConvolutionWithKernels& of, const Stream& stream);

}  // namespace ThorImplementation

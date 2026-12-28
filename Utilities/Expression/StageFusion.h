#pragma once

// How a compiled stage takes part in fusing: what it answers when it is asked for its kernels in the form the kernel
// stitcher joins (CompiledStagePayload::stageFusion).
//
// Fusing is opt in, and there is one way in for every kernel. A kind of stage whose payload does not override
// stageFusion says no, and nothing it runs is ever joined to another kernel: a kernel's text is only ever edited where
// its author has given it as a KernelSource (KernelStitcher.h), with its ports, its marks and what it is sensitive to.
//   a kernel written by hand   opts in by that override, in its stage's source (CompiledDirectConvNd's is an example), or by
//                              StampedStage::stageFusion where its form is the device's (StampedLayerNormBackward's)
//   an emitted expression      opts in once for all of them: CompiledEquation's override gives any pointwise one, whose
//                              text Thor writes and so knows
// An override may say no to a stage it does not cover, with why: the plan can then be read.
//
// Opting out is explicit too, and wins over any opt in. The stitcher keeps such a kernel by itself (KernelSource::opted_out):
//   a kernel written by hand   its KernelSource says so
//   an emitted expression      Outputs::withoutKernelFusion says so, for the kernels of those outputs

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {

// A tensor a stage reads or writes, in the order of the stage's inputs or outputs.
struct StageFusionTensor {
    std::string tensor;  // its name in the sequence: stages that name the same one are connected
    DataType dtype = DataType::FP32;
    std::vector<uint64_t> dims;
    std::optional<uint64_t> number_at;  // it is read as one INT64 for all elements, the one at this place (StageFusionOffer::Number)
};

struct StageFusion {
    std::vector<FusableKernel> kernels;  // the stage's, in the order it launches them; empty: it is not to be fused
    std::string why_not;                 // where it is not

    [[nodiscard]] static StageFusion no(std::string why) { return {{}, std::move(why)}; }
    [[nodiscard]] bool fusable() const { return !kernels.empty(); }
};

}  // namespace ThorImplementation

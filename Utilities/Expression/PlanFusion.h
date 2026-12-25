#pragma once

// Fusing across stamped plans: what a plan keeps so that its stages' kernels can be fused with other plans' (a layer's
// with the next one's), and what it then launches in their place. The network's pass that decides it is
// NetworkKernelFusion (DeepLearning/Implementation/Layers).

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/StageFusion.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ThorImplementation {

struct CompiledExecutionStage;
class StampedStage;

// THOR_KERNEL_FUSION=0 turns fusing across plans off in the process, whatever a network's setting is
// (Network::setKernelFusionEnabled): a reference for tests and for bisecting.
[[nodiscard]] bool kernelFusionAllowed();

// While alive with `enabled`, the plans stamped on this thread keep their stages' offers. Scopes nest.
class ScopedKernelFusion final {
   public:
    explicit ScopedKernelFusion(bool enabled);
    ~ScopedKernelFusion();
    ScopedKernelFusion(const ScopedKernelFusion&) = delete;
    ScopedKernelFusion& operator=(const ScopedKernelFusion&) = delete;

    [[nodiscard]] static bool active();

   private:
    bool previous_;
};

// A stamped stage with the tensors it was stamped on: what asking it for its kernels takes. A stage has one where every
// input and output of it is a dense tensor of its GPU and its stamp is one launch of its own. Or a kernel that a layer
// launches itself (OwnKernels.h), which no plan stamped.
struct StageFusionOffer {
    std::shared_ptr<const CompiledExecutionStage> stage;
    std::shared_ptr<const StampedStage> stamped;  // null for a layer's own
    // A layer's own kernel that its author wrote: gives it, as a stage's stageFusion does. There is no stage then.
    std::function<StageFusion(const std::vector<StageFusionTensor>& reads, const std::vector<StageFusionTensor>& writes)> own_kernel;
    std::vector<Tensor> inputs, outputs;
    // One of the inputs, or of the outputs its kernels write (fusedOutputs), is a temporary of its plan, whose memory other stages, and the stream's other
    // plans, reuse: the stage cannot read or write it elsewhere than where it stands.
    bool reads_plan_temporary = false, writes_plan_temporary = false;
    // It is fused only with a stage of its own plan (StampedExecutionPlan::fuseReductions): a reduction.
    bool within_plan = false;
    // Of a stage with one output, which is none of its plan's: the one stage that reads it. Null for any other. Of the same
    // compiled plan as `stage`, which keeps it.
    const CompiledExecutionStage* only_reader = nullptr;
    // The expression has opted out (Outputs::withoutKernelFusion): so have its kernels (KernelSource::opted_out).
    bool opted_out = false;

    // CompiledStagePayload::stageFusion, with the names nameRead gives the tensors it reads and nameWritten those it
    // writes (its outputs, then StampedStage::alsoWrites's; the inputs, then alsoReads's), asked in that order. They may differ for one tensor's memory: a kernel later in a sequence can write where an
    // earlier one read.
    using TensorName = std::function<std::string(const Tensor&)>;
    [[nodiscard]] StageFusion fusion(const TensorName& nameRead, const TensorName& nameWritten) const;
    // Those of `outputs` that its kernels write: all, or the one (CompiledStagePayload::onlyFusedOutput).
    [[nodiscard]] std::vector<Tensor> fusedOutputs() const;
};

// The sum of tensors into another, all of its elements: the offer of a stage of a + b + ..., for a layer that adds them by a
// kernel of its own and leaves the sum to a fused kernel where there is one (TensorFanout). Null where it cannot be fused so:
// fewer than two tensors or more than four, one twice, one that is not dense or not of the sum's dtype and elements.
[[nodiscard]] std::shared_ptr<const StageFusionOffer> sumFusionOffer(const std::vector<Tensor>& tensors, const Tensor& sum);

// What a plan launches differently in one kind of pass: a fused kernel does the work of some of its stages, or the part
// of it that writes one output, and is launched at the turn of one of them: after what that stage still launches itself
// (TheRest), or before it, where that finishes what the fused kernel began (TheFinish).
struct PlanFusion {
    enum class Launches { AsStamped, TheRest, TheFinish, Nothing };
    std::vector<Launches> stages;
    std::map<size_t, std::shared_ptr<const StitchedKernels::Bound>> launched_at;
};

}  // namespace ThorImplementation

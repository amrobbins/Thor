// A plan's convolution of cuDNN's and the kernel behind it (its bias, its activation) as one graph of cuDNN's, by the plan itself:
// StampedExecutionPlan::fusionWithConvolution. In a network NetworkKernelFusion decides that, once all of its layers have
// compiled. A contest that times a layer before that (ConvNdLayerContest.h) has to time what the layer will run.

#include "Utilities/Expression/ConvolutionStage.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"
#include "Utilities/Expression/PlanAudit.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <algorithm>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {
namespace {

// Tensors by their memory, named in the order they are first asked for, as NetworkKernelFusion names a sequence's: the network then
// has the graph this found, and its time, from the caches.
class NamedByMemory {
   public:
    std::string nameOf(const Tensor& tensor, const std::string& otherwise = {}) {
        const auto [named, is_new] = names_.try_emplace(tensor.getMemPtr<void>(), otherwise.empty() ? "t" + std::to_string(tensors_.size()) : otherwise);
        if (is_new) tensors_.emplace(named->second, tensor);
        return named->second;
    }
    [[nodiscard]] const std::unordered_map<std::string, Tensor>& tensors() const { return tensors_; }

   private:
    std::map<const void*, std::string> names_;
    std::unordered_map<std::string, Tensor> tensors_;
};

}  // namespace

std::shared_ptr<const PlanFusion> StampedExecutionPlan::fusionWithConvolution(const std::vector<Tensor>& just_written) const {
    if (cudnnFusedGraphSetting() == CudnnFusedGraph::Never) return nullptr;
    for (size_t kernel = 1; kernel < steps.size(); ++kernel) {
        const size_t convolution = kernel - 1;
        const StageFusionOffer *const sums_of = fusionOffer(convolution), *const reads = fusionOffer(kernel);
        if (sums_of == nullptr || reads == nullptr || steps[kernel].kind != StampedStageKind::FusedKernel || stageTakesRuntimeScalars(kernel)) continue;
        const auto stamped = std::dynamic_pointer_cast<const StampedConvolution>(sums_of->stamped);
        if (stamped == nullptr || sums_of->outputs.size() != 1) continue;
        const Tensor& sums = sums_of->outputs.front();
        bool alone = true;  // no other stage reads the sums
        for (size_t stage = 0; stage < steps.size(); ++stage) alone = alone && (stage == kernel || stageReads(stage, sums) == StageAccess::No);
        if (!alone) continue;
        try {
            NamedByMemory names;
            const auto name = [&](const Tensor& tensor) { return names.nameOf(tensor); };
            StageFusion own = reads->fusion(name, name);
            if (!own.fusable() || own.kernels.size() != 1 || own.kernels.front().values == nullptr) return nullptr;
            const std::string x = names.nameOf(stamped->inputTensor(), "x"), w = names.nameOf(stamped->filterTensor(), "w"), made = names.nameOf(sums, "sums");
            std::set<std::string> stored;
            for (const Tensor& output : reads->fusedOutputs()) stored.insert(names.nameOf(output));
            if (sums_of->only_reader == nullptr) stored.insert(made);  // an output of the plan: a value its backward reads is one
            StitchedKernels::LastUses at_convolution, at_kernel = {{made, 0}};
            for (const Tensor& tensor : just_written) {
                const std::string of = names.nameOf(tensor, "written" + std::to_string(at_convolution.size()));
                at_convolution.emplace(of, 0);
            }
            Stream on = stream;
            const StitchedKernels kernels(own.kernels, stored, at_kernel, on);
            const FusedConvolution fused = fuseWithConvolution({stamped, x, w, made, own.kernels, kernels, stored, at_convolution, at_kernel, names.tensors()}, stream);
            if (detail::planAuditEnabled())
                detail::emitPlanAuditNote("convolution-fusion", fused.launch != nullptr ? "a convolution and its kernel are one graph of cuDNN's: " + fused.engine
                                                                                        : "a convolution and its kernel are apart: " + (fused.why_not.empty() ? std::string("faster so") : fused.why_not));
            if (fused.launch == nullptr) return nullptr;
            auto fusion = std::make_shared<PlanFusion>();
            fusion->stages.assign(steps.size(), PlanFusion::Launches::AsStamped);
            fusion->stages[convolution] = fusion->stages[kernel] = PlanFusion::Launches::Nothing;
            fusion->launched_at.emplace(kernel, fused.launch);
            return fusion;
        } catch (const std::exception& error) {
            // The two run as stamped (the graph's contest may have found no memory for its operands).
            if (detail::planAuditEnabled()) detail::emitPlanAuditNote("convolution-fusion", std::string("a convolution and its kernel are apart: ") + error.what());
            return nullptr;
        }
    }
    return nullptr;
}

}  // namespace ThorImplementation

// Values and their sum as one kernel, so that the values are never a tensor (plans/Thor_Reducer_Fusion_Scope_2026-12-24.md):
//   StampedExecutionPlan::fuseReductions    the sum is a stage of the same plan: a batch metric's
//   StampedExecutionPlan::fusionWithSumOf   the sum is another layer's: a loss's, by its LossShaper
// NetworkKernelFusion joins the kernels of layers; these join an expression and one reducer.

#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/PlanAudit.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/Expression/StitchedKernels.h"
#include "Utilities/TensorOperations/Reduction/KR/FusableKRSum.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"

#include <algorithm>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {
namespace {

bool overlap(const Tensor& a, const Tensor& b) {
    const uintptr_t first_a = reinterpret_cast<uintptr_t>(a.getMemPtr<void>()), first_b = reinterpret_cast<uintptr_t>(b.getMemPtr<void>());
    return first_a < first_b + b.getArraySizeInBytes() && first_b < first_a + a.getArraySizeInBytes();
}

bool sameElements(const Tensor& a, const Tensor& b) {
    return a.getMemPtr<void>() == b.getMemPtr<void>() && a.getDataType() == b.getDataType() && a.getTotalNumElements() == b.getTotalNumElements();
}

// The tensors of a fused kernel, by the names it has them by.
class NamedTensors {
   public:
    std::string nameOf(const Tensor& tensor) {
        const auto [named, is_new] = names_.try_emplace({tensor.getMemPtr<void>(), tensor.getDataType(), tensor.getTotalNumElements()}, "t" + std::to_string(names_.size()));
        if (is_new) tensors_.emplace(named->second, tensor);
        return named->second;
    }
    [[nodiscard]] const std::unordered_map<std::string, Tensor>& tensors() const { return tensors_; }

   private:
    std::map<std::tuple<const void*, DataType, uint64_t>, std::string> names_;
    std::unordered_map<std::string, Tensor> tensors_;
};

// The values' kernel and the sum's as one, bound to the tensors. Throws where they are not one.
// Not timed: every size measured was faster fused, 1.2 to 3 times (RTX 5090, 256 x 1 to 8192 x 8192, FP32 and BF16;
// plans/Thor_Reducer_Fusion_Log2_2026-12-24.md and Log3).
std::shared_ptr<const StitchedKernels::Bound> asOne(const std::vector<FusableKernel>& sequence, const NamedTensors& names, const Stream& stream) {
    if (const std::string why = KernelStitcher::whyNotFused({sequence.front().source}, sequence.back().source); !why.empty()) throw std::invalid_argument(why);
    Stream on = stream;
    const StitchedKernels kernels(sequence, {}, KernelStitcher::Grouping::Fused, /*at_limit=*/false, on);
    return std::make_shared<const StitchedKernels::Bound>(kernels.bind(names.tensors(), stream.getGpuNum()));
}

}  // namespace

std::string StampedExecutionPlan::fuseReduction(size_t sum, PlanFusion& fusion) const {
    const StageFusionOffer& adds = *steps[sum].fusion_offer;
    // The stage that makes the reduction's input, for it alone.
    std::optional<size_t> found;
    for (const uint32_t before : steps[sum].dependency_stage_indices) {
        const StageFusionOffer* const makes = steps[before].fusion_offer.get();
        if (makes != nullptr && makes->only_reader == adds.stage.get() && sameElements(makes->outputs.front(), adds.inputs.front())) found = before;
    }
    if (!found.has_value()) return "no stage of the plan makes its input, for it alone";
    const size_t values = *found;
    const StageFusionOffer& makes = *steps[values].fusion_offer;
    if (steps[values].kind != StampedStageKind::FusedKernel) return "its input is not made by an emitted expression";
    if (makes.opted_out || adds.opted_out) return "the expression has opted out of fusing";
    if (stageTakesRuntimeScalars(values)) return "its input's expression takes runtime scalars";
    for (const size_t stage : {values, sum})
        if (steps[stage].gpu_num != static_cast<uint32_t>(stream.getGpuNum())) return "it runs on another GPU than its plan";

    // The values are made at the reduction's turn, so what they are made of must still be there then: no stage from theirs
    // on writes its memory, which is a temporary's or a caller's, and nor does the fused kernel.
    std::vector<Tensor> written = adds.outputs;
    for (Tensor& tensor : adds.stamped->alsoWrites()) written.push_back(std::move(tensor));
    for (const Tensor& input : makes.inputs) {
        for (size_t stage = values + 1; stage < steps.size(); ++stage)
            if (stage != sum && stageWrites(stage, input) != StageAccess::No) return "a stage after its input's may write what that is made of";
        if (std::any_of(written.begin(), written.end(), [&](const Tensor& output) { return overlap(output, input); })) return "it writes where its input's operands are";
    }

    NamedTensors names;
    const auto name = [&](const Tensor& tensor) { return names.nameOf(tensor); };
    std::vector<FusableKernel> sequence;
    for (const StageFusionOffer* const offer : {&makes, &adds}) {
        StageFusion kernels = offer->fusion(name, name);
        if (!kernels.fusable()) return kernels.why_not;
        if (kernels.kernels.size() != 1) return "a stage of it launches several kernels";
        sequence.push_back(std::move(kernels.kernels.front()));
    }
    fusion.launched_at[sum] = asOne(sequence, names, stream);
    fusion.stages[values] = PlanFusion::Launches::Nothing;
    fusion.stages[sum] = PlanFusion::Launches::TheFinish;
    return {};
}

size_t StampedExecutionPlan::fuseReductions() {
    if (own_fusion != nullptr) throw std::logic_error("StampedExecutionPlan::fuseReductions: the plan's reductions are fused already.");
    auto fusion = std::make_shared<PlanFusion>();
    fusion->stages.assign(steps.size(), PlanFusion::Launches::AsStamped);
    for (size_t stage = 0; stage < steps.size(); ++stage) {
        if (steps[stage].kind != StampedStageKind::Reduction || steps[stage].fusion_offer == nullptr) continue;
        std::string why_not;
        try {
            why_not = fuseReduction(stage, *fusion);
        } catch (const std::exception& error) {  // the stages as they are run too: a kernel that is refused is only not chosen
            why_not = error.what();
        }
        if (!why_not.empty()) steps[stage].stage->releaseFusionMemory();
        if (detail::planAuditEnabled()) detail::emitPlanAuditNote("reduction-fusion", "stage " + std::to_string(stage) + (why_not.empty() ? " and what makes its input are one kernel" : " is by itself: " + why_not));
    }
    const size_t fused = fusion->launched_at.size();
    if (fused != 0) own_fusion = std::move(fusion);
    return fused;
}

std::string StampedExecutionPlan::fuseSumOf(const Tensor& values, const StampedReducer& sum, const Tensor& sums, float scale, PlanFusion& fusion) const {
    const std::optional<StampedReducer::FusableSum> pass = sum.fusableSum();
    if (!pass.has_value()) return "it is not a sum to FP32 by one kernel of the rows' last elements";
    if (const std::string why = ReductionInternal::KR::whyNoFusableKRSum(pass->shape, values.getDataType()); !why.empty()) return why;
    // The stage that writes the values.
    std::optional<size_t> found;
    for (size_t stage = 0; stage < steps.size(); ++stage) {
        const StageFusionOffer* const makes = steps[stage].fusion_offer.get();
        if (makes != nullptr && std::any_of(makes->outputs.begin(), makes->outputs.end(), [&](const Tensor& output) { return sameElements(output, values); })) found = stage;
    }
    if (!found.has_value()) return "no stage of the plan that keeps an offer writes them";
    const size_t maker = *found;
    const StageFusionOffer& makes = *steps[maker].fusion_offer;
    if (steps[maker].kind != StampedStageKind::FusedKernel) return "they are not made by an emitted expression";
    if (makes.opted_out) return "the expression has opted out of fusing";
    if (stageTakesRuntimeScalars(maker)) return "their expression takes runtime scalars";
    if (steps[maker].gpu_num != static_cast<uint32_t>(stream.getGpuNum()) || sum.gpuNum() != static_cast<uint32_t>(stream.getGpuNum())) return "they are on another GPU than their plan";
    for (size_t stage = 0; stage < steps.size(); ++stage)
        if (stage != maker && (stageReads(stage, values) != StageAccess::No || stageWrites(stage, values) != StageAccess::No)) return "another stage may read or write them";
    if (outputCopiesRead(values)) return "they are copied after the plan's stages";
    // The kernel's pointers are __restrict__, and it loads some elements after it has stored others.
    for (const Tensor& input : makes.inputs) {
        if (overlap(sums, input)) return "the sums go where the values' operands are";
        for (const Tensor& output : makes.outputs)
            if (!sameElements(output, values) && overlap(output, input)) return "the expression writes where its operands are";
    }

    NamedTensors names;
    const auto name = [&](const Tensor& tensor) { return names.nameOf(tensor); };
    StageFusion made = makes.fusion(name, name);
    if (!made.fusable()) return made.why_not;
    if (made.kernels.size() != 1) return "the values' stage launches several kernels";
    const std::vector<FusableKernel> sequence = {std::move(made.kernels.front()), ReductionInternal::KR::fusableKRSum(pass->shape, values.getDataType(), name(values), name(sums), scale)};
    fusion.launched_at[maker] = asOne(sequence, names, stream);
    fusion.stages[maker] = PlanFusion::Launches::Nothing;
    return {};
}

std::shared_ptr<const PlanFusion> StampedExecutionPlan::fusionWithSumOf(const Tensor& values, const StampedReducer& sum, const Tensor& sums, float scale) const {
    auto fusion = std::make_shared<PlanFusion>();
    fusion->stages.assign(steps.size(), PlanFusion::Launches::AsStamped);
    std::string why_not;
    try {
        why_not = fuseSumOf(values, sum, sums, scale, *fusion);
    } catch (const std::exception& error) {
        why_not = error.what();
    }
    if (detail::planAuditEnabled()) detail::emitPlanAuditNote("reduction-fusion", why_not.empty() ? "a loss and its sum are one kernel" : "a loss's sum is by itself: " + why_not);
    return why_not.empty() ? fusion : nullptr;
}

}  // namespace ThorImplementation

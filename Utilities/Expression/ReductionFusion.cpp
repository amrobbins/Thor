// Values and their sum as one kernel, so that the values are never a tensor (plans/Thor_Reducer_Fusion_Scope_2026-12-24.md),
// and in a plan what alone reads the sums with them (a mean's division), so that neither are these:
//   StampedExecutionPlan::fuseReductions    the sum is a stage of the same plan: a batch metric's
//   StampedExecutionPlan::fusionWithSumOf   the sum is another layer's: a loss's, by its LossShaper
// NetworkKernelFusion joins the kernels of layers; these join an expression and one reducer.

#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/PlanAudit.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/ReductionStage.h"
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
    // A name of its own for a tensor that is written where one that is only a kernel's value would have been.
    [[nodiscard]] std::string newNameOf(const Tensor& tensor) {
        const std::string name = "w" + std::to_string(tensors_.size());
        tensors_.emplace(name, tensor);
        return name;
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
    if (const std::string why = KernelStitcher::whyNotFused({sequence[0].source}, sequence[1].source); !why.empty()) throw std::invalid_argument(why);
    Stream on = stream;
    const StitchedKernels kernels(sequence, {}, KernelStitcher::Grouping::Fused, /*at_limit=*/false, on);
    return std::make_shared<const StitchedKernels::Bound>(kernels.bind(names.tensors(), stream.getGpuNum()));
}

// The one stage that reads a sum, an element for each of its values, where it is fused too. Its kernel then runs where the
// rows' sums are stored: in the sum's kernel, or in a Split's finishing one.
struct ReaderOfSums {
    FusableKernel kernel;
    std::string sums;  // their name in it
    // It also waits for what runs beside the sum: another sum, by which a mean divides. A sum of one kernel is then not fused
    // with it, for at the reader's turn it would start only after that one. (A Split launched whole at that turn took 2 to 8 us
    // longer, cold, than with the division apart: RTX 5090, patch 2542's run.)
    bool waits_for_others = false;
};

struct FusedSum {
    std::shared_ptr<const StitchedKernels::Bound> kernels;  // the values and their sum, at the sum's turn
    // The sums' reader and what stores them. Of a Split its finishing kernel, launched at the reader's turn; of another sum
    // `kernels` is null and this is all of it.
    std::shared_ptr<const StitchedKernels::Bound> with_reader;
};

// [values, sum, the sums' reader] bound to the tensors, the sum at `shape`. Throws where the reader is not fused. It saves a
// launch and the sums' memory for an element's work a row, so this is not timed.
FusedSum withReader(const FusableKernel& values,
                    const FusableKernel& sum,
                    const ReductionInternal::KR::KRSegmentShape& shape,
                    float scale,
                    const ReaderOfSums& reader,
                    const NamedTensors& names,
                    const Stream& stream) {
    if (shape.staged()) {
        const std::vector<FusableKernel> finish = {ReductionInternal::KR::fusableKRFinish(shape, sum.source.outputs.front().tensor, reader.sums, scale), reader.kernel};
        std::shared_ptr<const StitchedKernels::Bound> finishing = asOne(finish, names, stream);
        return {asOne({values, sum}, names, stream), std::move(finishing)};
    }
    if (reader.waits_for_others) throw std::invalid_argument("it also waits for what runs beside the sum");
    if (const std::string why = KernelStitcher::whyNotFused({values.source, sum.source}, reader.kernel.source); !why.empty()) throw std::invalid_argument(why);
    return {nullptr, asOne({values, sum, reader.kernel}, names, stream)};
}

// The values' kernel and the sum's as one, bound to the tensors, the sum at whichever shape it may be fused at
// (StampedReducer::fusedSumShapes) the two run fastest as one: that one is from now on the reducer's, for every fused kernel
// of it, its partials and its finish. `selected` is the sum's kernel at the reducer's shape, on the tensors it is fused with,
// at `scale` (which a Group's or Block's launch holds); the others are on the same, at the same. Timed with the values'
// operands in `just_written` written just before, as the layer before writes them (a loss's or a metric's predictions), and
// its others cold (labels come in with the batch, long before). The contest's compiled kernels are held until the chosen one
// is built (StitchedKernels::fastestOf's `keeps`), so it is not compiled twice. `reader`, where there is one, is not in what is
// timed: it does as much at every shape. It is fused at the chosen one, or, where it does not fit, left to its own stage.
FusedSum fastestAsOne(const FusableKernel& values,
                      const FusableKernel& selected,
                      const std::optional<ReaderOfSums>& reader,
                      const StampedReducer& reducer,
                      float scale,
                      const StageFusionOffer& makes,
                      const std::vector<Tensor>& just_written,
                      NamedTensors& names,
                      const Stream& stream) {
    namespace KR = ReductionInternal::KR;
    const std::optional<StampedReducer::FusableSum> pass = reducer.fusableSum();
    // The reducer's shapes (fusedSumShapes), each that can be made; `selected` where none other can, or one is chosen.
    std::vector<KR::KRSegmentShape> shapes;
    std::vector<std::vector<FusableKernel>> candidates;
    if (pass.has_value() && !reducer.fusedSumShapeChosen() && selected.source.inputs.size() == 1 && selected.source.outputs.size() == 1) {
        const KernelStitcher::KernelPort& in = selected.source.inputs.front();
        const KernelStitcher::KernelPort& out = selected.source.outputs.front();
        for (const KR::KRSegmentShape& shape : reducer.fusedSumShapes()) {
            if (shape == pass->shape) {
                shapes.push_back(shape);
                candidates.push_back({values, selected});
            } else if (KR::whyNoFusableKRSum(shape, in.dtype).empty()) {
                shapes.push_back(shape);
                candidates.push_back({values, KR::fusableKRSum(shape, in.dtype, in.tensor, out.tensor, scale)});
            }
        }
    }
    if (candidates.empty()) {
        candidates.push_back({values, selected});
        if (pass.has_value()) shapes.push_back(pass->shape);
    }
    // What was offered and what is run, for a plan's audit (the times are StitchedKernels::fastestOf's note, before this one).
    const auto note = [&](size_t chosen) {
        if (!detail::planAuditEnabled() || shapes.empty()) return;
        std::string what = "a fused sum of " + std::to_string(shapes.front().rows) + " rows of " + std::to_string(shapes.front().row_bytes) + " bytes, offered";
        for (const KR::KRSegmentShape& shape : shapes) what += " " + KR::krShapeName(shape) + "(" + std::to_string(KR::fusableKRSumBlocks(shape)) + " blocks)";
        detail::emitPlanAuditNote("reduction-fusion", what + ", runs at " + KR::krShapeName(shapes[chosen]));
    };
    const auto atShape = [&](size_t chosen) -> FusedSum {
        if (reader.has_value() && !shapes.empty()) {
            try {
                return withReader(candidates[chosen][0], candidates[chosen][1], shapes[chosen], scale, *reader, names, stream);
            } catch (const std::exception& error) {  // its stage runs it, as it would have
                if (detail::planAuditEnabled()) detail::emitPlanAuditNote("reduction-fusion", std::string("what reads the sums is by itself: ") + error.what());
            }
        }
        return {asOne(candidates[chosen], names, stream), nullptr};
    };
    if (candidates.size() == 1) {
        if (!shapes.empty()) reducer.useFusedSumShape(shapes.front());
        note(0);
        return atShape(0);
    }
    StitchedKernels::LastUses last_uses;
    for (const Tensor& input : makes.inputs)
        if (std::any_of(just_written.begin(), just_written.end(), [&](const Tensor& written) { return overlap(written, input); })) last_uses.emplace(names.nameOf(input), 0);
    Stream on = stream;
    DirectKernelsCompiledAhead compiled;
    const size_t fastest = StitchedKernels::fastestOf(candidates, {}, last_uses, on, &compiled);
    reducer.useFusedSumShape(shapes[fastest]);
    note(fastest);
    return atShape(fastest);
}

}  // namespace

std::optional<size_t> StampedExecutionPlan::readerOfSums(size_t sum, size_t values, const PlanFusion& fusion) const {
    const StageFusionOffer& adds = *steps[sum].fusion_offer;
    if (adds.only_reader == nullptr) return std::nullopt;
    std::optional<size_t> found;
    for (size_t stage = sum + 1; stage < steps.size(); ++stage)
        if (steps[stage].fusion_offer != nullptr && steps[stage].fusion_offer->stage.get() == adds.only_reader) found = stage;
    if (!found.has_value() || steps[*found].kind != StampedStageKind::FusedKernel || fusion.stages[*found] != PlanFusion::Launches::AsStamped || stageTakesRuntimeScalars(*found) ||
        steps[*found].gpu_num != static_cast<uint32_t>(stream.getGpuNum()))
        return std::nullopt;
    const StageFusionOffer& reads = *steps[*found].fusion_offer;
    if (reads.opted_out || std::none_of(reads.inputs.begin(), reads.inputs.end(), [&](const Tensor& input) { return sameElements(input, adds.outputs.front()); })) return std::nullopt;
    // What it makes is another reduction's input, which saves more: those two are fused at that one's turn.
    for (const StampedExecutionStage& stage : steps)
        if (stage.kind == StampedStageKind::Reduction && stage.fusion_offer != nullptr && stage.fusion_offer->stage.get() == reads.only_reader) return std::nullopt;
    // The kernels' pointers are __restrict__: it writes nowhere that they read.
    for (const Tensor& output : reads.outputs) {
        for (const Tensor& input : steps[values].fusion_offer->inputs)
            if (overlap(output, input)) return std::nullopt;
        for (const Tensor& input : reads.inputs)
            if (overlap(output, input) && !sameElements(input, adds.outputs.front())) return std::nullopt;
    }
    return found;
}

std::string StampedExecutionPlan::fuseReduction(size_t sum, const std::vector<Tensor>& just_written, PlanFusion& fusion) const {
    const StageFusionOffer& adds = *steps[sum].fusion_offer;
    // The stage that makes the reduction's input, for it alone.
    std::optional<size_t> found;
    for (const uint32_t before : steps[sum].dependency_stage_indices) {
        const StageFusionOffer* const makes = steps[before].fusion_offer.get();
        if (makes != nullptr && makes->only_reader == adds.stage.get() && sameElements(makes->outputs.front(), adds.inputs.front())) found = before;
    }
    if (!found.has_value()) return "no stage of the plan makes its input, for it alone";
    if (const auto* const reduction = dynamic_cast<const StampedReduction*>(adds.stamped.get()); reduction != nullptr && reduction->isFusableInRows())
        return "it is a sum of rows, which is fused with other layers' kernels only";
    const size_t values = *found;
    const StageFusionOffer& makes = *steps[values].fusion_offer;
    if (steps[values].kind != StampedStageKind::FusedKernel) return "its input is not made by an emitted expression";
    if (makes.opted_out || adds.opted_out) return "the expression has opted out of fusing";
    if (stageTakesRuntimeScalars(values)) return "its input's expression takes runtime scalars";
    if (fusion.stages[values] != PlanFusion::Launches::AsStamped) return "its input is made in another fused kernel";
    for (const size_t stage : {values, sum})
        if (steps[stage].gpu_num != static_cast<uint32_t>(stream.getGpuNum())) return "it runs on another GPU than its plan";

    // The values are made at the reduction's turn, or at that of what reads its sums, so what they are made of must still be
    // there then: no stage from theirs on writes its memory, which is a temporary's or a caller's, and nor does the fused kernel.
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
    const auto* const reduction = dynamic_cast<const StampedReduction*>(adds.stamped.get());
    if (reduction == nullptr) return "it is no reduction";
    // The one stage that reads the sums, with them.
    const std::optional<size_t> after = readerOfSums(sum, values, fusion);
    std::optional<ReaderOfSums> reader;
    if (after.has_value()) {
        // (What it writes is by names of its own: it may be the sums' memory, which nothing writes then.)
        StageFusion kernels = steps[*after].fusion_offer->fusion(name, [&](const Tensor& tensor) { return names.newNameOf(tensor); });
        if (kernels.fusable() && kernels.kernels.size() == 1)
            reader = ReaderOfSums{std::move(kernels.kernels.front()), name(adds.outputs.front()), detail::readerWaitsForWorkBeside(steps, execution_schedule, sum, *after)};
        else if (detail::planAuditEnabled())
            detail::emitPlanAuditNote("reduction-fusion", "what reads the sums is by itself: " + (kernels.fusable() ? "it launches several kernels" : kernels.why_not));
    }
    // (The stages last: where a kernel is refused, they are as they were.)
    if (reduction->isJoined()) {
        // A joined pass: elementwise on both sides, and one kernel.
        std::shared_ptr<const StitchedKernels::Bound> kernels;
        if (reader.has_value()) {
            const std::string why = reader->waits_for_others ? "it also waits for what runs beside the reduction" : KernelStitcher::whyNotFused({sequence[0].source, sequence[1].source}, reader->kernel.source);
            if (why.empty())
                kernels = asOne({sequence[0], sequence[1], reader->kernel}, names, stream);
            else if (detail::planAuditEnabled())
                detail::emitPlanAuditNote("reduction-fusion", "what reads the sums is by itself: " + why);
        }
        const bool with_reader = kernels != nullptr;
        if (!with_reader) kernels = asOne(sequence, names, stream);
        fusion.launched_at[with_reader ? *after : sum] = std::move(kernels);
        fusion.stages[values] = fusion.stages[sum] = PlanFusion::Launches::Nothing;
        if (with_reader) fusion.stages[*after] = PlanFusion::Launches::Nothing;
        ++fusion.reductions;
        fusion.reductions_with_reader += with_reader ? 1 : 0;
        return {};
    }
    if (reduction->fusableReducer() == nullptr) return "it is not one kernel that fuses";
    // A sum's shape timed as it is fused.
    const StampedReducer& reducer = *reduction->fusableReducer();
    FusedSum fused = fastestAsOne(sequence[0], sequence[1], reader, reducer, reducer.fusableSum()->output_scale, makes, just_written, names, stream);
    const bool with_reader = fused.with_reader != nullptr;
    if (fused.kernels != nullptr) fusion.launched_at[sum] = std::move(fused.kernels);
    if (with_reader) fusion.launched_at[*after] = std::move(fused.with_reader);
    fusion.stages[values] = PlanFusion::Launches::Nothing;
    fusion.stages[sum] = with_reader ? PlanFusion::Launches::Nothing : PlanFusion::Launches::TheFinish;
    if (with_reader) fusion.stages[*after] = PlanFusion::Launches::Nothing;
    ++fusion.reductions;
    fusion.reductions_with_reader += with_reader ? 1 : 0;
    return {};
}

size_t StampedExecutionPlan::fuseReductions(const std::vector<Tensor>& just_written) {
    if (own_fusion != nullptr) throw std::logic_error("StampedExecutionPlan::fuseReductions: the plan's reductions are fused already.");
    auto fusion = std::make_shared<PlanFusion>();
    fusion->stages.assign(steps.size(), PlanFusion::Launches::AsStamped);
    for (size_t stage = 0; stage < steps.size(); ++stage) {
        if (steps[stage].kind != StampedStageKind::Reduction || steps[stage].fusion_offer == nullptr) continue;
        std::string why_not;
        const size_t with_readers = fusion->reductions_with_reader;
        try {
            why_not = fuseReduction(stage, just_written, *fusion);
        } catch (const std::exception& error) {  // the stages as they are run too: a kernel that is refused is only not chosen
            why_not = error.what();
        }
        if (!why_not.empty()) steps[stage].stage->releaseFusionMemory();
        if (detail::planAuditEnabled()) {
            const bool with_reader = fusion->reductions_with_reader != with_readers;
            const std::string what = !why_not.empty() ? " is by itself: " + why_not : with_reader ? ", what makes its input and what reads its output are fused" : " and what makes its input are one kernel";
            detail::emitPlanAuditNote("reduction-fusion", "stage " + std::to_string(stage) + what);
        }
    }
    const size_t fused = fusion->reductions;
    if (fused != 0) own_fusion = std::move(fusion);
    return fused;
}

size_t StampedExecutionPlan::reductionsFusedWithTheirReader() const {
    return own_fusion == nullptr ? 0 : own_fusion->reductions_with_reader;
}

std::string StampedExecutionPlan::fuseSumOf(const Tensor& values,
                                           const StampedReducer& sum,
                                           const Tensor& sums,
                                           float scale,
                                           const std::vector<Tensor>& just_written,
                                           PlanFusion& fusion) const {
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
    // The sum at the shape it runs fastest at fused (fastestAsOne).
    const FusableKernel selected = ReductionInternal::KR::fusableKRSum(pass->shape, values.getDataType(), name(values), name(sums), scale);
    fusion.launched_at[maker] = fastestAsOne(made.kernels.front(), selected, std::nullopt, sum, scale, makes, just_written, names, stream).kernels;
    fusion.stages[maker] = PlanFusion::Launches::Nothing;
    return {};
}

std::shared_ptr<const PlanFusion> StampedExecutionPlan::fusionWithSumOf(const Tensor& values,
                                                                        const StampedReducer& sum,
                                                                        const Tensor& sums,
                                                                        float scale,
                                                                        const std::vector<Tensor>& just_written) const {
    auto fusion = std::make_shared<PlanFusion>();
    fusion->stages.assign(steps.size(), PlanFusion::Launches::AsStamped);
    std::string why_not;
    try {
        why_not = fuseSumOf(values, sum, sums, scale, just_written, *fusion);
    } catch (const std::exception& error) {
        why_not = error.what();
    }
    if (detail::planAuditEnabled()) detail::emitPlanAuditNote("reduction-fusion", why_not.empty() ? "a loss and its sum are one kernel" : "a loss's sum is by itself: " + why_not);
    return why_not.empty() ? fusion : nullptr;
}

}  // namespace ThorImplementation

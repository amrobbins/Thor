#include "DeepLearning/Implementation/Layers/NeuralNetwork/FusableNormApply.h"

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "Utilities/Expression/BatchNormEpilogueKernels.h"

#include <utility>

namespace ThorImplementation {
namespace {

constexpr size_t kSums = 0, kApply = 2;  // of the three launches

}  // namespace

std::vector<OwnKernels::Launch> FusableNormApply::ownLaunchesIn(LayerPass pass) {
    std::optional<NormInPass> norm = normIn(pass);
    if (!norm.has_value() || !norm->result.isDenseContiguous()) return {};
    for (const Tensor& rows : norm->rows)
        if (!rows.isDenseContiguous()) return {};
    // A fused kernel may be launched at another layer's turn: the coefficients must stay in memory of the layer's own.
    norm->workspace.privatize("fused normalization");
    const Tensor workspace = norm->workspace.tensorFor(norm->stream, "normalization").value();
    const Tensor coefficients = batchNormApplyCoefficients(*norm->plan, workspace, pass == LayerPass::Backward);

    const bool backward = pass == LayerPass::Backward;
    auto apply = std::make_shared<StageFusionOffer>();
    apply->inputs = norm->rows;
    apply->inputs.push_back(coefficients);
    apply->outputs = {norm->result};
    apply->own_kernel = [backward, plan = *norm->plan, epilogue = norm->epilogue](const std::vector<StageFusionTensor>& reads, const std::vector<StageFusionTensor>& writes) {
        const std::string &x = reads.at(0).tensor, &coefficients = reads.back().tensor, &result = writes.at(0).tensor;
        if (backward) {
            const BatchNormBackwardApplyFusion apply{.x = x, .dy = reads.at(1).tensor, .coefficients = coefficients, .dx = result};
            return StageFusion{{epilogue != nullptr ? epilogue->fusableBackwardApply(plan, apply) : fusableBatchNormBackwardApply(plan, apply)}, {}};
        }
        const BatchNormApplyFusion apply{.x = x, .coefficients = coefficients, .y = result};
        return StageFusion{{epilogue != nullptr ? epilogue->fusableApply(plan, apply) : fusableBatchNormApply(plan, apply)}, {}};
    };

    Launch summing, finishing{std::move(norm->read_before), std::move(norm->written_before), nullptr};
    finishing.writes.push_back(coefficients);
    if (norm->sums) {
        const BatchNormPartials partials = batchNormPartials(*norm->plan, workspace);
        auto sums = std::make_shared<StageFusionOffer>();
        sums->inputs = norm->rows;
        sums->inputs.insert(sums->inputs.end(), norm->read_by_sums.begin(), norm->read_by_sums.end());
        sums->outputs = {partials.first, partials.second};
        sums->own_kernel = [backward, plan = *norm->plan, epilogue = norm->epilogue](const std::vector<StageFusionTensor>& reads, const std::vector<StageFusionTensor>& writes) {
            const std::string &first = writes.at(0).tensor, &second = writes.at(1).tensor;
            if (!backward) return StageFusion{{fusableBatchNormStatistics(plan, {.x = reads.at(0).tensor, .partial_mean = first, .partial_m2 = second})}, {}};
            const BatchNormBackwardSumsFusion sums{.x = reads.at(0).tensor, .dy = reads.at(1).tensor, .gamma = reads.at(2).tensor, .beta = reads.at(3).tensor,
                                                   .mean = reads.at(4).tensor, .inv_std = reads.at(5).tensor, .partial_g = first, .partial_gx = second};
            return StageFusion{{epilogue != nullptr ? epilogue->fusableBackwardSums(plan, sums) : fusableBatchNormBackwardSums(plan, sums)}, {}};
        };
        finishing.reads.insert(finishing.reads.end(), sums->outputs.begin(), sums->outputs.end());
        summing = {sums->inputs, sums->outputs, sums};
    }
    return {std::move(summing), std::move(finishing), Launch{apply->inputs, apply->outputs, apply}};
}

std::vector<Layer*> FusableNormApply::layersReadingOwnOutput(LayerPass pass, const Tensor& output) const {
    const std::optional<Layer*> next = normIn(pass).value().next;
    if (!next.has_value() || next.value() == nullptr) return {};
    return pass == LayerPass::Backward ? CustomLayer::layersReadingGradient(next.value(), output) : CustomLayer::layersReadingFeature(next.value());
}

bool FusableNormApply::ownBackwardMayRead(const Tensor& tensor) const { return normIn(LayerPass::Training).value().rows.front().sharesMemoryWith(tensor); }

void FusableNormApply::setOwnKernelFusion(LayerPass pass, std::shared_ptr<const PlanFusion> fusion) {
    if (fusion != nullptr) {
        fusions_[pass] = std::move(fusion);
    } else {
        fusions_.erase(pass);
    }
}

void FusableNormApply::kernelFusionDone() {
    const auto leaseUnlessFused = [&](LayerPass pass, bool fused) {
        if (const std::optional<NormInPass> norm = normIn(pass); norm.has_value() && !fused) norm->workspace.bindToStream(norm->stream);
    };
    leaseUnlessFused(LayerPass::Evaluation, fusions_.contains(LayerPass::Training) || fusions_.contains(LayerPass::Evaluation));  // one workspace
    leaseUnlessFused(LayerPass::Backward, fusions_.contains(LayerPass::Backward));
}

void FusableNormApply::normCompiled() {
    fusions_.clear();
    ++changes_;
}

bool FusableNormApply::isFused(LayerPass pass, size_t launch) const {
    const auto fusion = fusions_.find(pass);
    return fusion != fusions_.end() && fusion->second->stages.at(launch) != PlanFusion::Launches::AsStamped;
}

void FusableNormApply::launchFused(LayerPass pass, size_t launch, Stream& stream) const {
    const PlanFusion& fusion = *fusions_.at(pass);
    if (const auto group = fusion.launched_at.find(launch); group != fusion.launched_at.end()) group->second->run(stream);
}

bool FusableNormApply::sumsAreFused(LayerPass pass) const { return isFused(pass, kSums); }
void FusableNormApply::launchFusedSums(LayerPass pass, Stream& stream) const { launchFused(pass, kSums, stream); }
bool FusableNormApply::applyIsFused(LayerPass pass) const { return isFused(pass, kApply); }
void FusableNormApply::launchFusedApply(LayerPass pass, Stream& stream) const { launchFused(pass, kApply, stream); }

}  // namespace ThorImplementation

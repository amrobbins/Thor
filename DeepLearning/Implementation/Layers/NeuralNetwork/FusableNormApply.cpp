#include "DeepLearning/Implementation/Layers/NeuralNetwork/FusableNormApply.h"

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "Utilities/Expression/BatchNormEpilogueKernels.h"

#include <utility>

namespace ThorImplementation {
namespace {

constexpr size_t kApply = 1;  // of the two launches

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

    auto offer = std::make_shared<StageFusionOffer>();
    offer->inputs = norm->rows;
    offer->inputs.push_back(coefficients);
    offer->outputs = {norm->result};
    offer->own_kernel = [pass, plan = *norm->plan, epilogue = norm->epilogue](const std::vector<StageFusionTensor>& reads, const std::vector<StageFusionTensor>& writes) {
        const std::string &x = reads.at(0).tensor, &coefficients = reads.back().tensor, &result = writes.at(0).tensor;
        if (pass == LayerPass::Backward) {
            const BatchNormBackwardApplyFusion apply{.x = x, .dy = reads.at(1).tensor, .coefficients = coefficients, .dx = result};
            return StageFusion{{epilogue != nullptr ? epilogue->fusableBackwardApply(plan, apply) : fusableBatchNormBackwardApply(plan, apply)}, {}};
        }
        const BatchNormApplyFusion apply{.x = x, .coefficients = coefficients, .y = result};
        return StageFusion{{epilogue != nullptr ? epilogue->fusableApply(plan, apply) : fusableBatchNormApply(plan, apply)}, {}};
    };
    norm->written_before.push_back(coefficients);
    return {Launch{std::move(norm->read_before), std::move(norm->written_before), nullptr}, Launch{offer->inputs, offer->outputs, offer}};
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

bool FusableNormApply::applyIsFused(LayerPass pass) const {
    const auto fusion = fusions_.find(pass);
    return fusion != fusions_.end() && fusion->second->stages.at(kApply) != PlanFusion::Launches::AsStamped;
}

void FusableNormApply::launchFusedApply(LayerPass pass, Stream& stream) const {
    const PlanFusion& fusion = *fusions_.at(pass);
    if (const auto group = fusion.launched_at.find(kApply); group != fusion.launched_at.end()) group->second->run(stream);
}

}  // namespace ThorImplementation

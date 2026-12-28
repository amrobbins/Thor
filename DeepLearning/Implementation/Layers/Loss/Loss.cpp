#include "DeepLearning/Implementation/Layers/Loss.h"

#include "DeepLearning/Implementation/Layers/Utility/Stub.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Reduction/Reducer.h"

namespace ThorImplementation {

std::shared_ptr<const Loss::SumWithLoss> Loss::fuseSum(const StampedReducer& sum, const Tensor& sums, float scale) {
    THOR_THROW_IF_FALSE(featureOutput.has_value());
    const std::vector<Tensor> justWritten = justWrittenInputs();
    auto with = std::make_shared<SumWithLoss>();
    for (const std::shared_ptr<StampedExecutionPlan>& plan : lossPlans()) {
        if (plan == nullptr) continue;
        if (std::shared_ptr<const PlanFusion> fusion = plan->fusionWithSumOf(featureOutput.value(), sum, sums, scale, justWritten); fusion != nullptr) with->plans.emplace(plan.get(), std::move(fusion));
    }
    if (with->plans.empty()) return nullptr;
    sumWithLoss = with;
    return with;
}

bool Loss::rawLossIsRead() const { return !nextLayer.has_value() || dynamic_cast<const Stub*>(nextLayer.value()) == nullptr; }

void Loss::releaseRawLossIfUnread() {
    if (rawLossIsRead() || !featureOutput.has_value() || !featureOutput->isInitialized() || featureOutput->valuesReleased()) return;
    featureOutput->releaseValues();
}

void Loss::runLossPlan(StampedExecutionPlan& plan, bool fullBatch) {
    const std::shared_ptr<SumWithLoss> sum = sumWithLoss.lock();
    if (sum == nullptr) return plan.run();
    const auto fused = sum->plans.find(&plan);
    sum->made = fullBatch && fused != sum->plans.end();
    if (sum->made)
        plan.runFused(*fused->second);
    else
        plan.run();
}

}  // namespace ThorImplementation

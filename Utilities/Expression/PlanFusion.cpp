#include "Utilities/Expression/PlanFusion.h"

#include "Utilities/Expression/CompiledEquation.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedStage.h"

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {
namespace {

thread_local bool keeps_offers = false;

}  // namespace

bool kernelFusionAllowed() {
    const char* setting = std::getenv("THOR_KERNEL_FUSION");
    return setting == nullptr || std::string(setting) != "0";
}

ScopedKernelFusion::ScopedKernelFusion(bool enabled) : previous_(keeps_offers) { keeps_offers = enabled; }
ScopedKernelFusion::~ScopedKernelFusion() { keeps_offers = previous_; }
bool ScopedKernelFusion::active() { return keeps_offers; }

StageFusion StageFusionOffer::fusion(const TensorName& nameRead, const TensorName& nameWritten) const {
    const auto described = [&](const std::vector<Tensor>& tensors, const TensorName& tensorName) {
        std::vector<StageFusionTensor> out;
        for (const Tensor& tensor : tensors) out.push_back({tensorName(tensor), tensor.getDataType(), tensor.getDimensions()});
        return out;
    };
    std::vector<Tensor> reads = inputs, writes = outputs;
    for (const Number& number : numbers) reads.insert(reads.begin() + static_cast<std::ptrdiff_t>(number.input), number.tensor);
    if (stamped != nullptr) {
        for (Tensor& tensor : stamped->alsoReads()) reads.push_back(std::move(tensor));
        for (Tensor& tensor : stamped->alsoWrites()) writes.push_back(std::move(tensor));
    }
    std::vector<StageFusionTensor> read = described(reads, nameRead);
    for (const Number& number : numbers) read[number.input].number_at = number.place;
    const std::vector<StageFusionTensor> written = described(writes, nameWritten);
    StageFusion fusion = own_kernel != nullptr ? own_kernel(read, written)
                         : stamped != nullptr  ? stamped->stageFusion(*stage, read, written)
                                               : stage->payload->stageFusion(*stage, read, written);
    for (FusableKernel& kernel : fusion.kernels) kernel.source.opted_out = kernel.source.opted_out || opted_out;
    return fusion;
}

std::vector<Tensor> StageFusionOffer::fusedOutputs() const {
    if (own_kernel != nullptr) return outputs;
    if (stamped != nullptr && stamped->restWritesOutputs()) return {};
    const std::optional<size_t> only = stage->payload->onlyFusedOutput(*stage);
    return only.has_value() ? std::vector<Tensor>{outputs.at(*only)} : outputs;
}

std::shared_ptr<const StageFusionOffer> sumFusionOffer(const std::vector<Tensor>& tensors, const Tensor& sum) {
    if (tensors.size() < 2 || tensors.size() > 4 || !sum.isDenseContiguous()) return nullptr;
    for (size_t t = 0; t < tensors.size(); ++t) {
        const Tensor& tensor = tensors[t];
        if (!tensor.isDenseContiguous() || tensor.getDataType() != sum.getDataType() || tensor.getTotalNumElements() != sum.getTotalNumElements()) return nullptr;
        for (size_t other = 0; other < t; ++other)
            if (tensors[other].getMemPtr<void>() == tensor.getMemPtr<void>()) return nullptr;
    }
    Expression total = Expression::input("x0", DataType::FP32, DataType::FP32);
    for (size_t t = 1; t < tensors.size(); ++t) total = total + Expression::input("x" + std::to_string(t), DataType::FP32, DataType::FP32);
    const PhysicalOutputs outputs = Expression::outputs({{"sum", total}}).physicalOutputs();
    auto offer = std::make_shared<StageFusionOffer>();
    std::vector<uint32_t> value_ids;
    for (const NamedInput& input : outputs.expr->inputs) {  // in the order of their slots
        value_ids.push_back(input.slot);
        offer->inputs.push_back(tensors.at(std::stoul(input.name.substr(1))));
    }
    offer->outputs = {sum};
    offer->stage = std::make_shared<const CompiledExecutionStage>(*outputs.expr, std::make_shared<CompiledEquation>(), value_ids,
                                                                  std::vector<CompiledStageOutput>{{.name = "sum",
                                                                                                    .local_node_idx = outputs.outputs.front().node_idx,
                                                                                                    .value_id = static_cast<uint32_t>(value_ids.size())}});
    return offer;
}

}  // namespace ThorImplementation

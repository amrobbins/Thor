#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"

#include "Utilities/Common/ContestColdStart.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/PlanAudit.h"
#include "Utilities/Expression/PlanFusion.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ThorImplementation {
namespace {

using Pass = CustomLayer::Pass;
using KernelStitcher::KernelSource;

const void* addressOf(const Tensor& tensor) { return tensor.getMemPtr<void>(); }

bool overlap(const Tensor& a, const Tensor& b) {
    const char* const first_a = static_cast<const char*>(addressOf(a));
    const char* const first_b = static_cast<const char*>(addressOf(b));
    return first_a < first_b + b.getArraySizeInBytes() && first_b < first_a + a.getArraySizeInBytes();
}

bool sameMemory(const Tensor& a, const Tensor& b) { return addressOf(a) == addressOf(b); }

bool anySameMemory(const std::vector<Tensor>& tensors, const Tensor& tensor) {
    return std::any_of(tensors.begin(), tensors.end(), [&](const Tensor& other) { return sameMemory(other, tensor); });
}

using Access = StampedExecutionPlan::StageAccess;

MemoryTimeline::Use useOf(const Tensor& tensor) { return {reinterpret_cast<uintptr_t>(addressOf(tensor)), tensor.getArraySizeInBytes()}; }

// A layer in a pass: the stages it launches there, and who reads what they write.
class LayerInPass {
   public:
    virtual ~LayerInPass() = default;

    [[nodiscard]] virtual Layer* layer() const = 0;
    [[nodiscard]] virtual std::string label() const = 0;
    [[nodiscard]] virtual size_t stageCount() const = 0;
    [[nodiscard]] virtual const StageFusionOffer* offer(size_t stage) const = 0;  // null: its kernels are not to be fused
    [[nodiscard]] virtual Access reads(size_t stage, const Tensor& tensor) const = 0;
    [[nodiscard]] virtual Access writes(size_t stage, const Tensor& tensor) const = 0;
    [[nodiscard]] virtual bool outputCopiesRead(const Tensor& tensor) const = 0;  // after the stages
    [[nodiscard]] virtual bool isOutput(const Tensor& tensor) const = 0;
    [[nodiscard]] virtual bool runsInOrder() const = 0;  // its stages one after another on one stream
    [[nodiscard]] virtual std::vector<std::vector<MemoryTimeline::Use>> uses() const = 0;  // by stage
    [[nodiscard]] virtual Stream stream() const = 0;
    // The layers an output goes to, other than this one.
    [[nodiscard]] virtual std::vector<Layer*> readersOf(const Tensor& output) const = 0;
    // In a training forward: whether its backward reads the tensor, or may.
    [[nodiscard]] virtual bool backwardMayRead(const Tensor& tensor) const = 0;
    // From now on it runs so (null: as it is).
    virtual void setFusion(std::shared_ptr<const PlanFusion> fusion) const = 0;
};

// An expression layer: its plan's.
class ExpressionInPass final : public LayerInPass {
   public:
    ExpressionInPass(CustomLayer* layer, Pass pass, std::shared_ptr<StampedExecutionPlan> plan) : layer_(layer), pass_(pass), plan_(std::move(plan)) {}

    [[nodiscard]] Layer* layer() const override { return layer_; }
    [[nodiscard]] std::string label() const override { return layer_->diagnosticLabel(); }
    [[nodiscard]] size_t stageCount() const override { return plan_->stageCount(); }
    [[nodiscard]] const StageFusionOffer* offer(size_t stage) const override {
        // A forward's stages are moved later, past the rest of their plan, which must so run one after another.
        const bool can_be_fused = (pass_ == Pass::Backward || plan_->runsInOrder()) && !plan_->stageTakesRuntimeScalars(stage);
        return can_be_fused ? plan_->fusionOffer(stage) : nullptr;
    }
    [[nodiscard]] Access reads(size_t stage, const Tensor& tensor) const override { return plan_->stageReads(stage, tensor); }
    [[nodiscard]] Access writes(size_t stage, const Tensor& tensor) const override { return plan_->stageWrites(stage, tensor); }
    [[nodiscard]] bool outputCopiesRead(const Tensor& tensor) const override { return plan_->outputCopiesRead(tensor); }
    [[nodiscard]] bool isOutput(const Tensor& tensor) const override { return plan_->isOutput(tensor); }
    [[nodiscard]] bool runsInOrder() const override { return plan_->runsInOrder(); }
    [[nodiscard]] std::vector<std::vector<MemoryTimeline::Use>> uses() const override {
        std::vector<std::vector<MemoryTimeline::Use>> uses;
        for (const StageIoDiagnostic& io : plan_->stageIoDiagnostics()) {
            std::vector<MemoryTimeline::Use>& stage = uses.emplace_back();
            for (const std::vector<StageTensorDiagnostic>* tensors : {&io.reads, &io.writes})
                for (const StageTensorDiagnostic& tensor : *tensors) stage.push_back({tensor.address, tensor.bytes});
        }
        return uses;
    }
    [[nodiscard]] Stream stream() const override { return plan_->stampingStream(); }
    [[nodiscard]] std::vector<Layer*> readersOf(const Tensor& output) const override {
        return pass_ == Pass::Backward ? layer_->layersReadingErrorOutput(output) : layer_->layersReadingFeatureOutput(output);
    }
    [[nodiscard]] bool backwardMayRead(const Tensor& tensor) const override { return layer_->backwardMayRead(tensor); }
    void setFusion(std::shared_ptr<const PlanFusion> fusion) const override { layer_->setFusion(pass_, plan_, std::move(fusion)); }

   private:
    CustomLayer* layer_;
    Pass pass_;
    std::shared_ptr<StampedExecutionPlan> plan_;
};

// A layer that launches its kernels itself: a stage a launch.
class OwnInPass final : public LayerInPass {
   public:
    OwnInPass(Layer* layer, OwnKernels* own, Pass pass, std::vector<OwnKernels::Launch> launches) : layer_(layer), own_(own), pass_(pass), launches_(std::move(launches)) {}

    [[nodiscard]] Layer* layer() const override { return layer_; }
    [[nodiscard]] std::string label() const override { return own_->ownKernelsLabel(); }
    [[nodiscard]] size_t stageCount() const override { return launches_.size(); }
    [[nodiscard]] const StageFusionOffer* offer(size_t stage) const override { return launches_[stage].offer.get(); }
    [[nodiscard]] Access reads(size_t stage, const Tensor& tensor) const override { return any(launches_[stage].reads, tensor); }
    [[nodiscard]] Access writes(size_t stage, const Tensor& tensor) const override { return any(launches_[stage].writes, tensor); }
    [[nodiscard]] bool outputCopiesRead(const Tensor&) const override { return false; }
    [[nodiscard]] bool isOutput(const Tensor& tensor) const override {
        return std::any_of(launches_.begin(), launches_.end(), [&](const OwnKernels::Launch& launch) { return anySameMemory(launch.writes, tensor); });
    }
    [[nodiscard]] bool runsInOrder() const override { return true; }
    [[nodiscard]] std::vector<std::vector<MemoryTimeline::Use>> uses() const override {
        std::vector<std::vector<MemoryTimeline::Use>> uses;
        for (const OwnKernels::Launch& launch : launches_) {
            std::vector<MemoryTimeline::Use>& stage = uses.emplace_back();
            for (const std::vector<Tensor>* tensors : {&launch.reads, &launch.writes})
                for (const Tensor& tensor : *tensors) stage.push_back(useOf(tensor));
        }
        return uses;
    }
    [[nodiscard]] Stream stream() const override { return own_->ownKernelsStream(); }
    [[nodiscard]] std::vector<Layer*> readersOf(const Tensor& output) const override { return own_->layersReadingOwnOutput(pass_, output); }
    [[nodiscard]] bool backwardMayRead(const Tensor& tensor) const override { return own_->ownBackwardMayRead(tensor); }
    void setFusion(std::shared_ptr<const PlanFusion> fusion) const override { own_->setOwnKernelFusion(pass_, std::move(fusion)); }

   private:
    static Access any(const std::vector<Tensor>& tensors, const Tensor& tensor) {
        return std::any_of(tensors.begin(), tensors.end(), [&](const Tensor& other) { return overlap(other, tensor); }) ? Access::Yes : Access::No;
    }

    Layer* layer_;
    OwnKernels* own_;
    Pass pass_;
    std::vector<OwnKernels::Launch> launches_;
};

// The network of a pass.
struct Network {
    Pass pass;
    const std::vector<NetworkKernelFusion::NetworkLayer>& layers;
    std::map<const Layer*, size_t> index;

    // What the layer waits for before it starts in the pass.
    [[nodiscard]] const std::vector<NetworkKernelFusion::Awaited>& awaitedBy(size_t layer) const { return pass == Pass::Backward ? layers[layer].gradients : layers[layer].features; }
    [[nodiscard]] const std::vector<NetworkKernelFusion::Awaited>& awaitedBy(const Layer* layer) const { return awaitedBy(index.at(layer)); }

    // Whether the tensor is there before `layer` starts, by the order of the pass itself: whether `layer` waits for the
    // layers that write it, or for others that do.
    [[nodiscard]] bool arrivesBefore(const NetworkKernelFusion::Awaited& tensor, const Layer* layer) const {
        std::set<size_t> before;
        std::vector<size_t> follow = {index.at(layer)};
        while (!follow.empty()) {
            const size_t at = follow.back();
            follow.pop_back();
            for (const NetworkKernelFusion::Awaited& waits_for : awaitedBy(at))
                for (const size_t writer : waits_for.written_by)
                    if (before.insert(writer).second) follow.push_back(writer);
        }
        return !tensor.written_by.empty() && std::all_of(tensor.written_by.begin(), tensor.written_by.end(), [&](size_t writer) { return before.contains(writer); });
    }
};

// A stage a layer launches in the pass.
struct Stage {
    const LayerInPass* of = nullptr;
    size_t index = 0;
    const StageFusionOffer* offer = nullptr;
    std::vector<Tensor> made;           // what its kernel writes: the offer's outputs, or the one of them
    std::optional<size_t> only_reader;  // the one stage that reads what it writes, where there is one and nothing else does
    size_t depth = 0;                   // stages before it, along only_reader

    // What the stage does beside its kernel in a group.
    [[nodiscard]] PlanFusion::Launches launches() const {
        if (made.size() == offer->outputs.size()) return PlanFusion::Launches::Nothing;
        return offer->stage->payload->restFinishesFused() ? PlanFusion::Launches::TheFinish : PlanFusion::Launches::TheRest;
    }
};

// The names a sequence's tensors have, by their memory, in the order they are first asked for: equal groups of a network
// get equal names, and so equal sources, one compile and one contest for all of them. A memory that is written gets a new
// name, for the gradients of a backward take turns in the same memory.
class TensorNames {
   public:
    std::string read(const Tensor& tensor) {
        const auto found = names_.find(addressOf(tensor));
        return found != names_.end() ? found->second : written(tensor);
    }
    std::string written(const Tensor& tensor) {
        const std::string name = "t" + std::to_string(tensors_.size());
        tensors_.emplace(name, tensor);
        return names_[addressOf(tensor)] = name;
    }
    [[nodiscard]] const std::unordered_map<std::string, Tensor>& tensors() const { return tensors_; }

   private:
    std::map<const void*, std::string> names_;  // as it is now
    std::unordered_map<std::string, Tensor> tensors_;
};

using Chain = std::vector<size_t>;  // of stages, in the order they run: each alone reads what the one before it writes

// The stages' kernels, one a stage, and the names in them of what each stage reads (its offer's inputs) and its kernel
// makes; or why there are none.
struct Sequence {
    std::vector<FusableKernel> kernels;
    std::vector<std::vector<std::string>> read, made;
    std::unordered_map<std::string, Tensor> tensors;
    std::string why_not;
};

Sequence sequenceOf(const std::vector<Stage>& stages, const Chain& chain) {
    Sequence sequence;
    TensorNames names;
    for (const size_t s : chain) {
        std::vector<std::string>& read = sequence.read.emplace_back();
        std::map<const void*, std::string> written;
        StageFusion fusion = stages[s].offer->fusion([&](const Tensor& tensor) { return read.emplace_back(names.read(tensor)); },
                                                     [&](const Tensor& tensor) { return written[addressOf(tensor)] = names.written(tensor); });
        if (fusion.kernels.size() > 1) fusion = StageFusion::no("it launches several kernels");
        if (!fusion.fusable()) return Sequence{{}, {}, {}, {}, fusion.why_not};
        sequence.kernels.push_back(std::move(fusion.kernels.front()));
        std::vector<std::string>& made = sequence.made.emplace_back();
        for (const Tensor& tensor : stages[s].made) made.push_back(written.at(addressOf(tensor)));
    }
    sequence.tensors = names.tensors();
    return sequence;
}

// The other stages of the layer of a chain's stage, from `begin` to before `end`.
std::vector<size_t> othersOfLayer(const std::vector<Stage>& stages, const Chain& chain, const Stage& of, size_t begin, size_t end) {
    std::vector<size_t> others;
    for (size_t index = begin; index < end; ++index)
        if (std::none_of(chain.begin(), chain.end(), [&](size_t s) { return stages[s].of == of.of && stages[s].index == index; })) others.push_back(index);
    return others;
}

bool madeBefore(const std::vector<Stage>& stages, const Chain& chain, size_t position, const Tensor& tensor) {
    return std::any_of(chain.begin(), chain.begin() + static_cast<std::ptrdiff_t>(position), [&](size_t s) { return anySameMemory(stages[s].made, tensor); });
}

// The place in a chain of the stage at whose turn it is launched (NetworkKernelFusion.h, 2).
size_t launchingPlace(Pass pass, const std::vector<Stage>& stages, const Chain& chain) {
    if (pass == Pass::Backward) return 0;
    for (size_t c = chain.size(); c-- > 0;)
        if (stages[chain[c]].offer->reads_plan_temporary) return c;
    return chain.size() - 1;
}

// Why a stage of a forward cannot run at the launching one's turn, which is its own or later; empty where it can.
std::string whyNotLater(const std::vector<Stage>& stages, const Chain& chain, size_t place, const Stage& launching) {
    const Stage& stage = stages[chain[place]];
    if (stage.launches() == PlanFusion::Launches::TheFinish) return "its stage finishes what the kernel begins";
    // The stages of its plan that it is moved past.
    const std::vector<size_t> passed = othersOfLayer(stages, chain, stage, stage.index + 1, stage.of == launching.of ? launching.index : stage.of->stageCount());
    if (stage.offer->reads_plan_temporary && (stage.of != launching.of || !passed.empty())) return "it reads a temporary of its plan";
    for (const Tensor& input : stage.offer->inputs)
        if (!madeBefore(stages, chain, place, input))
            for (const size_t index : passed)
                if (stage.of->writes(index, input) != Access::No) return "a stage after it may write over what it reads";
    return {};
}

// Why a stage cannot run at the launching one's turn, which is before its own; empty where it can.
std::string whyNotEarlier(const Network& network, const std::vector<Stage>& stages, const Chain& chain, size_t place, const Stage& launching) {
    const Stage& stage = stages[chain[place]];
    const bool in_launching = stage.of == launching.of;
    // The stages of its plan that it is moved before.
    const std::vector<size_t> passed = othersOfLayer(stages, chain, stage, in_launching ? launching.index + 1 : 0, stage.index);
    if ((stage.offer->reads_plan_temporary || stage.offer->writes_plan_temporary) && (!in_launching || !passed.empty())) return "it uses a temporary of its plan";
    // What the stage still launches itself could read what is no longer written.
    if (stage.launches() == PlanFusion::Launches::TheRest) return "its stage launches other kernels too";
    // All it reads must be there already. What its layer waits for, and the chain does not make, must have come before the
    // launching layer starts.
    const std::vector<NetworkKernelFusion::Awaited>& awaited = network.awaitedBy(stage.of->layer());
    if (!in_launching)
        for (const NetworkKernelFusion::Awaited& tensor : awaited)
            if ((tensor.tensor.valuesReleased() || !madeBefore(stages, chain, place, tensor.tensor)) && !network.arrivesBefore(tensor, launching.of->layer())) return "its layer waits for another tensor";
    for (const Tensor& input : stage.offer->inputs) {
        if (madeBefore(stages, chain, place, input)) continue;
        for (const size_t index : passed)
            if (stage.of->writes(index, input) != Access::No) return "a stage before it may write what it reads";
        // A backward reads the forward's tensors and its parameters, which its own optimizer writes after it. A forward's
        // parameters may have been written since the last batch, by what the layer waits for at its own turn.
        if (network.pass != Pass::Backward && !in_launching &&
            std::none_of(awaited.begin(), awaited.end(), [&](const NetworkKernelFusion::Awaited& tensor) { return !tensor.tensor.valuesReleased() && sameMemory(tensor.tensor, input); }))
            return "it reads what its layer may have to wait for";
    }
    return {};
}

// Why the stages of a chain cannot be launched together at the turn of the one that launches it; empty where they can.
std::string whyNotTogether(const Network& network, const std::vector<Stage>& stages, const Chain& chain) {
    const size_t launching_place = launchingPlace(network.pass, stages, chain);
    const Stage &launching = stages[chain[launching_place]], &last = stages[chain.back()];
    for (size_t c = 0; c < chain.size(); ++c) {
        const Stage& stage = stages[chain[c]];
        if (network.pass != Pass::Backward)
            for (const Tensor& input : stage.offer->inputs)
                if (!madeBefore(stages, chain, c, input))
                    for (const size_t s : chain)
                        for (const Tensor& made : stages[s].made)
                            if (overlap(made, input)) return "one writes over what another reads";
        std::string why_not;
        if (c > launching_place) {
            why_not = whyNotEarlier(network, stages, chain, c, launching);
        } else if (network.pass != Pass::Backward) {
            why_not = whyNotLater(stages, chain, c, launching);
        }
        if (!why_not.empty()) return why_not;
        if (c < launching_place) continue;
        // What the chain writes is written before these of the plan's stages run, and so must be nothing to them. (To the
        // other layers it is not. A forward's tensors have memory of their own. A gradient's is free once the layers after
        // the one that writes it have read theirs, and of those only the chain's own have not: all they wait for but the
        // chain has come. See StampedNetwork::poolBackwardTensors.)
        const std::vector<size_t> later = othersOfLayer(stages, chain, stage, stage.of == launching.of && stage.of->runsInOrder() ? launching.index + 1 : 0,
                                                       stage.of == last.of ? last.index : stage.of->stageCount());
        for (const size_t index : later)
            for (const size_t s : chain)
                for (const Tensor& made : stages[s].made)
                    if (stage.of->reads(index, made) != Access::No ||
                        stage.of->writes(index, made) != Access::No)
                        return "a stage of its layer may use what is written earlier than before";
    }
    return {};
}

// Why tensors of the sequence cannot be in the memory they are in when its kernels are one; empty where they can. Two in
// the same memory are its earlier and its later value: fine where a thread reads and writes the same element, not where
// it reads others' (a convolution its gradient), where a kernel's pointers are __restrict__ (KernelSource::separate_memory),
// or where the earlier is filled with NaN once it has been read.
std::string whyNotInPlace(const Sequence& sequence) {
    const bool separate = std::any_of(sequence.kernels.begin(), sequence.kernels.end(), [](const FusableKernel& kernel) { return kernel.source.separate_memory; });
    const auto elementwise = [&](const std::string& name) {
        for (const FusableKernel& kernel : sequence.kernels)
            for (const std::vector<KernelStitcher::KernelPort>* ports : {&kernel.source.inputs, &kernel.source.outputs})
                for (const KernelStitcher::KernelPort& port : *ports)
                    if (port.tensor == name && port.access != KernelStitcher::PortAccess::Elementwise) return false;
        return true;
    };
    for (const std::vector<std::string>& made : sequence.made)
        for (const std::string& name : made)
            for (const auto& [other, tensor] : sequence.tensors) {
                const Tensor& written = sequence.tensors.at(name);
                if (other == name || !overlap(written, tensor)) continue;
                if (!sameMemory(written, tensor) || written.getDataType() != tensor.getDataType() || written.getArraySizeInBytes() != tensor.getArraySizeInBytes() ||
                    separate || !elementwise(name) || !elementwise(other) || CustomLayer::poisonsErrorInputs())
                    return "one writes over what another reads";
            }
    return {};
}

// Finds each stage's only reader. A tensor that something not known to read it exactly may read has none.
void findReaders(Pass pass, std::vector<Stage>& stages, const std::map<const Layer*, std::vector<size_t>>& stages_of) {
    for (size_t s = 0; s < stages.size(); ++s) {
        Stage& stage = stages[s];
        if (stage.offer == nullptr) continue;
        std::set<size_t> readers;
        bool others = false;
        for (const Tensor& output : stage.made) {
            const auto readIn = [&](const Layer* layer) {
                bool found = false;
                for (const size_t other : stages_of.at(layer)) {
                    if (other == s) continue;
                    const Access reads = stages[other].of->reads(stages[other].index, output);
                    others = others || reads == Access::Unknown;
                    if (reads == Access::Yes) {
                        readers.insert(other);
                        found = true;
                    }
                }
                others = others || stages[stages_of.at(layer).front()].of->outputCopiesRead(output);
                return found;
            };
            (void)readIn(stage.of->layer());
            const std::vector<Layer*> layers = stage.of->readersOf(output);
            for (const Layer* layer : layers) others = others || !stages_of.contains(layer) || !readIn(layer);
            // A backward's other outputs are its parameters' gradients, which its optimizer reads.
            others = others || (pass == Pass::Backward && layers.empty() && stage.of->isOutput(output));
        }
        if (!others && readers.size() == 1) stage.only_reader = *readers.begin();
    }
}

std::string passName(Pass pass) {
    return pass == Pass::Training ? "training forward" : pass == Pass::Evaluation ? "evaluation forward" : "backward";
}

void note(const std::string& what) {
    if (detail::planAuditEnabled()) detail::emitPlanAuditNote("kernel-fusion", what);
}

// A chain of two or more stages, about to be one kernel or few.
struct Joined {
    const Chain* members = nullptr;
    Sequence sequence;
    // Stored: what the last stage writes, and in a training forward what a backward reads. The others are between them.
    std::set<std::string> stored;
    std::vector<std::pair<std::string, uint64_t>> between;
    struct Operand {
        MemoryTimeline::Use use;
        std::optional<uint64_t> since;  // MemoryTimeline::bytesSince
    };
    std::map<std::string, Operand> operands;  // what its kernels read that it does not make
    size_t place = 0;                         // in the timeline
};

// Whether two groups are the same kernels on tensors of the same names, dtypes and sizes.
bool sameKernels(const Joined& a, const Joined& b) {
    return a.stored == b.stored && std::equal(a.sequence.kernels.begin(), a.sequence.kernels.end(), b.sequence.kernels.begin(), b.sequence.kernels.end(),
                                              [](const FusableKernel& x, const FusableKernel& y) { return x.source == y.source; });
}

Joined joinedOf(Pass pass, const std::vector<Stage>& stages, const Chain& members) {
    Joined joined;
    joined.members = &members;
    joined.sequence = sequenceOf(stages, members);
    if (!joined.sequence.why_not.empty()) throw std::logic_error("Kernel fusion: a stage withdrew its kernel: " + joined.sequence.why_not);
    std::set<std::string> made;
    for (size_t m = 0; m < members.size(); ++m) {
        const Stage& stage = stages[members[m]];
        for (const KernelStitcher::KernelPort& port : joined.sequence.kernels[m].source.inputs)
            if (!made.contains(port.tensor)) joined.operands.emplace(port.tensor, Joined::Operand{useOf(joined.sequence.tensors.at(port.tensor)), {}});
        // Only the layer that makes a tensor between two stages and the one that reads it have it.
        for (size_t o = 0; o < stage.made.size(); ++o) {
            const Tensor& output = stage.made[o];
            const std::string& name = joined.sequence.made[m][o];
            made.insert(name);
            if (m + 1 == members.size() ||
                (pass == Pass::Training && (stage.of->backwardMayRead(output) || stages[members[m + 1]].of->backwardMayRead(output)))) {
                joined.stored.insert(name);
            } else {
                joined.between.emplace_back(name, output.getArraySizeInBytes());
            }
        }
    }
    return joined;
}

std::string described(const NetworkKernelFusion::Group& group) {
    std::string text = passName(group.pass) + ":";
    for (size_t k = 0; k < group.kernels.size(); ++k) text += (k == 0 ? " " : " + ") + group.layers[k] + " " + group.kernels[k];
    return text;
}

std::string outcomeOf(const NetworkKernelFusion::Group& group) {
    if (!group.failure.empty()) return "not fused, it failed: " + group.failure;
    std::string text = group.fused ? std::to_string(group.kernels.size()) + " kernels in " + std::to_string(group.launches) + ", " +
                                         std::to_string(group.unwritten_bytes) + " bytes no longer written"
                                   : "not fused, faster apart";
    const auto megabytes = [](uint64_t bytes) {
        char digits[32];
        std::snprintf(digits, sizeof(digits), "%.1f MB", static_cast<double>(bytes) / 1e6);
        return std::string(digits);
    };
    for (const NetworkKernelFusion::Operand& operand : group.operands)
        text += "; reads " + megabytes(operand.bytes) + (operand.since.has_value() ? " used " + megabytes(*operand.since) + " ago" : " from memory");
    for (const StitchedKernels::Unit& unit : group.units) {
        for (const StitchedKernels::Timed& timed : unit.timed) {
            const char* const way = timed.grouping == KernelStitcher::Grouping::Separate         ? "apart"
                                    : timed.grouping == KernelStitcher::Grouping::SensitiveAlone ? "the sensitive one alone"
                                                                                                 : "fused";
            char microseconds[32];
            std::snprintf(microseconds, sizeof(microseconds), "%.1f us", timed.microseconds);
            text += std::string("; ") + way + (timed.at_limit ? " at the limit " : " ") + (timed.failure.empty() ? microseconds : timed.failure.c_str()) +
                    (timed.chosen ? " (chosen)" : "");
        }
        if (unit.cached) text += "; from an equal group's timing";
    }
    return text;
}

}  // namespace

NetworkKernelFusion::NetworkKernelFusion(std::function<std::vector<NetworkLayer>()> network, bool inference_only) : network_(std::move(network)), inference_only_(inference_only) {
    for (const NetworkLayer& layer : network_()) {
        if (auto* const custom = dynamic_cast<CustomLayer*>(layer.layer)) expressions_.push_back(custom);
        if (auto* const own = dynamic_cast<OwnKernels*>(layer.layer)) own_kernels_.push_back(own);
    }
    fuse();
}

std::vector<uint64_t> NetworkKernelFusion::generationsNow() const {
    std::vector<uint64_t> generations;
    for (const CustomLayer* layer : expressions_) generations.push_back(layer->plansGeneration());
    for (const OwnKernels* own : own_kernels_) generations.push_back(own->ownKernelsGeneration());
    return generations;
}

void NetworkKernelFusion::beforeForward() {
    {
        ScopedKernelFusion keeps_offers(true);
        for (CustomLayer* layer : expressions_) layer->compileAgainIfPending();
    }
    if (generationsNow() != generations_) fuse();
}

void NetworkKernelFusion::fuse() {
    const auto start = std::chrono::steady_clock::now();
    ScopedGpuAllocationContext label("kernel_fusion");
    groups_.clear();
    const std::vector<NetworkLayer> network = network_();
    if (!inference_only_) (void)fusePass(Pass::Backward, network, fusePass(Pass::Training, network, {}));
    (void)fusePass(Pass::Evaluation, network, {});
    for (OwnKernels* own : own_kernels_) own->kernelFusionDone();
    generations_ = generationsNow();
    milliseconds_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    size_t fused = 0;
    for (const Group& group : groups_) fused += group.fused ? 1 : 0;
    note(std::to_string(fused) + " groups of kernels fused, in " + std::to_string(static_cast<long long>(milliseconds_)) + " ms");
}

MemoryTimeline NetworkKernelFusion::fusePass(Pass pass, const std::vector<NetworkLayer>& layers, MemoryTimeline earlier) {
    Network network{pass, layers, {}};
    std::vector<std::unique_ptr<LayerInPass>> in_pass;
    for (size_t i = 0; i < layers.size(); ++i) {
        network.index.emplace(layers[i].layer, i);
        if (auto* const custom = dynamic_cast<CustomLayer*>(layers[i].layer)) {
            if (std::shared_ptr<StampedExecutionPlan> plan = custom->planIn(pass)) in_pass.push_back(std::make_unique<ExpressionInPass>(custom, pass, std::move(plan)));
        } else if (auto* const own = dynamic_cast<OwnKernels*>(layers[i].layer)) {
            own->setOwnKernelFusion(pass, nullptr);
            if (std::vector<OwnKernels::Launch> launches = own->ownLaunchesIn(pass); !launches.empty())
                in_pass.push_back(std::make_unique<OwnInPass>(layers[i].layer, own, pass, std::move(launches)));
        }
    }
    std::vector<Stage> stages;
    std::map<const Layer*, std::vector<size_t>> stages_of;
    for (const std::unique_ptr<LayerInPass>& layer : in_pass) {
        layer->setFusion(nullptr);
        for (size_t index = 0; index < layer->stageCount(); ++index) {
            stages_of[layer->layer()].push_back(stages.size());
            Stage stage;
            stage.of = layer.get();
            stage.index = index;
            stage.offer = layer->offer(index);
            if (stage.offer != nullptr) stage.made = stage.offer->fusedOutputs();
            stages.push_back(std::move(stage));
        }
    }
    findReaders(pass, stages, stages_of);

    // The stages in an order in which each comes after those it reads, and what may run into each: the stages it alone
    // reads, the deepest first.
    std::vector<std::vector<size_t>> before(stages.size());
    for (size_t s = 0; s < stages.size(); ++s)
        if (stages[s].only_reader.has_value()) before[*stages[s].only_reader].push_back(s);
    std::vector<size_t> order;
    std::vector<bool> visited(stages.size(), false);
    const std::function<void(size_t)> visit = [&](size_t s) {
        if (visited[s]) return;
        visited[s] = true;
        for (const size_t earlier : before[s]) {
            visit(earlier);
            stages[s].depth = std::max(stages[s].depth, stages[earlier].depth + 1);
        }
        std::stable_sort(before[s].begin(), before[s].end(), [&](size_t a, size_t b) { return stages[a].depth > stages[b].depth; });
        order.push_back(s);
    };
    for (size_t s = 0; s < stages.size(); ++s) visit(s);

    std::vector<Chain> found;
    std::vector<size_t> chain_of(stages.size(), 0);
    for (const size_t s : order) {
        bool joined = false;
        if (stages[s].offer != nullptr) {
            for (const size_t earlier : before[s]) {
                Chain chain = found[chain_of[earlier]];
                chain.push_back(s);
                std::string why_not = whyNotTogether(network, stages, chain);
                if (why_not.empty()) {
                    const Sequence sequence = sequenceOf(stages, chain);
                    why_not = !sequence.why_not.empty() ? sequence.why_not : whyNotInPlace(sequence);
                    if (why_not.empty()) {
                        std::vector<KernelSource> sources;
                        for (const FusableKernel& kernel : sequence.kernels) sources.push_back(kernel.source);
                        const KernelSource next = std::move(sources.back());
                        sources.pop_back();
                        why_not = KernelStitcher::whyNotFused(sources, next);
                    }
                }
                if (why_not.empty()) {
                    found[chain_of[earlier]] = std::move(chain);
                    chain_of[s] = chain_of[earlier];
                    joined = true;
                    break;
                }
                note(passName(pass) + ": " + stages[s].of->label() + " stage " + std::to_string(stages[s].index) + " is not fused after " +
                     stages[earlier].of->label() + ": " + why_not);
            }
        }
        if (!joined) {
            chain_of[s] = found.size();
            found.push_back({s});
        }
    }

    std::vector<Joined> joined;
    std::map<size_t, size_t> joined_of;  // by stage
    for (const Chain& members : found) {
        if (members.size() < 2) continue;
        for (const size_t member : members) joined_of.emplace(member, joined.size());
        joined.push_back(joinedOf(pass, stages, members));
    }
    const auto launching_of = [&](const Chain& members) { return members[launchingPlace(pass, stages, members)]; };

    // What the pass's launches use, in the order the layers run, every group one launch: most will be.
    MemoryTimeline timeline = std::move(earlier);
    const auto addLayer = [&](const NetworkLayer& of_network) {
        const auto own = stages_of.find(of_network.layer);
        if (own == stages_of.end()) {
            timeline.add(pass == Pass::Backward ? of_network.backward : of_network.forward, of_network.loads);
            return;
        }
        const std::vector<std::vector<MemoryTimeline::Use>> of_stages = stages[own->second.front()].of->uses();
        for (const size_t s : own->second) {
            const Stage& stage = stages[s];
            const auto in = joined_of.find(s);
            if (in == joined_of.end()) {
                timeline.add(of_stages[stage.index]);
            } else if (stage.launches() == PlanFusion::Launches::TheRest) {  // (What finishes a kernel uses little.)
                std::vector<MemoryTimeline::Use> uses = of_stages[stage.index];
                std::erase_if(uses, [&](const MemoryTimeline::Use& use) {
                    return std::any_of(stage.made.begin(), stage.made.end(), [&](const Tensor& made) { return useOf(made).address == use.address; });
                });
                timeline.add(std::move(uses));
            }
            if (in == joined_of.end() || launching_of(*joined[in->second].members) != s) continue;
            Joined& group = joined[in->second];
            group.place = timeline.size();
            std::vector<MemoryTimeline::Use> uses;
            for (const auto& [name, operand] : group.operands) uses.push_back(operand.use);
            for (const std::string& name : group.stored) uses.push_back(useOf(group.sequence.tensors.at(name)));
            timeline.add(std::move(uses));
        }
    };
    if (pass == Pass::Backward) {
        std::for_each(layers.rbegin(), layers.rend(), addLayer);
    } else {
        std::for_each(layers.begin(), layers.end(), addLayer);
    }

    // Where each group's operands are. What has just been loaded is put where another group of the same kernels has it: a
    // network's first block is timed as the others are, for a batch comes in by copies on the same stream (NetworkInput).
    const uint64_t cache = joined.empty() ? 0 : ContestColdStart::bytes(stages[launching_of(*joined.front().members)].of->stream().getGpuNum());
    for (Joined& group : joined)
        for (auto& [name, operand] : group.operands) operand.since = timeline.bytesSince(operand.use, group.place, 2 * cache);
    for (Joined& group : joined) {
        for (auto& [name, operand] : group.operands) {
            if (!timeline.justLoaded(operand.use, group.place)) continue;
            const auto other = std::find_if(joined.begin(), joined.end(), [&](const Joined& candidate) {
                return sameKernels(candidate, group) && !timeline.justLoaded(candidate.operands.at(name).use, candidate.place);
            });
            if (other != joined.end()) operand.since = other->operands.at(name).since;
        }
    }

    std::map<const LayerInPass*, std::shared_ptr<PlanFusion>> fusions;
    for (const Joined& chain : joined) {
        const Chain& members = *chain.members;
        const Sequence& sequence = chain.sequence;
        const Stage& launching = stages[launching_of(members)];

        Group group;
        group.pass = pass;
        for (size_t m = 0; m < members.size(); ++m) {
            group.layers.push_back(stages[members[m]].of->label());
            group.kernels.push_back(sequence.kernels[m].source.label);
        }
        StitchedKernels::LastUses last_uses;
        for (const auto& [name, operand] : chain.operands) {
            if (operand.since.has_value()) last_uses.emplace(name, *operand.since);
            group.operands.push_back({operand.use.bytes, operand.since});
        }
        std::shared_ptr<const StitchedKernels::Bound> launch;
        try {
            Stream stream = launching.of->stream();
            const StitchedKernels stitched(sequence.kernels, chain.stored, last_uses, stream);
            group.units = stitched.units();
            group.launches = stitched.kernels().size();
            group.fused = group.launches < members.size();
            if (group.fused) {
                launch = std::make_shared<const StitchedKernels::Bound>(stitched.bind(sequence.tensors, stream.getGpuNum()));
                for (const auto& [name, bytes] : chain.between)
                    if (!stitched.tensors().contains(name)) group.unwritten_bytes += bytes;
            }
        } catch (const std::exception& error) {
            // The layers can run as stamped (the contest may have found no memory for its operands). Said aloud, for a
            // network that should be fused is then slower than it looks.
            group.fused = false;
            group.failure = error.what();
            std::fprintf(stderr, "Thor kernel fusion: %s: %s\n", described(group).c_str(), outcomeOf(group).c_str());
        }
        note(described(group) + ": " + outcomeOf(group));
        if (launch != nullptr) {
            for (const size_t member : members) {
                std::shared_ptr<PlanFusion>& fusion = fusions[stages[member].of];
                if (fusion == nullptr) {
                    fusion = std::make_shared<PlanFusion>();
                    fusion->stages.assign(stages[member].of->stageCount(), PlanFusion::Launches::AsStamped);
                }
                fusion->stages[stages[member].index] = stages[member].launches();
            }
            fusions.at(launching.of)->launched_at.emplace(launching.index, std::move(launch));
        }
        groups_.push_back(std::move(group));
    }
    for (const Stage& stage : stages) {
        const auto fusion = fusions.find(stage.of);
        const bool fused = fusion != fusions.end() && fusion->second->stages[stage.index] != PlanFusion::Launches::AsStamped;
        if (!fused && stage.offer != nullptr && stage.offer->stamped != nullptr) stage.offer->stamped->releaseFusionMemory();
    }
    for (const auto& [layer, fusion] : fusions) layer->setFusion(fusion);
    return timeline;
}

}  // namespace ThorImplementation

#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"

#include "Utilities/Common/ContestColdStart.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/ConvolutionStage.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"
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

std::optional<uint64_t> cache_for_fusion;  // ScopedCacheForFusion's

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

// Whether the stage's kernels are cuBLASLt's or cuDNN's, or most of them are.
bool runsLibraryKernels(StampedStageKind kind) {
    switch (kind) {
        case StampedStageKind::Matmul:
        case StampedStageKind::Einsum:
        case StampedStageKind::EinsumBackward:
        case StampedStageKind::Attention:
        case StampedStageKind::AttentionBackward:
        case StampedStageKind::Softmax:
        case StampedStageKind::Convolution:
        case StampedStageKind::ConvolutionBackward:
        case StampedStageKind::Fp8Convolution:
            return true;
        default:
            return false;
    }
}

// Whether the stage reads what comes into it by windows, so that nothing before it can be made in its loop.
bool readsWindows(StampedStageKind kind) {
    return kind == StampedStageKind::DirectConvNd || kind == StampedStageKind::DirectConvNdBackward || kind == StampedStageKind::DirectConv1d ||
           kind == StampedStageKind::DirectConv1dBackward;
}

MemoryTimeline::Use useOf(const Tensor& tensor) { return {reinterpret_cast<uintptr_t>(addressOf(tensor)), tensor.getArraySizeInBytes()}; }

// A layer in a pass: the stages it launches there, and who reads what they write.
class LayerInPass {
   public:
    virtual ~LayerInPass() = default;

    [[nodiscard]] virtual Layer* layer() const = 0;
    [[nodiscard]] virtual std::string label() const = 0;
    [[nodiscard]] virtual size_t stageCount() const = 0;
    [[nodiscard]] virtual const StageFusionOffer* offer(size_t stage) const = 0;  // null: its kernels are not to be fused
    [[nodiscard]] virtual std::string whyNotOffered(size_t stage) const = 0;     // of one with no offer
    [[nodiscard]] virtual std::string kindName(size_t stage) const = 0;
    [[nodiscard]] virtual bool isLibrarys(size_t stage) const = 0;  // cuBLASLt's or cuDNN's kernels
    [[nodiscard]] virtual bool isWindowed(size_t stage) const = 0;  // readsWindows
    [[nodiscard]] virtual Access reads(size_t stage, const Tensor& tensor) const = 0;
    [[nodiscard]] virtual Access writes(size_t stage, const Tensor& tensor) const = 0;
    [[nodiscard]] virtual bool outputCopiesRead(const Tensor& tensor) const = 0;  // after the stages
    [[nodiscard]] virtual bool isOutput(const Tensor& tensor) const = 0;
    [[nodiscard]] virtual bool runsInOrder() const = 0;  // its stages one after another on one stream
    struct Uses {
        std::vector<MemoryTimeline::Use> reads, writes;
    };
    [[nodiscard]] virtual std::vector<Uses> uses() const = 0;  // by stage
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
    [[nodiscard]] std::string whyNotOffered(size_t stage) const override {
        if (pass_ != Pass::Backward && !plan_->runsInOrder()) return "its plan's stages run beside each other";
        if (plan_->stageTakesRuntimeScalars(stage)) return "it takes a runtime scalar";
        const StageIoDiagnostic io = plan_->stageIoDiagnostics().at(stage);
        for (const std::vector<StageTensorDiagnostic>* tensors : {&io.reads, &io.writes})
            for (const StageTensorDiagnostic& tensor : *tensors)
                if (!tensor.strides_elements.empty()) return "it reads or writes part of a tensor";
        return "its stage is no single launch on whole tensors";
    }
    [[nodiscard]] std::string kindName(size_t stage) const override { return stampedStageKindName(plan_->stageKind(stage)); }
    [[nodiscard]] bool isLibrarys(size_t stage) const override { return runsLibraryKernels(plan_->stageKind(stage)); }
    [[nodiscard]] bool isWindowed(size_t stage) const override { return readsWindows(plan_->stageKind(stage)); }
    [[nodiscard]] Access reads(size_t stage, const Tensor& tensor) const override { return plan_->stageReads(stage, tensor); }
    [[nodiscard]] Access writes(size_t stage, const Tensor& tensor) const override { return plan_->stageWrites(stage, tensor); }
    [[nodiscard]] bool outputCopiesRead(const Tensor& tensor) const override { return plan_->outputCopiesRead(tensor); }
    [[nodiscard]] bool isOutput(const Tensor& tensor) const override { return plan_->isOutput(tensor); }
    [[nodiscard]] bool runsInOrder() const override { return plan_->runsInOrder(); }
    [[nodiscard]] std::vector<Uses> uses() const override {
        std::vector<Uses> uses;
        for (const StageIoDiagnostic& io : plan_->stageIoDiagnostics()) {
            Uses& stage = uses.emplace_back();
            for (const StageTensorDiagnostic& tensor : io.reads) stage.reads.push_back({tensor.address, tensor.bytes});
            for (const StageTensorDiagnostic& tensor : io.writes) stage.writes.push_back({tensor.address, tensor.bytes});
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
    [[nodiscard]] std::string whyNotOffered(size_t) const override { return "its layer does not offer it"; }
    [[nodiscard]] std::string kindName(size_t) const override {
        const std::string label = own_->ownKernelsLabel();
        return label.substr(0, label.find('#'));
    }
    [[nodiscard]] bool isLibrarys(size_t) const override { return false; }
    [[nodiscard]] bool isWindowed(size_t) const override { return false; }
    [[nodiscard]] Access reads(size_t stage, const Tensor& tensor) const override { return any(launches_[stage].reads, tensor); }
    [[nodiscard]] Access writes(size_t stage, const Tensor& tensor) const override { return any(launches_[stage].writes, tensor); }
    [[nodiscard]] bool outputCopiesRead(const Tensor&) const override { return false; }
    [[nodiscard]] bool isOutput(const Tensor& tensor) const override {
        return std::any_of(launches_.begin(), launches_.end(), [&](const OwnKernels::Launch& launch) { return anySameMemory(launch.writes, tensor); });
    }
    [[nodiscard]] bool runsInOrder() const override { return true; }
    [[nodiscard]] std::vector<Uses> uses() const override {
        std::vector<Uses> uses;
        for (const OwnKernels::Launch& launch : launches_) {
            Uses& stage = uses.emplace_back();
            stage.reads = launch.read_parts;
            stage.writes = launch.written_parts;
            if (stage.reads.empty())
                for (const Tensor& tensor : launch.reads) stage.reads.push_back(useOf(tensor));
            if (stage.writes.empty())
                for (const Tensor& tensor : launch.writes) stage.writes.push_back(useOf(tensor));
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

std::string passName(Pass pass) {
    return pass == Pass::Training ? "training forward" : pass == Pass::Evaluation ? "evaluation forward" : "backward";
}

void note(const std::string& what) {
    if (detail::planAuditEnabled()) detail::emitPlanAuditNote("kernel-fusion", what);
}

// The network of a pass.
struct Network {
    Pass pass;
    const std::vector<NetworkKernelFusion::NetworkLayer>& layers;
    std::map<const Layer*, size_t> index;
    uint64_t cache = 0;  // the device's L2 in bytes; 0: not known

    // What the layer waits for before it starts in the pass.
    [[nodiscard]] const std::vector<NetworkKernelFusion::Awaited>& awaitedBy(size_t layer) const { return pass == Pass::Backward ? layers[layer].gradients : layers[layer].features; }
    [[nodiscard]] const std::vector<NetworkKernelFusion::Awaited>& awaitedBy(const Layer* layer) const { return awaitedBy(index.at(layer)); }

    // The layers that `layer` waits for, and those that they do.
    [[nodiscard]] std::set<size_t> before(const Layer* layer) const {
        std::set<size_t> before;
        std::vector<size_t> follow = {index.at(layer)};
        while (!follow.empty()) {
            const size_t at = follow.back();
            follow.pop_back();
            for (const NetworkKernelFusion::Awaited& waits_for : awaitedBy(at))
                for (const size_t writer : waits_for.written_by)
                    if (before.insert(writer).second) follow.push_back(writer);
        }
        return before;
    }
    // Whether the tensor is there before `layer` starts, by the order of the pass itself.
    [[nodiscard]] bool arrivesBefore(const NetworkKernelFusion::Awaited& tensor, const Layer* layer) const {
        const std::set<size_t> before = this->before(layer);
        return !tensor.written_by.empty() && std::all_of(tensor.written_by.begin(), tensor.written_by.end(), [&](size_t writer) { return before.contains(writer); });
    }
};

// A stage a layer launches in the pass.
struct Stage {
    const LayerInPass* of = nullptr;
    size_t index = 0;
    const StageFusionOffer* offer = nullptr;
    size_t first_of_layer = 0;               // the place among the pass's stages of its layer's first
    std::vector<Tensor> made;                // what its kernel writes: the offer's outputs, or the one of them
    std::vector<std::set<size_t>> readers;   // of each of those, the stages of the pass
    bool is_read_elsewhere = false;          // something not known to be one of the stages may read one of them
    std::optional<size_t> reader;            // the one of the readers whose kernel may join its own
    size_t depth = 0;                        // stages before it, along `reader`
    size_t runs_at = 0;                      // the stage at whose turn its kernel is launched, by the chains so far

    [[nodiscard]] std::set<size_t> allReaders() const {
        std::set<size_t> all;
        for (const std::set<size_t>& of_one : readers) all.insert(of_one.begin(), of_one.end());
        return all;
    }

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

// A launch after what its layers queue before it (StageFusionOffer::before).
class LaunchAfter final : public FusedLaunch {
   public:
    LaunchAfter(std::vector<std::function<void(Stream&)>> before, std::shared_ptr<const FusedLaunch> launch) : before_(std::move(before)), launch_(std::move(launch)) {}
    void run(Stream& stream) const override {
        for (const std::function<void(Stream&)>& queue : before_) queue(stream);
        launch_->run(stream);
    }

   private:
    std::vector<std::function<void(Stream&)>> before_;
    std::shared_ptr<const FusedLaunch> launch_;
};

using Chain = std::vector<size_t>;  // of stages, in the order they run: each reads what the one before it writes

// Whether a stage outside the chain reads the o-th tensor that its stage s writes: it is then stored.
bool isReadOutside(const std::vector<Stage>& stages, const Chain& chain, size_t s, size_t o) {
    const std::set<size_t>& readers = stages[s].readers.at(o);
    return std::any_of(readers.begin(), readers.end(), [&](size_t reader) { return std::find(chain.begin(), chain.end(), reader) == chain.end(); });
}

// The stages' kernels, one a stage, and the names in them of what each stage reads (its offer's inputs and numbers) and its kernel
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
        if (!stages[chain[c]].offer->plan_temporaries_read.empty()) return c;
    return chain.size() - 1;
}

// Why a stage of a forward cannot run at the launching one's turn, which is its own or later; empty where it can.
std::string whyNotLater(const std::vector<Stage>& stages, const Chain& chain, size_t place, const Stage& launching) {
    const Stage& stage = stages[chain[place]];
    if (stage.launches() == PlanFusion::Launches::TheFinish) return "its stage finishes what the kernel begins";
    // The stages of its plan that it is moved past.
    const std::vector<size_t> passed = othersOfLayer(stages, chain, stage, stage.index + 1, stage.of == launching.of ? launching.index : stage.of->stageCount());
    if (!stage.offer->plan_temporaries_read.empty() && (stage.of != launching.of || !passed.empty())) return "it reads a temporary of its plan";
    for (const Tensor& input : stage.offer->inputs)
        if (!madeBefore(stages, chain, place, input))
            for (const size_t index : passed)
                if (stage.of->writes(index, input) != Access::No) return "a stage after it may write over what it reads";
    return {};
}

// Whether a stage's turn is after another's by the order of the pass: later in its plan, or in a layer that waits for the other's.
bool runsAfter(const Network& network, const Stage& stage, const Stage& other) {
    if (stage.of == other.of) return stage.index > other.index && stage.of->runsInOrder();
    return network.before(stage.of->layer()).contains(network.index.at(other.of->layer()));
}

// Why the other readers of what a stage of a forward writes cannot do with its being written at the launching one's turn,
// which is later than its own; empty where they can: they run after that by the order of the pass.
std::string whyNotReadLater(const Network& network, const std::vector<Stage>& stages, const Chain& chain, size_t place, const Stage& launching) {
    const Stage& stage = stages[chain[place]];
    for (size_t o = 0; o < stage.made.size(); ++o) {
        if (!isReadOutside(stages, chain, chain[place], o)) continue;
        for (const size_t reader : stage.readers[o])
            if (std::find(chain.begin(), chain.end(), reader) == chain.end() && !runsAfter(network, stages[stages[reader].runs_at], launching)) return "another reader of the tensor may run before it";
    }
    return {};
}

// Why a stage cannot run at the launching one's turn, which is before its own; empty where it can.
std::string whyNotEarlier(const Network& network, const std::vector<Stage>& stages, const Chain& chain, size_t place, const Stage& launching) {
    const Stage& stage = stages[chain[place]];
    const bool in_launching = stage.of == launching.of;
    // The stages of its plan that it is moved before.
    const std::vector<size_t> passed = othersOfLayer(stages, chain, stage, in_launching ? launching.index + 1 : 0, stage.index);
    const std::vector<Tensor>& temporaries = stage.offer->plan_temporaries_read;
    const bool reads_temporary = std::any_of(temporaries.begin(), temporaries.end(), [&](const Tensor& tensor) { return !madeBefore(stages, chain, place, tensor); });
    if ((reads_temporary || stage.offer->writes_plan_temporary) && (!in_launching || !passed.empty())) return "it uses a temporary of its plan";
    if (network.pass != Pass::Backward && !in_launching && !stage.offer->numbers.empty() && stage.offer->before == nullptr) return "its layer writes a number it reads at its own turn";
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
        // A tensor that a group stores for others than its own is there after the group.
        if (network.pass != Pass::Backward)
            for (const Stage& writer : stages)
                if (anySameMemory(writer.made, input) && &stages[writer.runs_at] != &writer && &stages[writer.runs_at] != &launching && !runsAfter(network, launching, stages[writer.runs_at]))
                    return "what it reads may be written later";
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
            if (why_not.empty() && c < launching_place) why_not = whyNotReadLater(network, stages, chain, c, launching);
        }
        if (!why_not.empty()) return why_not;
        if (c < launching_place) continue;
        // What the chain writes is written before these of the plan's stages run, and so must be nothing to them. (To the
        // other layers it is not. A forward's tensors have memory of their own. A gradient's is free once the layers after
        // the one that writes it have read theirs, and of those only the chain's own have not: all they wait for but the
        // chain has come. See StampedNetwork::poolBackwardTensors.) But to one that reads it, in a layer that waits for it.
        const std::vector<size_t> later = othersOfLayer(stages, chain, stage, stage.of == launching.of && stage.of->runsInOrder() ? launching.index + 1 : 0,
                                                       stage.of == last.of ? last.index : stage.of->stageCount());
        for (const size_t index : later)
            for (const size_t s : chain)
                for (size_t o = 0; o < stages[s].made.size(); ++o) {
                    const Tensor& made = stages[s].made[o];
                    if ((stage.of->reads(index, made) != Access::No && !stages[s].readers.at(o).contains(stage.first_of_layer + index)) || stage.of->writes(index, made) != Access::No)
                        return "a stage of its layer may use what is written earlier than before";
                }
    }
    return {};
}

// Why tensors of the sequence cannot be in the memory they are in when its kernels are one; empty where they can. Two in
// the same memory are its earlier and its later value: fine where a thread reads and writes the same element, not where
// it reads others' (a convolution its gradient), where a kernel's pointers are __restrict__ (KernelSource::separate_memory),
// or where the earlier is filled with NaN once it has been read, or read by others too. (The later may be: the chain's last
// always is.)
std::string whyNotInPlace(const std::vector<Stage>& stages, const Chain& chain, const Sequence& sequence) {
    std::map<std::string, size_t> read_outside;  // and the place in the chain of the stage that makes each
    for (size_t c = 0; c < chain.size(); ++c)
        for (size_t o = 0; o < sequence.made[c].size(); ++o)
            if (isReadOutside(stages, chain, chain[c], o)) read_outside.emplace(sequence.made[c][o], c);

    const bool separate = std::any_of(sequence.kernels.begin(), sequence.kernels.end(), [](const FusableKernel& kernel) { return kernel.source.separate_memory; });
    const auto elementwise = [&](const std::string& name) {
        for (const FusableKernel& kernel : sequence.kernels) {
            const bool peeks = kernel.source.body.find("@stitch peek") != std::string::npos;  // it reads elements beside a thread's own
            for (const std::vector<KernelStitcher::KernelPort>* ports : {&kernel.source.inputs, &kernel.source.outputs})
                for (const KernelStitcher::KernelPort& port : *ports)
                    if (port.tensor == name && (port.access != KernelStitcher::PortAccess::Elementwise || peeks)) return false;
        }
        return true;
    };
    for (size_t c = 0; c < chain.size(); ++c)
        for (const std::string& name : sequence.made[c])
            for (const auto& [other, tensor] : sequence.tensors) {
                const Tensor& written = sequence.tensors.at(name);
                if (other == name || !overlap(written, tensor)) continue;
                const auto earlier = read_outside.find(other);
                // The last of the chain writes over what the one before it makes, for it alone: in one kernel with it that is
                // never in memory, and by itself the stage runs so already.
                const bool only_passed_on = c > 0 && c + 1 == chain.size() && earlier == read_outside.end() && std::find(sequence.made[c - 1].begin(), sequence.made[c - 1].end(), other) != sequence.made[c - 1].end();
                if (only_passed_on && sameMemory(written, tensor) && !CustomLayer::poisonsErrorInputs()) continue;
                if (!sameMemory(written, tensor) || written.getDataType() != tensor.getDataType() || written.getArraySizeInBytes() != tensor.getArraySizeInBytes() ||
                    separate || !elementwise(name) || !elementwise(other) || CustomLayer::poisonsErrorInputs() ||
                    (earlier != read_outside.end() && earlier->second < c))
                    return "one writes over what another reads";
            }
    return {};
}

// Why the last stage of a chain cannot join the ones before it; empty where it can.
std::string whyNotOneKernel(const Network& network, const std::vector<Stage>& stages, const Chain& chain) {
    if (std::string why_not = whyNotTogether(network, stages, chain); !why_not.empty()) return why_not;
    const Sequence sequence = sequenceOf(stages, chain);
    if (!sequence.why_not.empty()) return sequence.why_not;
    if (std::string why_not = whyNotInPlace(stages, chain, sequence); !why_not.empty()) return why_not;
    std::vector<KernelSource> sources;
    for (const FusableKernel& kernel : sequence.kernels) sources.push_back(kernel.source);
    const KernelSource next = std::move(sources.back());
    sources.pop_back();
    return KernelStitcher::whyNotFused(sources, next);
}

// Finds the stages that read what each stage writes, and whether something else may.
void findReaders(Pass pass, std::vector<Stage>& stages, const std::map<const Layer*, std::vector<size_t>>& stages_of) {
    for (size_t s = 0; s < stages.size(); ++s) {
        Stage& stage = stages[s];
        stage.readers.resize(stage.made.size());
        if (stage.offer == nullptr) continue;
        bool& others = stage.is_read_elsewhere;
        for (size_t o = 0; o < stage.made.size(); ++o) {
            const Tensor& output = stage.made[o];
            const auto readIn = [&](const Layer* layer) {
                bool found = false;
                for (const size_t other : stages_of.at(layer)) {
                    if (other == s) continue;
                    // One after a stage of another layer that reads the tensor and writes over it (a gradient in the memory
                    // of the one it is made of, FusedEquation's inputToWriteOver) reads what that one wrote.
                    if (stages[other].of != stage.of &&
                        std::any_of(stages_of.at(layer).begin(), stages_of.at(layer).end(), [&](size_t before) {
                            return before < other && stages[before].of->writes(stages[before].index, output) == Access::Yes && stages[before].of->reads(stages[before].index, output) == Access::Yes;
                        }))
                        continue;
                    // One of its plan that runs before it reads what was in the memory then.
                    if (stages[other].of == stage.of && other < s && stage.of->runsInOrder()) continue;
                    const Access reads = stages[other].of->reads(stages[other].index, output);
                    others = others || reads == Access::Unknown;
                    if (reads == Access::Yes) {
                        stage.readers[o].insert(other);
                        found = true;
                    }
                }
                others = others || stages[stages_of.at(layer).front()].of->outputCopiesRead(output);
                return found;
            };
            (void)readIn(stage.of->layer());
            // A layer whose backward only hands a gradient on (an addition's) launches nothing that reads it. Those that it
            // hands it on to are among the readers.
            const auto onlyHandsOn = [&](const Layer* layer) {
                const auto* const custom = dynamic_cast<const CustomLayer*>(layer);
                if (pass != Pass::Backward || custom == nullptr || !custom->passesErrorTensorThrough(output)) return false;
                const std::shared_ptr<const StampedExecutionPlan> plan = custom->planIn(pass);
                return plan != nullptr && !plan->mayRead(output);
            };
            const std::vector<Layer*> layers = stage.of->readersOf(output);
            for (const Layer* layer : layers) others = others || !(onlyHandsOn(layer) || (stages_of.contains(layer) && readIn(layer)));
            // A backward's other outputs are its parameters' gradients, which its optimizer reads.
            others = others || (pass == Pass::Backward && layers.empty() && stage.of->isOutput(output));
        }
    }
}

// Whether what `reader` reads of a tensor is what `writer` wrote there: no stage between them in the reader's plan writes over it.
bool isReadAsWritten(const std::vector<Stage>& stages, size_t writer, size_t reader) {
    const Stage& stage = stages[reader];
    for (size_t index = stage.of == stages[writer].of ? stages[writer].index + 1 : 0; index < stage.index; ++index)
        for (const Tensor& made : stages[writer].made)
            if (stage.of->writes(index, made) != Access::No) return false;
    return true;
}

// Whether another kernel can come after the stage's in a group: it writes something an element at a time that another reads.
bool handsOn(const std::vector<Stage>& stages, size_t s) {
    const Sequence alone = sequenceOf(stages, {s});
    if (!alone.why_not.empty()) return false;
    const std::vector<KernelStitcher::KernelPort>& outputs = alone.kernels.front().source.outputs;
    for (size_t o = 0; o < stages[s].made.size(); ++o)
        if (!stages[s].readers[o].empty() && std::any_of(outputs.begin(), outputs.end(), [&](const KernelStitcher::KernelPort& port) { return port.access == KernelStitcher::PortAccess::Elementwise && port.tensor == alone.made.front()[o]; }))
            return true;
    return false;
}

// Why a stage that only sums what another writes gains nothing in that one's kernel, though it could be there; empty where it
// does, or is no such stage. The sum saves the write of a tensor that nothing else reads. One that is stored all the same it
// saves only the read of, and that comes from the cache where the tensor fits it: then the reducer's own kernel is as fast or
// faster (thor_joined_reduction_benchmark --rows-only with 101 MB of L2, 26 Dec 2026: the two apart took 0.78 to 0.98 of the
// time of the one kernel from 12 to 67 MB, 1.07 to 1.27 from 103 MB on).
std::string whyNotSummed(const Network& network, const std::vector<Stage>& stages, size_t writer, size_t reader) {
    constexpr uint64_t kLeastSummed = 4;  // elements read for each that a sum writes, its partials all counted
    uint64_t bytes = 0, read = 0, written = 0;
    for (size_t o = 0; o < stages[writer].made.size(); ++o) {
        const std::set<size_t>& readers = stages[writer].readers[o];
        if (!readers.contains(reader)) continue;
        const Tensor& made = stages[writer].made[o];
        if (readers.size() == 1 && !(network.pass == Pass::Training && (stages[writer].of->backwardMayRead(made) || stages[reader].of->backwardMayRead(made)))) return {};
        bytes += made.getArraySizeInBytes();
        read += made.getTotalNumElements();
    }
    if (bytes > network.cache || handsOn(stages, reader)) return {};
    const Sequence alone = sequenceOf(stages, {reader});
    if (!alone.why_not.empty()) return {};
    for (const KernelStitcher::KernelPort& output : alone.kernels.front().source.outputs) written += output.elements;
    return written * kLeastSummed <= read ? "a sum of a tensor that is stored anyway and fits the cache" : std::string();
}

// The reader that a stage's kernel may be one kernel with. Where several stages read what it writes, the group stores that for
// the others, which must run after the group: in a forward it is the first to run, before which the tensor must be there. In a
// backward, whose groups are launched where they begin, it is the first of those whose kernel fits: of those that another
// kernel can come after, if there are any (a sum of a bias's gradient ends its group, a sum of a skip's does not). None where
// that is a sum that gains nothing by it.
std::optional<size_t> readerToJoin(const Network& network, const std::vector<Stage>& stages, size_t s) {
    const Stage& stage = stages[s];
    const std::set<size_t> readers = stage.allReaders();
    if (stage.offer == nullptr || stage.is_read_elsewhere || readers.empty()) return std::nullopt;
    const auto gains = [&](size_t reader) {
        if (stages[reader].offer == nullptr) return true;  // it cannot join: what follows says so
        const std::string why_not = whyNotSummed(network, stages, s, reader);
        if (!why_not.empty()) note(passName(network.pass) + ": " + stages[reader].of->label() + " stage " + std::to_string(stages[reader].index) + " is left out of the kernel of " + stage.of->label() + ": " + why_not);
        return why_not.empty();
    };
    std::vector<size_t> in_turn(readers.begin(), readers.end());
    if (readers.size() == 1 || network.pass != Pass::Backward) {
        const size_t reader = in_turn.front();
        return (readers.size() == 1 || isReadAsWritten(stages, s, reader)) && gains(reader) ? std::optional<size_t>(reader) : std::nullopt;
    }
    std::stable_sort(in_turn.begin(), in_turn.end(), [&](size_t a, size_t b) { return stages[a].first_of_layer > stages[b].first_of_layer; });  // the last layer first
    std::optional<size_t> first, last_of_group;
    for (const size_t reader : in_turn) {
        if (stages[reader].offer == nullptr || !isReadAsWritten(stages, s, reader) || !gains(reader)) continue;
        if (whyNotOneKernel(network, stages, {s, reader}).empty()) {
            if (handsOn(stages, reader)) return reader;
            if (!last_of_group.has_value()) last_of_group = reader;
        }
        if (!first.has_value()) first = reader;
    }
    return last_of_group.has_value() ? last_of_group : first;
}

// A chain of two or more stages, about to be one kernel or few.
struct Joined {
    const Chain* members = nullptr;
    Sequence sequence;
    // Stored: what the last stage writes, what a stage outside the group reads, and in a training forward what a backward reads. The others are between them.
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
            if (!made.contains(port.tensor) && port.dtype != DataType::INT64)  // (A dropout's two numbers cost nothing, wherever they are.)
                joined.operands.emplace(port.tensor, Joined::Operand{useOf(joined.sequence.tensors.at(port.tensor)), {}});
        // Only the layer that makes a tensor between the stages and those that read it have it.
        for (size_t o = 0; o < stage.made.size(); ++o) {
            const Tensor& output = stage.made[o];
            const std::string& name = joined.sequence.made[m][o];
            made.insert(name);
            const std::set<size_t>& readers = stage.readers[o];
            if (m + 1 == members.size() || isReadOutside(stages, members, members[m], o) ||
                (pass == Pass::Training && (stage.of->backwardMayRead(output) || std::any_of(readers.begin(), readers.end(), [&](size_t reader) { return stages[reader].of->backwardMayRead(output); })))) {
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

std::string described(const NetworkKernelFusion::Convolution& convolution) {
    std::string text = passName(convolution.pass) + ": " + convolution.layer + "'s convolution";
    for (const std::string& kernel : convolution.kernels) text += " + " + kernel;
    if (!convolution.why_not.empty()) return text + " is no graph of cuDNN's: " + convolution.why_not;
    char times[96];
    std::snprintf(times, sizeof(times), "%.1f us, apart %.1f us", convolution.graph_microseconds, convolution.apart_microseconds);
    return text + ": " + std::to_string(convolution.in_graph) + " of the kernels in cuDNN's graph (" + convolution.engine + ") " + times + (convolution.fused ? " (chosen)" : "");
}

// The convolution of cuDNN's whose sums the first kernel of a forward's chain reads, where the two could run as one at the
// chain's turn: of several the last to run. None where there is none.
std::optional<size_t> convolutionBefore(const Network& network, const std::vector<Stage>& stages, const Chain& chain) {
    if (network.pass == Pass::Backward) return std::nullopt;
    for (size_t s = stages.size(); s-- > 0;) {
        const Stage& stage = stages[s];
        if (stage.offer == nullptr || stage.is_read_elsewhere || stage.made.size() != 1 || !stage.readers.front().contains(chain.front()) ||
            dynamic_cast<const StampedConvolution*>(stage.offer->stamped.get()) == nullptr || !isReadAsWritten(stages, s, chain.front()))
            continue;
        Chain with = {s};
        with.insert(with.end(), chain.begin(), chain.end());
        if (launchingPlace(network.pass, stages, with) != launchingPlace(network.pass, stages, chain) + 1) return std::nullopt;
        if (const std::string why_not = whyNotTogether(network, stages, with); !why_not.empty()) {
            note(passName(network.pass) + ": " + stage.of->label() + "'s convolution cannot run with what follows it: " + why_not);
            return std::nullopt;
        }
        return s;
    }
    return std::nullopt;
}

// Whether the second stage's kernel reads each element of what the first's writes once.
bool readsOnce(const std::vector<Stage>& stages, size_t first, size_t second) {
    const Sequence sequence = sequenceOf(stages, {first, second});
    if (!sequence.why_not.empty()) return true;  // the sequence says why
    const KernelSource& reader = sequence.kernels.back().source;
    uint64_t elements = 0;  // of a kernel that runs in any loop
    for (const std::vector<KernelStitcher::KernelPort>* ports : {&reader.inputs, &reader.outputs})
        for (const KernelStitcher::KernelPort& port : *ports)
            if (port.access == KernelStitcher::PortAccess::Elementwise) elements = port.elements;
    for (const KernelStitcher::KernelPort& port : reader.inputs) {
        if (std::find(sequence.made.front().begin(), sequence.made.front().end(), port.tensor) == sequence.made.front().end()) continue;
        if (port.access == KernelStitcher::PortAccess::Part) continue;
        if (port.access == KernelStitcher::PortAccess::Mapped ? !KernelStitcher::isOnePlaceEach(port.map, elements) : port.access != KernelStitcher::PortAccess::Elementwise) return false;
    }
    return true;
}

// The pass, fused, as the census has it.
void addToCensus(KernelFusionCensus& census,
                 const Network& network,
                 const std::vector<Stage>& stages,
                 const std::map<const Layer*, std::vector<size_t>>& stages_of,
                 const std::map<std::pair<size_t, size_t>, std::string>& refusals,
                 const std::map<size_t, std::pair<size_t, bool>>& group_of,
                 const std::map<size_t, std::pair<size_t, bool>>& graph_of) {
    using Reach = KernelFusionCensus::Reach;
    using Verdict = KernelFusionCensus::Verdict;
    std::vector<KernelFusionCensus::Launch> launches;
    std::vector<std::optional<size_t>> stage_of;  // by launch
    std::vector<Verdict> alone;                   // by launch: what keeps it from being fused with anything
    const auto addLayer = [&](const NetworkKernelFusion::NetworkLayer& layer) {
        const auto own = stages_of.find(layer.layer);
        if (own != stages_of.end()) {
            const LayerInPass& of = *stages[own->second.front()].of;
            const std::vector<LayerInPass::Uses> uses = of.uses();
            for (const size_t s : own->second) {
                const size_t index = stages[s].index;
                if (uses[index].reads.empty() && uses[index].writes.empty()) continue;  // a barrier
                const std::string kind = of.kindName(index);
                launches.push_back({of.label() + " " + kind, uses[index].reads, uses[index].writes});
                stage_of.push_back(s);
                std::string why_not = stages[s].offer == nullptr ? of.whyNotOffered(index) : sequenceOf(stages, {s}).why_not;
                alone.push_back(of.isLibrarys(index) ? Verdict{Reach::OutOfReach, kind} : why_not.empty() ? Verdict{Reach::Fused, {}} : Verdict{Reach::NotOffered, kind + ": " + why_not});
            }
            return;
        }
        // A layer the pass does not see. (One with kernels of its own to offer said that it launches none; what comes in is a copy.)
        if (layer.loads || dynamic_cast<const OwnKernels*>(layer.layer) != nullptr) return;
        const std::vector<MemoryTimeline::Use>& uses = network.pass == Pass::Backward ? layer.backward : layer.forward;
        if (uses.empty()) return;
        KernelFusionCensus::Launch launch{layer.name, {}, {}};
        for (const MemoryTimeline::Use& use : uses) {
            const std::vector<NetworkKernelFusion::Awaited>& read = network.awaitedBy(layer.layer);
            const bool reads = std::any_of(read.begin(), read.end(), [&](const NetworkKernelFusion::Awaited& of) { return !of.tensor.valuesReleased() && useOf(of.tensor).address == use.address; });
            (reads ? launch.reads : launch.writes).push_back(use);
        }
        launches.push_back(std::move(launch));
        stage_of.emplace_back();
        alone.push_back({Reach::NotOffered, layer.name + ": a layer that launches its own kernels"});
    };
    if (network.pass == Pass::Backward) {
        std::for_each(network.layers.rbegin(), network.layers.rend(), addLayer);
    } else {
        std::for_each(network.layers.begin(), network.layers.end(), addLayer);
    }

    census.add(network.pass, launches, [&](size_t writer, size_t reader, size_t readers) -> Verdict {
        const Verdict &one = alone[writer], &other = alone[reader];
        const std::optional<size_t> reads = stage_of[reader];
        if (stage_of[writer].has_value() && reads.has_value()) {
            // In cuDNN's graph, or one there and the other in the kernels after it.
            const auto graph_w = graph_of.find(*stage_of[writer]), graph_r = graph_of.find(*reads);
            if (graph_w != graph_of.end() && graph_r != graph_of.end() && graph_w->second.first == graph_r->second.first && graph_w->second.second)
                return graph_r->second.second ? Verdict{Reach::Fused, {}} : Verdict{Reach::OutOfReach, "cuDNN's graph has no such kernel"};
        }
        if (one.reach != Reach::OutOfReach && other.reach != Reach::OutOfReach && reads.has_value() &&
            (stages[*reads].of->isWindowed(stages[*reads].index) || (other.reach == Reach::Fused && one.reach == Reach::Fused && !readsOnce(stages, *stage_of[writer], *reads))))
            return {Reach::OutOfReach, "its reader reads an element several times"};
        if (one.reach != Reach::Fused || other.reach != Reach::Fused) {
            if (one.reach == other.reach) return {one.reach, one.why == other.why ? one.why : one.why + " / " + other.why};
            return one.reach > other.reach ? one : other;
        }
        const size_t w = *stage_of[writer], r = *stage_of[reader];
        const auto group_w = group_of.find(w), group_r = group_of.find(r);
        if (group_w != group_of.end() && group_r != group_of.end() && group_w->second.first == group_r->second.first)
            return group_w->second.second ? Verdict{Reach::Fused, {}} : Verdict{Reach::Refused, "faster apart, by the contest"};
        const auto refused = refusals.find({w, r});
        std::string why_not = refused != refusals.end() ? refused->second : whyNotOneKernel(network, stages, {w, r});
        // A sum of two gradients (a fanout's) is in the kernel that makes the later of them. The earlier one's launch, before
        // which a backward's kernels would have to run, comes before that.
        if (!why_not.empty() && network.pass == Pass::Backward && group_r != group_of.end() && group_r->second.second &&
            std::any_of(group_of.begin(), group_of.end(), [&](const auto& member) { return member.second.first == group_r->second.first && stages[member.first].allReaders().contains(r); }))
            return {Reach::OutOfReach, "its reader is one kernel with what makes a later operand of it"};
        if (why_not.empty()) why_not = whyNotSummed(network, stages, w, r);
        if (!why_not.empty()) return {Reach::Refused, std::move(why_not)};
        if (readers > 1) return {Reach::SeveralReaders, "other launches read the tensor too"};
        if (stages[w].is_read_elsewhere) return {Reach::Refused, "something else may read the tensor"};
        return {Reach::Refused, "its reader has joined another kernel that it reads"};
    });
}

}  // namespace

ScopedCacheForFusion::ScopedCacheForFusion(uint64_t bytes) : previous_(cache_for_fusion) { cache_for_fusion = bytes; }
ScopedCacheForFusion::~ScopedCacheForFusion() { cache_for_fusion = previous_; }
uint64_t ScopedCacheForFusion::bytes(int device_num) { return cache_for_fusion.has_value() ? *cache_for_fusion : ContestColdStart::bytes(device_num); }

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
    convolutions_.clear();
    census_.reset();
    if (ScopedKernelFusionCensus::active()) census_.emplace();
    const std::vector<NetworkLayer> network = network_();
    if (!inference_only_) (void)fusePass(Pass::Backward, network, fusePass(Pass::Training, network, {}));
    (void)fusePass(Pass::Evaluation, network, {});
    for (OwnKernels* own : own_kernels_) own->kernelFusionDone();
    generations_ = generationsNow();
    milliseconds_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    size_t fused = 0;
    for (const Group& group : groups_) fused += group.fused ? 1 : 0;
    const auto graphs = std::count_if(convolutions_.begin(), convolutions_.end(), [](const Convolution& convolution) { return convolution.fused; });
    note(std::to_string(fused) + " groups of kernels fused, " + std::to_string(graphs) + " convolutions of cuDNN's with what follows them, in " + std::to_string(static_cast<long long>(milliseconds_)) + " ms");
}

MemoryTimeline NetworkKernelFusion::fusePass(Pass pass, const std::vector<NetworkLayer>& layers, MemoryTimeline earlier) {
    Network network{pass, layers, {}, 0};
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
            stage.first_of_layer = stages_of[layer->layer()].front();
            stage.offer = layer->offer(index);
            if (stage.offer != nullptr) stage.made = stage.offer->fusedOutputs();
            stages.push_back(std::move(stage));
        }
    }
    if (!in_pass.empty()) network.cache = ScopedCacheForFusion::bytes(in_pass.front()->stream().getGpuNum());
    findReaders(pass, stages, stages_of);
    for (size_t s = 0; s < stages.size(); ++s) stages[s].runs_at = s;
    for (size_t s = 0; s < stages.size(); ++s) stages[s].reader = readerToJoin(network, stages, s);

    // The stages in an order in which each comes after those it reads, and what may run into each: the stages whose tensors
    // it may take, the deepest first.
    std::vector<std::vector<size_t>> before(stages.size());
    for (size_t s = 0; s < stages.size(); ++s)
        if (stages[s].reader.has_value()) before[*stages[s].reader].push_back(s);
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

    // Why the kernels of two stages, of which the second reads what the first writes, are not together, by the two.
    std::map<std::pair<size_t, size_t>, std::string> refusals;
    std::vector<Chain> found;
    std::vector<size_t> chain_of(stages.size(), 0);
    for (const size_t s : order) {
        bool joined = false;
        if (stages[s].offer != nullptr) {
            for (const size_t earlier : before[s]) {
                Chain chain = found[chain_of[earlier]];
                chain.push_back(s);
                const std::string why_not = whyNotOneKernel(network, stages, chain);
                if (why_not.empty()) {
                    for (const size_t member : chain) stages[member].runs_at = chain[launchingPlace(pass, stages, chain)];
                    found[chain_of[earlier]] = std::move(chain);
                    chain_of[s] = chain_of[earlier];
                    joined = true;
                    break;
                }
                note(passName(pass) + ": " + stages[s].of->label() + " stage " + std::to_string(stages[s].index) + " is not fused after " +
                     stages[earlier].of->label() + ": " + why_not);
                refusals.emplace(std::make_pair(earlier, s), why_not);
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
    std::vector<size_t> place_of(stages.size(), 0);  // of what a stage launches itself, in the timeline

    // What the pass's launches use, in the order the layers run, every group one launch: most will be.
    MemoryTimeline timeline = std::move(earlier);
    const auto addLayer = [&](const NetworkLayer& of_network) {
        const auto own = stages_of.find(of_network.layer);
        if (own == stages_of.end()) {
            timeline.add(pass == Pass::Backward ? of_network.backward : of_network.forward, of_network.loads);
            return;
        }
        const std::vector<LayerInPass::Uses> of_stages = stages[own->second.front()].of->uses();
        const auto usesOf = [&](const Stage& stage) {
            std::vector<MemoryTimeline::Use> uses = of_stages[stage.index].reads;
            uses.insert(uses.end(), of_stages[stage.index].writes.begin(), of_stages[stage.index].writes.end());
            return uses;
        };
        for (const size_t s : own->second) {
            const Stage& stage = stages[s];
            const auto in = joined_of.find(s);
            place_of[s] = timeline.size();
            if (in == joined_of.end()) {
                timeline.add(usesOf(stage));
            } else if (stage.launches() == PlanFusion::Launches::TheRest) {  // (What finishes a kernel uses little.)
                std::vector<MemoryTimeline::Use> uses = usesOf(stage);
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

    // Every group's kernels compiled at once, on threads (StitchedKernels::CompiledAhead): each group below finds its own
    // compiled, where they took each its turn.
    std::vector<StitchedKernels::LastUses> last_uses_of(joined.size());
    std::vector<StitchedKernels::CompiledAhead::Of> ahead_of;
    for (size_t j = 0; j < joined.size(); ++j) {
        for (const auto& [name, operand] : joined[j].operands)
            if (operand.since.has_value()) last_uses_of[j].emplace(name, *operand.since);
        ahead_of.push_back({&joined[j].sequence.kernels, &joined[j].stored, &last_uses_of[j]});
    }
    std::optional<StitchedKernels::CompiledAhead> ahead;
    if (!joined.empty()) ahead.emplace(ahead_of, stages[launching_of(*joined.front().members)].of->stream().getGpuNum());

    std::map<const LayerInPass*, std::shared_ptr<PlanFusion>> fusions;
    // The stages run as one launch, at the turn of `launching`.
    const auto launchTogether = [&](const Chain& members, const Stage& launching, std::shared_ptr<const FusedLaunch> launch) {
        std::vector<std::function<void(Stream&)>> before;
        for (const size_t member : members) {
            if (stages[member].offer->before != nullptr) before.push_back(stages[member].offer->before);
            std::shared_ptr<PlanFusion>& fusion = fusions[stages[member].of];
            if (fusion == nullptr) {
                fusion = std::make_shared<PlanFusion>();
                fusion->stages.assign(stages[member].of->stageCount(), PlanFusion::Launches::AsStamped);
            }
            fusion->stages[stages[member].index] = stages[member].launches();
        }
        if (!before.empty()) launch = std::make_shared<const LaunchAfter>(std::move(before), std::move(launch));
        fusions.at(launching.of)->launched_at.emplace(launching.index, std::move(launch));
    };
    // The chain with the convolution of cuDNN's before it as one graph, where that is there and faster. `kernels`, compiled, is
    // how the chain runs now.
    std::map<size_t, std::pair<size_t, bool>> graph_of;  // by stage: the place in convolutions_ of the graph it runs with, and whether it is in it
    const auto runsWithConvolution = [&](const Joined& chain, size_t convolution, const StitchedKernels& kernels, const StitchedKernels::LastUses& last_uses) {
        const Chain& members = *chain.members;
        const Stage &head = stages[convolution], &launching = stages[launching_of(members)];
        Convolution record;
        record.pass = pass;
        record.layer = head.of->label();
        for (const FusableKernel& kernel : chain.sequence.kernels) record.kernels.push_back(kernel.source.label);
        std::shared_ptr<const FusedLaunch> launch;
        try {
            const auto stamped = std::dynamic_pointer_cast<const StampedConvolution>(head.offer->stamped);
            std::unordered_map<std::string, Tensor> tensors = chain.sequence.tensors;
            const auto named = [&](const Tensor& tensor, const char* name) -> std::string {
                for (const auto& [other, known] : tensors)
                    if (sameMemory(known, tensor)) return other;
                tensors.emplace(name, tensor);
                return name;
            };
            const Tensor& sums = head.made.front();
            const std::string x = named(stamped->inputTensor(), "x"), w = named(stamped->filterTensor(), "w"), made = named(sums, "sums");
            Chain with = {convolution};
            with.insert(with.end(), members.begin(), members.end());
            std::set<std::string> stored = chain.stored;
            const std::set<size_t>& readers = head.readers.front();
            if (isReadOutside(stages, with, convolution, 0) ||
                (pass == Pass::Training && (head.of->backwardMayRead(sums) || std::any_of(readers.begin(), readers.end(), [&](size_t reader) { return stages[reader].of->backwardMayRead(sums); }))))
                stored.insert(made);
            // Where the operands are when the convolution begins.
            const uint64_t most = 2 * ContestColdStart::bytes(head.of->stream().getGpuNum());
            StitchedKernels::LastUses at_convolution;
            std::vector<std::string> operands = {x, w};
            for (const auto& [name, operand] : chain.operands) operands.push_back(name);
            for (const std::string& name : operands) {
                if (name == made) continue;
                if (const std::optional<uint64_t> since = timeline.bytesSince(useOf(tensors.at(name)), place_of[convolution], most); since.has_value()) at_convolution.emplace(name, *since);
            }
            FusedConvolution fused = fuseWithConvolution({stamped, x, w, made, chain.sequence.kernels, kernels, stored, at_convolution, last_uses, tensors}, launching.of->stream());
            launch = std::move(fused.launch);
            record.in_graph = fused.kernels;
            record.engine = fused.engine;
            record.apart_microseconds = fused.apart_microseconds;
            record.graph_microseconds = fused.graph_microseconds;
            record.why_not = fused.why_not;
            record.fused = launch != nullptr;
            if (record.fused) {
                for (size_t m = 0; m < with.size(); ++m) graph_of.emplace(with[m], std::make_pair(convolutions_.size(), m <= fused.kernels));
                stages[convolution].runs_at = launching_of(members);
                launchTogether(with, launching, std::move(launch));
            }
        } catch (const std::exception& error) {
            // They can run as they do now.
            record.why_not = std::string("it failed: ") + error.what();
            std::fprintf(stderr, "Thor kernel fusion: %s\n", described(record).c_str());
        }
        note(described(record));
        const bool runs = record.fused;
        convolutions_.push_back(std::move(record));
        return runs;
    };
    // (Asked of cuDNN only where the first kernel is one whose operations it could have.)
    const auto convolutionOf = [&](const Joined& chain) {
        std::optional<size_t> convolution;
        if (cudnnFusedGraphSetting() != CudnnFusedGraph::Never && chain.sequence.kernels.front().values != nullptr) convolution = convolutionBefore(network, stages, *chain.members);
        return convolution.has_value() && graph_of.contains(*convolution) ? std::nullopt : convolution;  // it runs with another chain already
    };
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
        std::shared_ptr<const FusedLaunch> launch;
        bool with_convolution = false;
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
            if (const std::optional<size_t> convolution = convolutionOf(chain); convolution.has_value()) with_convolution = runsWithConvolution(chain, *convolution, stitched, last_uses);
        } catch (const std::exception& error) {
            // The layers can run as stamped (the contest may have found no memory for its operands). Said aloud, for a
            // network that should be fused is then slower than it looks.
            group.fused = false;
            group.failure = error.what();
            std::fprintf(stderr, "Thor kernel fusion: %s: %s\n", described(group).c_str(), outcomeOf(group).c_str());
        }
        note(described(group) + ": " + outcomeOf(group));
        if (launch != nullptr && !with_convolution) launchTogether(members, launching, std::move(launch));
        groups_.push_back(std::move(group));
    }
    // A kernel in no group may still run with the convolution before it.
    for (const Chain& members : found) {
        if (members.size() != 1 || pass == Pass::Backward || stages[members.front()].offer == nullptr || !sequenceOf(stages, members).why_not.empty()) continue;
        Joined alone = joinedOf(pass, stages, members);
        const std::optional<size_t> convolution = convolutionOf(alone);
        if (!convolution.has_value()) continue;
        StitchedKernels::LastUses last_uses;
        for (const auto& [name, operand] : alone.operands)
            if (const std::optional<uint64_t> since = timeline.bytesSince(operand.use, place_of[members.front()], 2 * ContestColdStart::bytes(stages[members.front()].of->stream().getGpuNum())); since.has_value())
                last_uses.emplace(name, *since);
        Stream stream = stages[members.front()].of->stream();
        try {
            (void)runsWithConvolution(alone, *convolution, StitchedKernels(alone.sequence.kernels, alone.stored, last_uses, stream), last_uses);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "Thor kernel fusion: %s: a kernel alone after a convolution failed: %s\n", stages[members.front()].of->label().c_str(), error.what());
        }
    }
    if (census_.has_value()) {
        std::map<size_t, std::pair<size_t, bool>> group_of;  // by stage: its group, and whether that is fused
        for (size_t j = 0; j < joined.size(); ++j)
            for (const size_t member : *joined[j].members) group_of.emplace(member, std::make_pair(j, groups_[groups_.size() - joined.size() + j].fused));
        addToCensus(*census_, network, stages, stages_of, refusals, group_of, graph_of);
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

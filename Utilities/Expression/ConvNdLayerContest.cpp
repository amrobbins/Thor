#include "Utilities/Expression/ConvNdLayerContest.h"

#include "Utilities/Common/ContestColdStart.h"
#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/Expression/CudnnFusedConvolution.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/PlanFusion.h"
#include "Utilities/Expression/StampedEquation.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ThorImplementation {

namespace {

// dY's name in the contest's backward equations.
const char* const kUpstreamInput = "contest_dy";
// The operands are random numbers up to this, as a layer's are dense: cuDNN's long FP32 passes read up to 27% faster on zeros, and
// some plans more than others (plans/Thor_Convolution_Performance_Log287).
constexpr double kLargestOperand = 1.0;
constexpr size_t kKeptResults = 1024;
// The operand slots: enough that a sample of a small layer is several executions, each on a slot of its own (about
// kSlotBytesTarget of slots, at most kMaxSlots); one for a large layer.
constexpr uint64_t kSlotBytesTarget = 16ULL * 1024ULL * 1024ULL;
constexpr int kMaxSlots = 8;
// The screen (ConvNdLayerContest.h, convNdLayerContestScreens): an engine is out where the best a layer could run with
// it takes more than kScreenFactor times the best without it, each a run on the first slot, the least of
// kScreenBatches batches of kScreenRuns.
constexpr double kScreenFactor = 1.5;
constexpr int kScreenRuns = 8;
constexpr int kScreenBatches = 3;

struct KeptContests {
    std::mutex mutex;  // held through a contest: two are not timed at once
    std::map<std::string, ConvNdLayerContestResult> results;
    std::optional<ConvNdLayerContestResult> last;
    uint64_t timed = 0;
};

KeptContests& keptContests() {
    static KeptContests kept;
    return kept;
}

// What a contest's result depends on (ConvNdLayerContest.h).
std::string contestKey(const PhysicalOutputs& direct,
                       const std::unordered_map<std::string, Tensor>& inputs,
                       const std::string& configuration,
                       bool training,
                       const Stream& stream) {
    if (!direct.expr) {
        throw std::invalid_argument("Convolution layer contest: the direct expression is empty.");
    }
    const ExprNode* convolution = nullptr;
    for (const ExprNode& node : direct.expr->nodes) {
        if (node.op != ExprOp::DIRECT_CONVND) continue;
        if (convolution != nullptr) {
            throw std::invalid_argument("Convolution layer contest: the direct expression has more than one direct convolution.");
        }
        convolution = &node;
    }
    std::ostringstream key;
    key << "gpu=" << stream.getGpuNum() << (training ? "|training" : "|inference");
    if (convolution != nullptr) {
        const ConvolutionSpatial3d& spatial = convolution->conv_spatial_3d;
        key << "|groups=" << convolution->conv_groups << "|stride=" << spatial.stride_d << ',' << spatial.stride_h << ',' << spatial.stride_w
            << "|dilation=" << spatial.dilation_d << ',' << spatial.dilation_h << ',' << spatial.dilation_w << "|padding=" << spatial.pre_padding_d
            << ',' << spatial.post_padding_d << ',' << spatial.pre_padding_h << ',' << spatial.post_padding_h << ',' << spatial.pre_padding_w << ','
            << spatial.post_padding_w << "|epilogue=" << convolution->direct_conv1d_epilogue;
    } else {
        // Two forms of the library's convolution: the caller's configuration says which convolution.
        key << "|no direct convolution";
    }
    key << "|configuration=" << configuration;
    const std::map<std::string, Tensor> ordered(inputs.begin(), inputs.end());
    for (const auto& [name, tensor] : ordered) {
        key << '|' << name << '=' << static_cast<int>(tensor.getDataType()) << ':';
        for (const uint64_t dim : tensor.getDimensions()) key << dim << 'x';
    }
    return key.str();
}

// One engine in the contest: its plans, one a slot (a training contest's forward and the backward that reads it), and
// its candidate in each direction's contest.
struct Contestant {
    CudnnFrontendContestCandidate forward;
    CudnnFrontendContestCandidate backward;
    std::vector<StampedExecutionPlan> forwards;
    std::vector<StampedExecutionPlan> backwards;
    // By slot, how the forward runs with its convolution and the kernel behind it as one graph; null where they run apart.
    std::vector<std::shared_ptr<const PlanFusion>> graphs;
    std::string failure;

    void runForward(size_t slot) {
        if (graphs[slot] != nullptr)
            forwards[slot].runFused(*graphs[slot]);
        else
            forwards[slot].run();
    }

    // Out of both directions: a layer does not run an engine one of whose directions does not.
    void fail(const std::string& reason) {
        if (failure.empty()) failure = reason;
        forward.failed = true;
        backward.failed = true;
        forwards.clear();
        backwards.clear();
        graphs.clear();
    }
    [[nodiscard]] bool failed() const { return !failure.empty(); }
};

// Those of `operands` an engine's expression reads. Two forms of the library's convolution may read different inputs
// (a forward as a backward-data pass reads the index its filter is gathered by), and an equation is stamped on what it
// reads and nothing else.
std::unordered_map<std::string, Tensor> readBy(const PhysicalOutputs& expression, const std::unordered_map<std::string, Tensor>& operands) {
    if (!expression.expr) return operands;
    std::unordered_map<std::string, Tensor> read;
    for (const NamedInput& input : expression.expr->inputs) {
        if (const auto found = operands.find(input.name); found != operands.end()) read.emplace(found->first, found->second);
    }
    return read;
}

double microsecondsOf(const CudnnFrontendContestCandidate& candidate) {
    return candidate.failed || !std::isfinite(candidate.score_ms) ? std::numeric_limits<double>::infinity()
                                                                  : 1000.0 * static_cast<double>(candidate.score_ms);
}

// What the timed contest kept of a candidate (an engine in a direction), and the stages of its plans.
ConvNdLayerContestTiming timingOf(const CudnnFrontendContestCandidate& candidate, const std::vector<StampedExecutionPlan>& plans, bool one_graph = false) {
    ConvNdLayerContestTiming timing;
    timing.one_graph = one_graph;
    if (!plans.empty()) {
        for (const std::string& kind : plans.front().stageKindNames()) timing.stages += (timing.stages.empty() ? "" : "|") + kind;
        for (size_t copy = 0; copy < plans.front().outputCopyCountForDiagnostics(); ++copy) timing.stages += "|OutputCopy";
    }
    timing.samples_us.reserve(candidate.samples_ms.size());
    for (const float sample_ms : candidate.samples_ms) timing.samples_us.push_back(1000.0 * static_cast<double>(sample_ms));
    timing.host_us = candidate.host_us;
    timing.launches_per_sample = candidate.launches_per_sample;
    timing.retaken_samples = candidate.retaken_samples;
    return timing;
}

// Whether a runs of a_us beat b's of b_us: by more than the contests' tie tolerance, or within it and ranked first.
bool beats(double a_us, int64_t a_rank, double b_us, int64_t b_rank) {
    if (!std::isfinite(a_us)) return false;
    if (!std::isfinite(b_us)) return true;
    return cudnnFrontendContestScoreBeats(static_cast<float>(a_us / 1000.0), a_rank, static_cast<float>(b_us / 1000.0), b_rank);
}

ConvNdLayerContestResult timeEngines(const PhysicalOutputs& direct,
                                     const PhysicalOutputs& cudnn,
                                     const std::unordered_map<std::string, Tensor>& inputs,
                                     const std::string& rotating_input,
                                     const std::vector<std::string>& parameters,
                                     const std::string& output_name,
                                     bool training,
                                     bool input_gradient,
                                     Stream& stream,
                                     bool forms_mix) {
    const Tensor& x = inputs.at(rotating_input);
    const TensorPlacement placement = x.getPlacement();
    const int device_num = stream.getGpuNum();

    // contestants[0] is the direct kernels': a tie is the lower plan index's.
    std::array<Contestant, 2> contestants;
    const std::array<const PhysicalOutputs*, 2> expressions = {&direct, &cudnn};
    // Where the first engine is no direct convolution (two forms of the library's), each is stamped on what it reads.
    const bool reads_differ = std::none_of(direct.expr->nodes.begin(), direct.expr->nodes.end(),
                                           [](const ExprNode& node) { return node.op == ExprOp::DIRECT_CONVND; });
    // Whether a training layer may run the second engine's forward with the first's backward.
    const bool mixes = training && (!reads_differ || forms_mix);
    const auto operandsOf = [&](size_t engine, const std::unordered_map<std::string, Tensor>& operands) {
        return reads_differ ? readBy(*expressions[engine], operands) : operands;
    };
    std::array<std::shared_ptr<FusedEquation>, 2> forward_equations;
    // The gradients' descriptors, by output name: the same for both engines (either is the layer's backward).
    std::unordered_map<std::string, TensorDescriptor> gradient_descriptors;
    // An engine the screen took out before its other slots were stamped (below).
    std::array<bool, 2> screened = {false, false};
    // The output's descriptor, from the first engine that stamps on the layer's own operands (nothing runs).
    std::optional<TensorDescriptor> output_descriptor;
    for (size_t engine = 0; engine < contestants.size(); ++engine) {
        contestants[engine].forward.plan_index = static_cast<int64_t>(engine);
        contestants[engine].backward.plan_index = static_cast<int64_t>(engine);
        try {
            forward_equations[engine] = std::make_shared<FusedEquation>(FusedEquation::compile(*expressions[engine], device_num));
            if (!output_descriptor.has_value()) {
                const StampedExecutionPlan probe = forward_equations[engine]->stamp(operandsOf(engine, inputs), stream);
                output_descriptor = probe.output(output_name).getDescriptor();
            }
        } catch (const std::exception& e) {
            contestants[engine].fail(std::string("its forward does not stamp: ") + e.what());
        }
    }

    ConvNdLayerContestResult result;
    result.training = training;
    if (output_descriptor.has_value()) {
        // What a slot holds that is the layer's size: x (and dY), and each engine's own y (and dX).
        const uint64_t x_bytes = x.getArraySizeInBytes(), y_bytes = output_descriptor->getArraySizeInBytes();
        const uint64_t slot_bytes = std::max<uint64_t>(training ? 3 * (x_bytes + y_bytes) : x_bytes + 2 * y_bytes, 1);
        const uint64_t clearing_bytes = ContestColdStart::bytes(device_num);
        const int wanted_slots = static_cast<int>(std::clamp<uint64_t>((kSlotBytesTarget + slot_bytes - 1) / slot_bytes, 1, kMaxSlots));
        // Within what the device has free, after the clearing buffer.
        const int slot_count = std::max(
            1, std::min(wanted_slots, cudnnFrontendContestRotationSlots(slot_bytes, placement, 2 * clearing_bytes, contestants.size())));
        ContestColdStart cold(placement, stream);
        std::vector<std::unordered_map<std::string, Tensor>> slots;
        // The gradients in the layer's order, so the backward plans' stages are in the layer's: x where it wants
        // one, then its parameters.
        // An input the layer makes itself (internal, by its name: an index a filter is gathered by) is read and has no
        // gradient. A pair is stamped on all the operands and keeps what its forward and its backward read
        // (stampForwardBackwardPair), so two forms that read different inputs need nothing more here.
        std::vector<std::string> wrt_names;
        if (input_gradient) wrt_names.push_back(rotating_input);
        for (const std::string& name : parameters) {
            if (name.rfind("__", 0) != 0) wrt_names.push_back(name);
        }
        // The parameters, one set for all the slots: a layer that is being placed has nothing in its own yet.
        std::unordered_map<std::string, Tensor> slot_inputs = inputs;
        for (const std::string& name : parameters) {
            Tensor& parameter = slot_inputs.at(name);
            if (!isSupportedFusionFloatingType(parameter.getDataType())) continue;  // an index a filter is gathered by
            parameter = Tensor(placement, parameter.getDescriptor());
            parameter.fillRandom(-kLargestOperand, kLargestOperand, stream);
        }
        for (int slot = 0; slot < slot_count; ++slot) {
            std::unordered_map<std::string, Tensor> operands = slot_inputs;
            Tensor slot_x(placement, x.getDescriptor());
            slot_x.fillRandom(-kLargestOperand, kLargestOperand, stream);
            operands.insert_or_assign(rotating_input, slot_x);
            if (training) {
                Tensor slot_dy(placement, output_descriptor.value());
                slot_dy.fillRandom(-kLargestOperand, kLargestOperand, stream);
                operands.insert_or_assign(kUpstreamInput, slot_dy);
            }
            slots.push_back(std::move(operands));
        }
        result.slots = static_cast<uint32_t>(slots.size());

        // An engine's plans of one slot: its forward on the slot's operands and, in a training contest, its backward
        // with it.
        std::array<std::shared_ptr<FusedEquation>, 2> backward_equations;
        const auto stampSlot = [&](size_t engine, size_t slot) {
            Contestant& contestant = contestants[engine];
            const std::unordered_map<std::string, Tensor>& operands = slots[slot];
            // The forward with its convolution and the kernel behind it in one graph, where the network will run it so. What the
            // first slot's timing found holds for the others.
            const auto withItsGraph = [&]() {
                const bool look = slot == 0 || contestant.graphs.front() != nullptr;
                contestant.graphs.push_back(look ? contestant.forwards.back().fusionWithConvolution({operands.at(rotating_input)}) : nullptr);
            };
            if (!training) {
                contestant.forwards.push_back(forward_equations[engine]->stamp(operandsOf(engine, operands), stream));
                withItsGraph();
                return;
            }
            if (backward_equations[engine] == nullptr) {
                backward_equations[engine] =
                    std::make_shared<FusedEquation>(forward_equations[engine]->compileBackward(wrt_names, std::string(kUpstreamInput)));
            }
            const FusedEquation& backward = *backward_equations[engine];
            // A layer's backward writes its gradients into tensors the network owns, and a plan no stage of which can
            // write one copies it there after its stages, every run. So the contest's plans are given gradient tensors
            // of their own too. Their descriptors: one pair stamped without them (nothing runs), by the first engine
            // that stamps.
            if (gradient_descriptors.empty()) {
                const std::pair<StampedExecutionPlan, StampedExecutionPlan> probe = backward.stampForwardBackwardPair(slots.front(), stream);
                for (const std::string& name : wrt_names) {
                    gradient_descriptors.emplace(name + "_grad", probe.second.output(name + "_grad").getDescriptor());
                }
            }
            std::unordered_map<std::string, Tensor> gradients;
            for (const auto& [name, descriptor] : gradient_descriptors) gradients.emplace(name, Tensor(placement, descriptor));
            std::pair<StampedExecutionPlan, StampedExecutionPlan> pair = backward.stampForwardBackwardPair(operands, stream, {}, gradients);
            contestant.forwards.push_back(std::move(pair.first));
            contestant.backwards.push_back(std::move(pair.second));
            withItsGraph();
        };
        // Every plan once before any is timed: no sample is a plan's first run, and every backward has its own forward's
        // values, which stay what they are (the operands do not change).
        const auto runSlot = [&](size_t engine, size_t slot) {
            contestants[engine].runForward(slot);
            if (training) contestants[engine].backwards[slot].run();
        };
        // An engine's stamping and first runs: one that throws is out, with why.
        const auto stampAndRun = [&](size_t engine, const std::function<void()>& work) {
            Contestant& contestant = contestants[engine];
            if (contestant.failed()) return;
            try {
                work();
                stream.synchronize();
            } catch (const std::exception& e) {
                const std::string reason = e.what();
                // What it queued is done before its plans go.
                try {
                    stream.synchronize();
                } catch (const std::exception&) {
                    // An error a failed run left on the stream is reported by the next work on it.
                }
                contestant.fail(std::string(training ? "its forward and backward do not stamp and run: " : "its forward does not stamp and run: ") +
                                reason);
            }
        };

        // The first slot of each engine.
        for (size_t engine = 0; engine < contestants.size(); ++engine) {
            stampAndRun(engine, [&]() {
                stampSlot(engine, 0);
                const Contestant& contestant = contestants[engine];
                if (contestant.forwards.front().output(output_name).getDescriptor() != output_descriptor.value()) {
                    throw std::runtime_error("its output is " + contestant.forwards.front().output(output_name).getDescriptor().toString() +
                                             ", not the other engine's " + output_descriptor->toString());
                }
                runSlot(engine, 0);
            });
        }

        // The screen, before the other slots are stamped: a stamp is not free (cuDNN builds a grouped 3x3x3 forward's
        // plan in 228 ms every time, plans/Thor_Convolution_Performance_Log244), and an engine far behind on one slot
        // does not need the others to lose. Each engine's plans of the first slot are run kScreenRuns times and waited
        // for, kScreenBatches times, and the least batch is its time a run. The layer's choices are those below (the
        // first engine both ways; the second's forward with the first's backward, where the two mix; the second both
        // ways): an engine is out where the best choice with it takes more than
        // kScreenFactor times the best without it. It keeps its one slot and is timed on it, for the record: its
        // operands are then warm after a sample's first execution, so its times are not what a network would see, and
        // the layer does not run it.
        if (slots.size() > 1 && convNdLayerContestScreens() && !contestants[0].failed() && !contestants[1].failed()) {
            try {
                const auto usOf = [&](const std::function<void()>& once) {
                    double least = std::numeric_limits<double>::infinity();
                    for (int batch = 0; batch < kScreenBatches; ++batch) {
                        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
                        for (int run = 0; run < kScreenRuns; ++run) once();
                        stream.synchronize();
                        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                        least = std::min(least, us / static_cast<double>(kScreenRuns));
                    }
                    return least;
                };
                std::array<double, 2> forward_us = {0.0, 0.0}, backward_us = {0.0, 0.0};
                for (size_t engine = 0; engine < contestants.size(); ++engine) {
                    Contestant& contestant = contestants[engine];
                    forward_us[engine] = usOf([&]() { contestant.runForward(0); });
                    if (training) backward_us[engine] = usOf([&]() { contestant.backwards.front().run(); });
                }
                const double first = forward_us[0] + backward_us[0];
                const double mixed = mixes ? forward_us[1] + backward_us[0] : std::numeric_limits<double>::infinity();
                const double second = forward_us[1] + backward_us[1];
                screened[0] = std::min(first, mixed) > kScreenFactor * second;
                screened[1] = std::min(mixed, second) > kScreenFactor * first;
            } catch (const std::exception&) {
                // A plan that fails here fails again where it is timed, and is reported there; nothing is screened.
                try {
                    stream.synchronize();
                } catch (const std::exception&) {
                }
                screened = {false, false};
            }
        }

        // The other slots of each engine that is still in.
        for (size_t engine = 0; engine < contestants.size(); ++engine) {
            if (screened[engine]) continue;
            stampAndRun(engine, [&]() {
                for (size_t slot = 1; slot < slots.size(); ++slot) stampSlot(engine, slot);
                for (size_t slot = 1; slot < slots.size(); ++slot) runSlot(engine, slot);
            });
        }
        result.direct_slots = static_cast<uint32_t>(contestants[0].forwards.size());
        result.cudnn_slots = static_cast<uint32_t>(contestants[1].forwards.size());

        // A direction's contest. Before a sample's executions the cache is emptied, and then the direction's upstream
        // operand is written in every slot (x for the forwards, dY for the backwards; the value it had), by a kernel
        // of the operand's size: what the layer before (or after) this one has just done in a network. The forwards
        // first: a backward reads what its own forward left, and a forward run again leaves the same.
        const uint32_t max_launches = static_cast<uint32_t>(std::max<size_t>(slots.size(), 1));
        const auto timeDirection = [&](bool backward) {
            Contestant* selected = nullptr;
            const auto candidateOf = [&](Contestant& contestant) { return backward ? &contestant.backward : &contestant.forward; };
            runTimedContest(
                stream,
                {candidateOf(contestants[0]), candidateOf(contestants[1])},
                [&](const CudnnFrontendContestCandidate& candidate) { selected = &contestants.at(static_cast<size_t>(candidate.plan_index)); },
                [&](int iteration) {
                    const size_t slot = static_cast<size_t>(iteration) % selected->forwards.size();
                    if (backward)
                        selected->backwards[slot].run();
                    else
                        selected->runForward(slot);
                },
                backward ? "Convolution layer backward" : "Convolution layer forward",
                max_launches,
                // Between every sample's hold and its executions, and one taken again's: the cache emptied, then the
                // upstream operand written.
                [&]() {
                    cold.emptyCache(stream);
                    for (std::unordered_map<std::string, Tensor>& operands : slots) {
                        operands.at(backward ? std::string(kUpstreamInput) : rotating_input).fillRandom(-kLargestOperand, kLargestOperand, stream);
                    }
                });
            stream.synchronize();
            // An engine a direction's contest took out is out of the layer.
            for (Contestant& contestant : contestants) {
                const CudnnFrontendContestCandidate& candidate = *candidateOf(contestant);
                if (candidate.failed && !contestant.failed()) {
                    contestant.fail(std::string(backward ? "its backward: " : "its forward: ") + candidate.rejection_reason);
                }
            }
        };
        timeDirection(/*backward=*/false);
        if (training) timeDirection(/*backward=*/true);
    }

    const Contestant& direct_engine = contestants[0];
    const Contestant& cudnn_engine = contestants[1];
    result.direct_failure = direct_engine.failure;
    result.cudnn_failure = cudnn_engine.failure;
    if (direct_engine.failed() && cudnn_engine.failed()) {
        throw std::runtime_error("Convolution layer contest: neither engine ran. The direct kernels: " + result.direct_failure +
                                 ". cuDNN: " + result.cudnn_failure + ".");
    }
    if (!direct_engine.failed()) {
        result.direct_forward_us = microsecondsOf(direct_engine.forward);
        if (training) result.direct_backward_us = microsecondsOf(direct_engine.backward);
    }
    if (!cudnn_engine.failed()) {
        result.cudnn_forward_us = microsecondsOf(cudnn_engine.forward);
        if (training) result.cudnn_backward_us = microsecondsOf(cudnn_engine.backward);
    }
    result.direct_forward_timing = timingOf(direct_engine.forward, direct_engine.forwards, !direct_engine.graphs.empty() && direct_engine.graphs.front() != nullptr);
    result.cudnn_forward_timing = timingOf(cudnn_engine.forward, cudnn_engine.forwards, !cudnn_engine.graphs.empty() && cudnn_engine.graphs.front() != nullptr);
    if (training) {
        result.direct_backward_timing = timingOf(direct_engine.backward, direct_engine.backwards);
        result.cudnn_backward_timing = timingOf(cudnn_engine.backward, cudnn_engine.backwards);
    }

    // What the layer runs (ConvNdLayerContest.h). In a tie's order: the direct kernels both ways, cuDNN's forward
    // with their backward, cuDNN both ways. An inference layer: the first or the last, by the forwards.
    struct Choice {
        ConvNdLayerEngine forward, backward;
        double us;
    };
    const double infinity = std::numeric_limits<double>::infinity();
    // An engine the screen took out is not run, whatever its one slot's times say, unless the other failed since.
    const bool direct_out = screened[0] && !cudnn_engine.failed(), cudnn_out = screened[1] && !direct_engine.failed();
    const std::array<Choice, 3> choices = {{
        {ConvNdLayerEngine::DIRECT, ConvNdLayerEngine::DIRECT,
         direct_out ? infinity : training ? result.direct_forward_us + result.direct_backward_us : result.direct_forward_us},
        // Two forms of the library's convolution are each a whole, unless the caller mixes them.
        {ConvNdLayerEngine::CUDNN, ConvNdLayerEngine::DIRECT,
         mixes && !direct_out && !cudnn_out ? result.cudnn_forward_us + result.direct_backward_us : infinity},
        {ConvNdLayerEngine::CUDNN, ConvNdLayerEngine::CUDNN,
         cudnn_out ? infinity : training ? result.cudnn_forward_us + result.cudnn_backward_us : result.cudnn_forward_us},
    }};
    size_t chosen = choices.size();
    for (size_t i = 0; i < choices.size(); ++i) {
        if (!std::isfinite(choices[i].us)) continue;
        if (chosen == choices.size() || beats(choices[i].us, static_cast<int64_t>(i), choices[chosen].us, static_cast<int64_t>(chosen))) chosen = i;
    }
    if (chosen == choices.size()) {
        throw std::runtime_error("Convolution layer contest: no engine has a time. The direct kernels: " + result.direct_failure +
                                 ". cuDNN: " + result.cudnn_failure + ".");
    }
    result.forward = choices[chosen].forward;
    result.backward = choices[chosen].backward;
    return result;
}

}  // namespace

ConvNdLayerContestResult convNdLayerContest(const PhysicalOutputs& direct,
                                            const PhysicalOutputs& cudnn,
                                            const std::unordered_map<std::string, Tensor>& inputs,
                                            const std::string& rotating_input,
                                            const std::vector<std::string>& parameters,
                                            const std::string& output_name,
                                            const std::string& configuration,
                                            bool training,
                                            bool input_gradient,
                                            Stream& stream,
                                            bool forms_mix) {
    if (!inputs.contains(rotating_input)) {
        throw std::invalid_argument("Convolution layer contest: no input named " + rotating_input + ".");
    }
    bool every_other_input_once = parameters.size() + 1 == inputs.size();
    for (size_t i = 0; i < parameters.size() && every_other_input_once; ++i) {
        every_other_input_once = parameters[i] != rotating_input && inputs.contains(parameters[i]) &&
                                 std::find(parameters.begin(), parameters.begin() + static_cast<std::ptrdiff_t>(i), parameters[i]) ==
                                     parameters.begin() + static_cast<std::ptrdiff_t>(i);
    }
    if (!every_other_input_once) {
        throw std::invalid_argument("Convolution layer contest: the parameters are the inputs other than " + rotating_input +
                                    ", each once.");
    }
    if (inputs.contains(kUpstreamInput)) {
        throw std::invalid_argument(std::string("Convolution layer contest: an input may not be named ") + kUpstreamInput + ".");
    }
    std::string key = contestKey(direct, inputs, configuration, training, stream);
    for (const std::string& parameter : parameters) key += "|then=" + parameter;
    if (training && !input_gradient) key += "|no-input-gradient";
    if (forms_mix) key += "|forms-mix";
    if (ScopedKernelFusion::active()) key += "|graphs=" + std::to_string(static_cast<int>(cudnnFusedGraphSetting()));
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    if (const auto found = kept.results.find(key); found != kept.results.end()) {
        ConvNdLayerContestResult result = found->second;
        result.cached = true;
        return result;
    }
    ConvNdLayerContestResult result = timeEngines(direct, cudnn, inputs, rotating_input, parameters, output_name, training, input_gradient, stream, forms_mix);
    result.key = key;
    if (kept.results.size() >= kKeptResults) kept.results.erase(kept.results.begin());
    kept.results.emplace(key, result);
    kept.last = result;
    ++kept.timed;
    return result;
}

uint64_t convNdLayerContestsTimed() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    return kept.timed;
}

std::optional<ConvNdLayerContestResult> lastConvNdLayerContest() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    return kept.last;
}

void clearConvNdLayerContestsForTests() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    kept.results.clear();
    kept.last.reset();
}

namespace {
// 0: the environment's; else 1 + the setting a test made.
std::atomic<uint32_t> forward_as_backward_data_for_tests{0};
}  // namespace

ConvForwardAsBackwardData parseConvForwardAsBackwardData(const char* text) {
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "rule") == 0) return ConvForwardAsBackwardData::RULE;
    if (std::strcmp(text, "always") == 0) return ConvForwardAsBackwardData::ALWAYS;
    if (std::strcmp(text, "never") == 0) return ConvForwardAsBackwardData::NEVER;
    throw std::invalid_argument(std::string("THOR_CONV_FORWARD_AS_BACKWARD_DATA is rule, always or never, not \"") + text + "\".");
}

ConvForwardAsBackwardData convForwardAsBackwardData() {
    const uint32_t set = forward_as_backward_data_for_tests.load();
    if (set != 0) return static_cast<ConvForwardAsBackwardData>(set - 1U);
    static const ConvForwardAsBackwardData from_environment =
        parseConvForwardAsBackwardData(std::getenv("THOR_CONV_FORWARD_AS_BACKWARD_DATA"));
    return from_environment;
}

void setConvForwardAsBackwardDataForTests(std::optional<ConvForwardAsBackwardData> setting) {
    forward_as_backward_data_for_tests.store(setting.has_value() ? 1U + static_cast<uint32_t>(setting.value()) : 0U);
}

namespace {
// 0: the environment's; else 1 + whether a test turned the screen on.
std::atomic<uint32_t> contest_screens_for_tests{0};
}  // namespace

bool convNdLayerContestScreens() {
    const uint32_t set = contest_screens_for_tests.load();
    if (set != 0) return set == 2U;
    static const bool from_environment = []() {
        const char* text = std::getenv("THOR_CONVND_CONTEST_SCREEN");
        if (text == nullptr || text[0] == '\0' || std::strcmp(text, "1") == 0) return true;
        if (std::strcmp(text, "0") == 0) return false;
        throw std::invalid_argument(std::string("THOR_CONVND_CONTEST_SCREEN is 1 or 0, not \"") + text + "\".");
    }();
    return from_environment;
}

void setConvNdLayerContestScreenForTests(std::optional<bool> screens) {
    contest_screens_for_tests.store(screens.has_value() ? (screens.value() ? 2U : 1U) : 0U);
}

namespace {
std::atomic<uint32_t> transpose_form_for_tests{0};  // 0: the environment's; else 1 + the setting a test made
}  // namespace

ConvTransposeForm parseConvTransposeForm(const char* text) {
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "rule") == 0) return ConvTransposeForm::RULE;
    if (std::strcmp(text, "library") == 0) return ConvTransposeForm::LIBRARY;
    if (std::strcmp(text, "gemm") == 0) return ConvTransposeForm::GEMM;
    if (std::strcmp(text, "mixed") == 0) return ConvTransposeForm::MIXED;
    throw std::invalid_argument(std::string("THOR_CONV_TRANSPOSE_FORM is rule, library, gemm or mixed, not \"") + text + "\".");
}

ConvTransposeForm convTransposeForm() {
    const uint32_t set = transpose_form_for_tests.load();
    if (set != 0) return static_cast<ConvTransposeForm>(set - 1U);
    static const ConvTransposeForm from_environment = parseConvTransposeForm(std::getenv("THOR_CONV_TRANSPOSE_FORM"));
    return from_environment;
}

void setConvTransposeFormForTests(std::optional<ConvTransposeForm> form) {
    transpose_form_for_tests.store(form.has_value() ? 1U + static_cast<uint32_t>(form.value()) : 0U);
}

}  // namespace ThorImplementation

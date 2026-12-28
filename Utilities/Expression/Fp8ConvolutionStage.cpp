#include "Utilities/Expression/Fp8ConvolutionStage.h"

#include "Utilities/Common/ContestColdStart.h"
#include "Utilities/Common/CudnnFrontendPlanContest.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ThorImplementation {

namespace {

// The operands are random numbers up to this, as the layers' contest's (ConvNdLayerContest.cpp).
constexpr double kLargestOperand = 1.0;
constexpr size_t kKeptResults = 1024;
constexpr uint64_t kSlotBytesTarget = 16ULL * 1024ULL * 1024ULL;
constexpr int kMaxSlots = 8;
// A plan's first run sets it up, and its second is where cuDNN's stage decides whether to replay it as a CUDA graph,
// which its third captures (ConvolutionStage.h).
constexpr int kRunsBeforeTiming = 3;

// What a test or a benchmark set: 0 the environment's, else 1 + the Fp8ConvolutionEngines value.
std::atomic<uint32_t> engines_for_tests{0};

struct KeptContests {
    std::mutex mutex;  // held through a contest: two are not timed at once
    std::map<std::string, Fp8ConvolutionContestResult> results;
    std::optional<Fp8ConvolutionContestResult> last;
    uint64_t timed = 0;
};

KeptContests& keptContests() {
    static KeptContests kept;
    return kept;
}

struct Slot {
    Fp8ConvolutionTensors tensors;
    std::function<void()> rival;
};

// The tensors a pass has.
constexpr Tensor Fp8ConvolutionTensors::* kTensors[] = {&Fp8ConvolutionTensors::x, &Fp8ConvolutionTensors::filter, &Fp8ConvolutionTensors::y,
                                                        &Fp8ConvolutionTensors::dx, &Fp8ConvolutionTensors::dw};

double microsecondsOf(const CudnnFrontendContestCandidate& candidate) {
    return candidate.failed || !std::isfinite(candidate.score_ms) ? std::numeric_limits<double>::infinity()
                                                                  : 1000.0 * static_cast<double>(candidate.score_ms);
}

// fp8: null where FP8 does not run, with why in result.fp8_failure.
void timeEngines(Fp8ConvolutionContestResult& result,
                 const Fp8Convolution* fp8,
                 const Fp8ConvolutionTensors& tensors,
                 Stream& stream,
                 const Fp8ConvolutionRival& rival) {
    const TensorPlacement placement = tensors.y.getPlacement();
    // candidates[0] is FP8: a tie is the lower plan index's.
    std::array<CudnnFrontendContestCandidate, 2> candidates;
    candidates[0].plan_index = 0;
    candidates[1].plan_index = 1;

    uint64_t slot_bytes = 0;
    for (const auto tensor : kTensors)
        if ((tensors.*tensor).isInitialized()) slot_bytes += (tensors.*tensor).getArraySizeInBytes();
    const int wanted = static_cast<int>(std::clamp<uint64_t>((kSlotBytesTarget + slot_bytes - 1) / slot_bytes, 1, kMaxSlots));
    const uint64_t other_bytes = 2 * ContestColdStart::bytes(stream.getGpuNum()) + fp8->scratchBytes();
    const int slot_count = std::max(1, std::min(wanted, cudnnFrontendContestRotationSlots(slot_bytes, placement, other_bytes, candidates.size())));
    result.slots = static_cast<uint32_t>(slot_count);

    ContestColdStart cold(placement, stream);
    const StageScratch scratch = StageScratch::leased(stream, fp8->scratchBytes(), "fp8_convolution_contest");
    std::vector<Slot> slots;
    for (int i = 0; i < slot_count; ++i) {
        Slot slot;
        for (const auto tensor : kTensors) {
            if (!(tensors.*tensor).isInitialized()) continue;
            slot.tensors.*tensor = Tensor(placement, (tensors.*tensor).getDescriptor());
            (slot.tensors.*tensor).fillRandom(-kLargestOperand, kLargestOperand, stream);
        }
        slots.push_back(std::move(slot));
    }
    const auto runFp8 = [&](const Slot& slot) {
        fp8->run(slot.tensors, scratch.tensorFor(stream, "FP8 convolution contest").value(), stream);
    };
    // Each engine a few times on every slot before it is timed. One that throws is out.
    const auto prepareEngine = [&](size_t engine, std::string& failure) {
        try {
            for (Slot& slot : slots) {
                if (engine == 1) slot.rival = rival(slot.tensors);
                for (int i = 0; i < kRunsBeforeTiming; ++i) {
                    if (engine == 0) {
                        runFp8(slot);
                    } else {
                        slot.rival();
                    }
                }
            }
            stream.synchronize();
        } catch (const std::exception& e) {
            failure = e.what();
            markCudnnFrontendContestCandidateFailed(candidates[engine], stream, failure);
        }
    };
    prepareEngine(0, result.fp8_failure);
    prepareEngine(1, result.cudnn_failure);

    size_t selected = 0;
    runTimedContest(
        stream,
        {&candidates[0], &candidates[1]},
        [&](const CudnnFrontendContestCandidate& candidate) { selected = static_cast<size_t>(candidate.plan_index); },
        [&](int iteration) {
            const Slot& slot = slots[static_cast<size_t>(iteration) % slots.size()];
            if (selected == 0) {
                runFp8(slot);
            } else {
                slot.rival();
            }
        },
        "FP8 convolution",
        static_cast<uint32_t>(slots.size()),
        [&]() {
            cold.emptyCache(stream);
            // What the layer before (or, of a gradient, after) has just written.
            for (Slot& slot : slots) (fp8->spec().forward() ? slot.tensors.x : slot.tensors.y).fillRandom(-kLargestOperand, kLargestOperand, stream);
        });
    stream.synchronize();
    if (candidates[0].failed && result.fp8_failure.empty()) result.fp8_failure = candidates[0].rejection_reason;
    if (candidates[1].failed && result.cudnn_failure.empty()) result.cudnn_failure = candidates[1].rejection_reason;
    result.fp8_us = microsecondsOf(candidates[0]);
    result.cudnn_us = microsecondsOf(candidates[1]);
    result.fp8 = std::isfinite(result.fp8_us) &&
                 (!std::isfinite(result.cudnn_us) || cudnnFrontendContestScoreBeats(candidates[0].score_ms, 0, candidates[1].score_ms, 1));
}

}  // namespace

Fp8ConvolutionEngines parseFp8ConvolutionEngines(const char* text) {
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "timed") == 0) return Fp8ConvolutionEngines::TIMED;
    if (std::strcmp(text, "fp8") == 0) return Fp8ConvolutionEngines::FP8;
    if (std::strcmp(text, "cudnn") == 0) return Fp8ConvolutionEngines::CUDNN;
    throw std::invalid_argument(std::string("THOR_FP8_CONVOLUTIONS is timed, fp8 or cudnn, not \"") + text + "\".");
}

Fp8ConvolutionEngines fp8ConvolutionEngines() {
    const uint32_t set = engines_for_tests.load();
    if (set != 0) return static_cast<Fp8ConvolutionEngines>(set - 1U);
    static const Fp8ConvolutionEngines from_environment = parseFp8ConvolutionEngines(std::getenv("THOR_FP8_CONVOLUTIONS"));
    return from_environment;
}

void setFp8ConvolutionEnginesForTests(std::optional<Fp8ConvolutionEngines> engines) {
    engines_for_tests.store(engines.has_value() ? 1U + static_cast<uint32_t>(engines.value()) : 0U);
}

uint64_t fp8ConvolutionContestsTimed() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    return kept.timed;
}

std::optional<Fp8ConvolutionContestResult> lastFp8ConvolutionContest() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    return kept.last;
}

std::vector<Fp8ConvolutionContestResult> keptFp8ConvolutionContests() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    std::vector<Fp8ConvolutionContestResult> results;
    results.reserve(kept.results.size());
    for (const auto& [key, result] : kept.results) results.push_back(result);
    return results;
}

void clearFp8ConvolutionContestsForTests() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    kept.results.clear();
    kept.last.reset();
}

StampedFp8Convolution::StampedFp8Convolution(std::shared_ptr<const Fp8Convolution> convolution, Fp8ConvolutionTensors tensors, const Stream& stream)
    : convolution(std::move(convolution)),
      tensors(std::move(tensors)),
      stream(stream),
      scratch(StageScratch::leased(stream, this->convolution->scratchBytes(), "fp8_convolution", toString(this->convolution->spec()))) {}

void StampedFp8Convolution::runOn(Stream& run_stream) const {
    if (run_stream != stream) throw std::runtime_error("StampedFp8Convolution runs on the stream it was stamped on: its scratch is that stream's.");
    if (kept_filter.has_value() && !kept_filter_is_current) {
        convolution->keepFilter(tensors.filter, kept_filter.value(), run_stream);
        kept_filter_is_current = true;
    }
    convolution->run(tensors, scratch.tensorFor(run_stream, "FP8 convolution").value(), run_stream, kept_filter.has_value() ? &*kept_filter : nullptr);
}

void StampedFp8Convolution::privatizeScratchForGraphCapture() const {
    scratch.privatize("fp8_convolution_graph_capture");
    kept_filter.reset();  // the graph replays what is captured: the filter is quantized every run
}

void StampedFp8Convolution::keepFilter() const {
    if (!spec().forward() || kept_filter.has_value()) return;
    kept_filter.emplace(tensors.filter.getPlacement(), TensorDescriptor(DataType::UINT8, {convolution->keptFilterBytes()}));
    kept_filter_is_current = false;
}

StageIoDiagnostic StampedFp8Convolution::ioDiagnostic() const {
    StageIoDiagnostic diagnostic;
    diagnostic.detail = convolution->describe();
    if (spec().readsX()) detail::addStageTensor(diagnostic.reads, "input", tensors.x);
    if (spec().readsFilter()) detail::addStageTensor(diagnostic.reads, "filter", tensors.filter);
    if (spec().forward()) {
        detail::addStageTensor(diagnostic.writes, "output", tensors.y);
    } else {
        detail::addStageTensor(diagnostic.reads, "dY", tensors.y);
    }
    if (spec().writesDx()) detail::addStageTensor(diagnostic.writes, "dX", tensors.dx);
    if (spec().writesDw()) detail::addStageTensor(diagnostic.writes, "dW", tensors.dw);
    return diagnostic;
}

namespace {

std::shared_ptr<const Fp8Convolution> buildFor(const Fp8ConvolutionSpec& spec, const Fp8ConvolutionTensors& tensors, int device_num) {
    uint64_t output_address = 0;
    if (spec.forward()) output_address |= reinterpret_cast<uint64_t>(tensors.y.getMemPtr<void>());
    if (spec.writesDx()) output_address |= reinterpret_cast<uint64_t>(tensors.dx.getMemPtr<void>());
    if (spec.writesDw()) output_address |= reinterpret_cast<uint64_t>(tensors.dw.getMemPtr<void>());
    return std::make_shared<const Fp8Convolution>(spec, device_num, output_address);
}

std::string keyOf(const Fp8ConvolutionSpec& spec, const std::string& rival_key, int device_num) {
    return "gpu=" + std::to_string(device_num) + "|" + toString(spec) + "|" + rival_key;
}

// The pass's contest: the kept one, or timed now. convolution: what was built to time it, where it was. The caller holds
// kept's mutex.
Fp8ConvolutionContestResult contestOf(KeptContests& kept, const Fp8ConvolutionSpec& spec, const Fp8ConvolutionTensors& tensors, const Stream& stream,
                                      const std::string& rival_key, const Fp8ConvolutionRival& rival,
                                      std::shared_ptr<const Fp8Convolution>& convolution) {
    const int device_num = stream.getGpuNum();
    const std::string key = keyOf(spec, rival_key, device_num);
    Fp8ConvolutionContestResult result;
    if (const auto found = kept.results.find(key); found != kept.results.end()) {
        result = found->second;
        result.cached = true;
    } else {
        result.key = key;
        try {
            convolution = buildFor(spec, tensors, device_num);
        } catch (const std::exception& e) {
            result.fp8_failure = e.what();
        }
        if (convolution) {
            Stream contest_stream = stream;
            timeEngines(result, convolution.get(), tensors, contest_stream, rival);
        }
        if (kept.results.size() >= kKeptResults) kept.results.erase(kept.results.begin());
        kept.results.emplace(key, result);
        ++kept.timed;
    }
    kept.last = result;
    return result;
}

}  // namespace

std::shared_ptr<StampedFp8Convolution> stampFp8Convolution(const Fp8ConvolutionSpec& spec,
                                                           const Fp8ConvolutionTensors& tensors,
                                                           const Stream& stream,
                                                           const std::string& rival_key,
                                                           const Fp8ConvolutionRival& rival) {
    const Fp8ConvolutionEngines engines = fp8ConvolutionEngines();
    const int device_num = stream.getGpuNum();
    if (engines == Fp8ConvolutionEngines::CUDNN || !deviceRunsFp8BlockScales(device_num)) return nullptr;
    std::shared_ptr<const Fp8Convolution> convolution;
    if (engines == Fp8ConvolutionEngines::TIMED) {
        KeptContests& kept = keptContests();
        const std::lock_guard<std::mutex> lock(kept.mutex);
        if (!contestOf(kept, spec, tensors, stream, rival_key, rival, convolution).fp8) return nullptr;
    }
    return std::make_shared<StampedFp8Convolution>(convolution ? convolution : buildFor(spec, tensors, device_num), tensors, stream);
}

bool fp8GradientsWin(const Fp8ConvolutionContestResult& both, const Fp8ConvolutionContestResult& input_gradient,
                     const Fp8ConvolutionContestResult& filter_gradient) {
    const double separate = std::min(input_gradient.fp8_us, input_gradient.cudnn_us) + std::min(filter_gradient.fp8_us, filter_gradient.cudnn_us);
    return both.fp8 && both.fp8_us < separate;
}

std::shared_ptr<StampedFp8Convolution> stampFp8Gradients(const Fp8ConvolutionSpec& input_gradient,
                                                         const Fp8ConvolutionSpec& filter_gradient,
                                                         const Fp8ConvolutionTensors& tensors,
                                                         const Stream& stream,
                                                         const std::string& rival_key,
                                                         const Fp8ConvolutionRival& rival) {
    const Fp8ConvolutionEngines engines = fp8ConvolutionEngines();
    const int device_num = stream.getGpuNum();
    const std::optional<Fp8ConvolutionSpec> spec = fp8GradientsSpec(input_gradient, filter_gradient);
    if (!spec.has_value() || engines == Fp8ConvolutionEngines::CUDNN || !deviceRunsFp8BlockScales(device_num)) return nullptr;
    std::shared_ptr<const Fp8Convolution> convolution;
    if (engines == Fp8ConvolutionEngines::TIMED) {
        KeptContests& kept = keptContests();
        const std::lock_guard<std::mutex> lock(kept.mutex);
        const auto separate = [&](const Fp8ConvolutionSpec& gradient) { return kept.results.find(keyOf(gradient, rival_key, device_num)); };
        const auto dx = separate(input_gradient), dw = separate(filter_gradient);
        // One that FP8 cannot run alone it cannot run with the other either.
        if (dx == kept.results.end() || dw == kept.results.end() || !dx->second.fp8_failure.empty() || !dw->second.fp8_failure.empty()) return nullptr;
        const Fp8ConvolutionContestResult dx_result = dx->second, dw_result = dw->second;
        if (!fp8GradientsWin(contestOf(kept, spec.value(), tensors, stream, rival_key, rival, convolution), dx_result, dw_result)) return nullptr;
    }
    return std::make_shared<StampedFp8Convolution>(convolution ? convolution : buildFor(spec.value(), tensors, device_num), tensors, stream);
}

}  // namespace ThorImplementation

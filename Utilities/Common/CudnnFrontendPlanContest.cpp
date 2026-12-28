#include "Utilities/Common/CudnnFrontendPlanContest.h"

#include "Utilities/Common/Event.h"
#include "Utilities/Common/TimingContestHold.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"

#include "Utilities/Common/CudnnFrontendInclude.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ThorImplementation {

namespace fe = cudnn_frontend;

namespace {

constexpr double kMaxHoldMicroseconds = 20000.0;
// The host's time to queue one execution, assumed until a sample has measured it.
constexpr double kFirstQueueMicrosecondsPerLaunch = 50.0;

constexpr uint64_t kTargetRotationBytes = 512ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMinFreeMemReserveBytes = 512ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxFreeMemFractionDivisor = 4;

struct ContestTimer {
    explicit ContestTimer(int gpu_num)
        : start(gpu_num, /*enableTiming=*/true), stop(gpu_num, /*enableTiming=*/true, /*expectingHostToWaitOnThisOne=*/true) {}

    Event start;
    Event stop;
    double queue_microseconds_per_launch = kFirstQueueMicrosecondsPerLaunch;
    // The host's time in the caller's prepare, in the sample before (0 until one has measured it, and without one).
    double prepare_microseconds = 0.0;
};

void selectPlan(fe::graph::Graph& graph, const Stream& stream, int64_t plan_index, const char* op_name) {
    auto status = graph.build_plan_at_index(stream.getCudnnHandle(), plan_index);
    if (!status.is_good()) {
        throw std::runtime_error(std::string("Failed to build cuDNN Frontend ") + op_name +
                                 " execution plan during the contest: " + status.get_message());
    }
}

// Milliseconds per execution of the selected candidate. When host_us is given, it receives the host's microseconds to
// queue one execution in the sample that counted. prepare (where set) is called in every attempt, after the hold is
// queued and before the start event: what it queues runs between the hold and the timed executions, and the hold
// outlasts its queueing too. retaken (where given) says whether the sample was taken again.
float timeSample(const Stream& stream,
                 const TimedContestExecute& execute,
                 const TimedContestPrepare& prepare,
                 ContestTimer& timer,
                 int& iteration,
                 uint32_t launches,
                 double* host_us = nullptr,
                 bool retake_when_queueing_outlasts_hold = true,
                 bool* retaken = nullptr) {
    launches = std::max(launches, 1u);
    float milliseconds = std::numeric_limits<float>::infinity();
    if (retaken != nullptr) *retaken = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (retaken != nullptr && attempt > 0) *retaken = true;
        const double hold_microseconds = std::clamp(
            1.5 * (timer.queue_microseconds_per_launch * static_cast<double>(launches) + timer.prepare_microseconds) + 20.0,
            20.0,
            kMaxHoldMicroseconds);
        holdStreamForTimingContest(stream, static_cast<uint32_t>(hold_microseconds));
        const auto queue_start = std::chrono::steady_clock::now();
        if (prepare) prepare();
        const auto launches_start = std::chrono::steady_clock::now();
        timer.start.record(stream);
        for (uint32_t i = 0; i < launches; ++i) {
            execute(iteration++);
        }
        timer.stop.record(stream);
        const auto queue_end = std::chrono::steady_clock::now();
        // What the hold has to outlast: the prepare's queueing and the executions'.
        const double queue_microseconds = std::chrono::duration<double, std::micro>(queue_end - queue_start).count();
        timer.prepare_microseconds = std::chrono::duration<double, std::micro>(launches_start - queue_start).count();
        timer.queue_microseconds_per_launch =
            std::chrono::duration<double, std::micro>(queue_end - launches_start).count() / static_cast<double>(launches);
        milliseconds = timer.stop.synchronizeAndReportElapsedTimeInMilliseconds(timer.start) / static_cast<float>(launches);
        if (host_us != nullptr) {
            *host_us = timer.queue_microseconds_per_launch;
        }
        if (queue_microseconds <= hold_microseconds || !retake_when_queueing_outlasts_hold) {
            break;
        }
    }
    return milliseconds;
}

uint32_t launchesPerSample(float launch_milliseconds, uint32_t max_launches) {
    if (!(launch_milliseconds > 0.0f) || !std::isfinite(launch_milliseconds)) {
        return 1;
    }
    const double launches =
        std::ceil(kCudnnFrontendContestSampleTargetMicroseconds / (1000.0 * static_cast<double>(launch_milliseconds)));
    return static_cast<uint32_t>(std::clamp(launches, 1.0, static_cast<double>(std::max(max_launches, 1u))));
}

float scoreSamples(const std::vector<float>& samples_ms) {
    if (samples_ms.empty()) {
        return std::numeric_limits<float>::infinity();
    }
    std::vector<float> sorted = samples_ms;
    std::sort(sorted.begin(), sorted.end());
    const size_t drop_each_side = sorted.size() >= 5 ? 1 : 0;
    double total_ms = 0.0;
    size_t count = 0;
    for (size_t i = drop_each_side; i < sorted.size() - drop_each_side; ++i) {
        if (!std::isfinite(sorted[i])) {
            continue;
        }
        total_ms += static_cast<double>(sorted[i]);
        ++count;
    }
    if (count == 0) {
        return std::numeric_limits<float>::infinity();
    }
    return static_cast<float>(total_ms / static_cast<double>(count));
}

void recordHostSample(CudnnFrontendContestCandidate& candidate, double host_us) {
    if (std::isfinite(host_us) && host_us >= 0.0) {
        candidate.host_samples_us.push_back(host_us);
    }
}

uint64_t saturatingAdd(uint64_t a, uint64_t b) { return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b; }

}  // namespace

void markCudnnFrontendContestCandidateFailed(CudnnFrontendContestCandidate& candidate, const Stream& stream, std::string reason) {
    candidate.failed = true;
    candidate.score_ms = std::numeric_limits<float>::infinity();
    candidate.rejection_reason = std::move(reason);
    candidate.samples_ms.clear();
    candidate.host_us = std::numeric_limits<double>::infinity();
    candidate.host_samples_us.clear();
    Stream recovery_stream = stream;
    try {
        recovery_stream.synchronize();
    } catch (const std::exception&) {
        // An asynchronous error left by the failed plan is reported by the next concrete execution. One failed
        // candidate must not stop the contest from choosing among the others.
    }
}

void runCudnnFrontendPlanContest(fe::graph::Graph& graph,
                                 const Stream& stream,
                                 const std::vector<CudnnFrontendContestCandidate*>& candidates,
                                 const CudnnFrontendContestExecute& execute,
                                 const char* op_name) {
    runCudnnFrontendPlanContest([&](const CudnnFrontendContestCandidate&) -> fe::graph::Graph& { return graph; }, stream, candidates, execute, op_name);
}

void runCudnnFrontendPlanContest(const CudnnFrontendContestGraph& graph_of,
                                 const Stream& stream,
                                 const std::vector<CudnnFrontendContestCandidate*>& candidates,
                                 const CudnnFrontendContestExecute& execute,
                                 const char* op_name) {
    if (!execute || !graph_of) {
        throw std::invalid_argument(std::string("cuDNN Frontend ") + op_name + " contest requires its graph and execute callbacks.");
    }
    fe::graph::Graph* graph = nullptr;  // the running candidate's
    runTimedContest(
        stream,
        candidates,
        [&](const CudnnFrontendContestCandidate& candidate) {
            graph = &graph_of(candidate);
            selectPlan(*graph, stream, candidate.plan_index, op_name);
        },
        [&](int iteration) { execute(*graph, iteration); },
        op_name);
}

void runTimedContest(const Stream& stream,
                     const std::vector<CudnnFrontendContestCandidate*>& candidates,
                     const TimedContestSelect& select,
                     const TimedContestExecute& execute,
                     const char* what,
                     uint32_t max_launches_per_sample,
                     const TimedContestPrepare& prepare) {
    max_launches_per_sample = std::clamp(max_launches_per_sample, 1u, kCudnnFrontendContestMaxLaunchesPerSample);
    // The two-execution samples (a lone candidate's score, the calibration), within the bound.
    const uint32_t pair_launches = std::min(2u, max_launches_per_sample);
    if (!select || !execute) {
        throw std::invalid_argument(std::string(what) + " contest requires its select and execute callbacks.");
    }
    if (candidates.empty()) {
        return;
    }
    std::vector<CudnnFrontendContestCandidate*> live;
    for (CudnnFrontendContestCandidate* candidate : candidates) {
        candidate->samples_ms.clear();
        candidate->samples_ms.reserve(kCudnnFrontendContestTimedRounds);
        candidate->score_ms = std::numeric_limits<float>::infinity();
        candidate->host_samples_us.clear();
        candidate->host_samples_us.reserve(kCudnnFrontendContestTimedRounds);
        candidate->host_us = std::numeric_limits<double>::infinity();
        candidate->retaken_samples = 0;
        candidate->screened_out = false;
        if (!candidate->failed) {
            live.push_back(candidate);
        }
    }

    int iteration = 0;
    if (live.size() == 1) {
        // A lone candidate has nothing to beat: check that it runs (one execution, then a synchronize), and score it by
        // one two-execution sample, for the diagnostics and the callers' rules.
        CudnnFrontendContestCandidate& candidate = *live.front();
        ContestTimer timer(stream.getGpuNum());
        try {
            select(candidate);
            execute(iteration++);
            Stream check_stream = stream;
            check_stream.synchronize();
            double host_us = std::numeric_limits<double>::infinity();
            const float milliseconds = timeSample(stream, execute, prepare, timer, iteration, pair_launches, &host_us);
            if (std::isfinite(milliseconds)) {
                candidate.samples_ms.push_back(milliseconds);
                candidate.score_ms = milliseconds;
                recordHostSample(candidate, host_us);
                candidate.host_us = medianCudnnFrontendContestHostMicroseconds(candidate.host_samples_us);
            } else {
                markCudnnFrontendContestCandidateFailed(candidate, stream, "timing produced a non-finite latency");
            }
        } catch (const std::exception& e) {
            markCudnnFrontendContestCandidateFailed(candidate, stream, std::string("execution failed: ") + e.what());
        }
        return;
    }

    // Warm-up: every candidate once, each execution followed by a synchronize. Its queueing time sizes the hold of the
    // candidate's screening sample.
    std::vector<double> warmup_host_us(candidates.size(), kFirstQueueMicrosecondsPerLaunch);
    std::vector<double> warmup_ms(candidates.size(), std::numeric_limits<double>::infinity());
    for (size_t index = 0; index < candidates.size(); ++index) {
        CudnnFrontendContestCandidate& candidate = *candidates[index];
        if (candidate.failed) {
            continue;
        }
        try {
            select(candidate);
            const auto queue_start = std::chrono::steady_clock::now();
            execute(iteration++);
            warmup_host_us[index] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
            // A select changes what runs (build_plan_at_index() the graph's selected plan); do not switch it while the
            // candidate before may still run. The timed samples end with their stop event's synchronize instead.
            Stream warmup_stream = stream;
            warmup_stream.synchronize();
            warmup_ms[index] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - queue_start).count();
        } catch (const std::exception& e) {
            markCudnnFrontendContestCandidateFailed(candidate, stream, std::string("warmup execution failed: ") + e.what());
        }
    }

    const auto screenOut = [&](size_t index, float milliseconds, double host_us, double times_the_fastest, const char* where) {
        CudnnFrontendContestCandidate& candidate = *candidates[index];
        candidate.screened_out = true;
        candidate.score_ms = milliseconds;
        candidate.samples_ms = {milliseconds};
        recordHostSample(candidate, host_us);
        candidate.host_us = medianCudnnFrontendContestHostMicroseconds(candidate.host_samples_us);
        std::ostringstream reason;
        reason << "screened out: " << times_the_fastest << "x the fastest in " << where;
        candidate.rejection_reason = reason.str();
    };
    const double fastest_warmup_ms = *std::min_element(warmup_ms.begin(), warmup_ms.end());
    for (size_t index = 0; index < candidates.size(); ++index) {
        if (!candidates[index]->failed && cudnnFrontendContestScreenedOutInWarmup(warmup_ms[index], fastest_warmup_ms))
            screenOut(index, static_cast<float>(warmup_ms[index]), warmup_host_us[index], warmup_ms[index] / fastest_warmup_ms, "its first execution");
    }

    ContestTimer timer(stream.getGpuNum());

    // Screening: one warm execution each, timed behind a hold sized by its warm-up queueing (no retake). A candidate
    // slower than kCudnnFrontendContestScreenRatio times the fastest, plus kCudnnFrontendContestScreenSlackMicroseconds,
    // cannot win: it keeps that one sample as its score and leaves the contest.
    std::vector<float> screen_ms(candidates.size(), std::numeric_limits<float>::infinity());
    std::vector<double> screen_host_us(candidates.size(), std::numeric_limits<double>::infinity());
    float fastest_screen_ms = std::numeric_limits<float>::infinity();
    for (size_t index = 0; index < candidates.size(); ++index) {
        CudnnFrontendContestCandidate& candidate = *candidates[index];
        if (candidate.failed || candidate.screened_out) {
            continue;
        }
        try {
            select(candidate);
            timer.queue_microseconds_per_launch = warmup_host_us[index];
            screen_ms[index] = timeSample(stream, execute, prepare, timer, iteration, 1, &screen_host_us[index],
                                          /*retake_when_queueing_outlasts_hold=*/false);
            if (!std::isfinite(screen_ms[index])) {
                markCudnnFrontendContestCandidateFailed(candidate, stream, "screening produced a non-finite latency");
                continue;
            }
            fastest_screen_ms = std::min(fastest_screen_ms, screen_ms[index]);
        } catch (const std::exception& e) {
            markCudnnFrontendContestCandidateFailed(candidate, stream, std::string("screening execution failed: ") + e.what());
        }
    }
    for (size_t index = 0; index < candidates.size(); ++index) {
        CudnnFrontendContestCandidate& candidate = *candidates[index];
        if (candidate.failed || candidate.screened_out || !cudnnFrontendContestScreenedOut(screen_ms[index], fastest_screen_ms)) {
            continue;
        }
        screenOut(index, screen_ms[index], screen_host_us[index], screen_ms[index] / fastest_screen_ms, "one warm execution");
    }

    // A sample's hold is sized by its own candidate's queueing, in its sample before (the screening's at first): two
    // candidates may queue in very different times.
    std::vector<double> queue_us = warmup_host_us;
    for (size_t index = 0; index < candidates.size(); ++index) {
        if (std::isfinite(screen_host_us[index])) queue_us[index] = screen_host_us[index];
    }
    for (size_t index = 0; index < candidates.size(); ++index) {
        CudnnFrontendContestCandidate* candidate = candidates[index];
        if (candidate->failed || candidate->screened_out) {
            continue;
        }
        try {
            select(*candidate);
            timer.queue_microseconds_per_launch = queue_us[index];
            candidate->launches_per_sample =
                launchesPerSample(timeSample(stream, execute, prepare, timer, iteration, pair_launches), max_launches_per_sample);
            queue_us[index] = timer.queue_microseconds_per_launch;
        } catch (const std::exception& e) {
            markCudnnFrontendContestCandidateFailed(*candidate, stream, std::string("calibration execution failed: ") + e.what());
        }
    }

    for (int round = 0; round < kCudnnFrontendContestTimedRounds; ++round) {
        for (size_t offset = 0; offset < candidates.size(); ++offset) {
            const size_t index = (offset + static_cast<size_t>(round)) % candidates.size();
            CudnnFrontendContestCandidate& candidate = *candidates[index];
            if (candidate.failed || candidate.screened_out) {
                continue;
            }
            try {
                select(candidate);
                double host_us = std::numeric_limits<double>::infinity();
                bool retaken = false;
                timer.queue_microseconds_per_launch = queue_us[index];
                const float milliseconds = timeSample(stream, execute, prepare, timer, iteration, candidate.launches_per_sample, &host_us,
                                                      /*retake_when_queueing_outlasts_hold=*/true, &retaken);
                queue_us[index] = timer.queue_microseconds_per_launch;
                if (retaken) ++candidate.retaken_samples;
                if (std::isfinite(milliseconds)) {
                    candidate.samples_ms.push_back(milliseconds);
                    recordHostSample(candidate, host_us);
                } else {
                    markCudnnFrontendContestCandidateFailed(candidate, stream, "timing produced a non-finite latency");
                }
            } catch (const std::exception& e) {
                markCudnnFrontendContestCandidateFailed(candidate, stream, std::string("timed execution failed: ") + e.what());
            }
        }
    }

    for (CudnnFrontendContestCandidate* candidate : candidates) {
        if (!candidate->failed && !candidate->screened_out && !candidate->samples_ms.empty()) {
            candidate->score_ms = scoreSamples(candidate->samples_ms);
            candidate->host_us = medianCudnnFrontendContestHostMicroseconds(candidate->host_samples_us);
        }
    }

    Stream done_stream = stream;
    done_stream.synchronize();
}

bool cudnnFrontendContestScreenedOut(float screen_ms, float fastest_screen_ms) {
    if (!std::isfinite(screen_ms) || !std::isfinite(fastest_screen_ms)) {
        return false;
    }
    return static_cast<double>(screen_ms) >
           kCudnnFrontendContestScreenRatio * static_cast<double>(fastest_screen_ms) + kCudnnFrontendContestScreenSlackMicroseconds / 1000.0;
}

bool cudnnFrontendContestScreenedOutInWarmup(double warmup_ms, double fastest_warmup_ms) {
    return std::isfinite(warmup_ms) && std::isfinite(fastest_warmup_ms) &&
           warmup_ms > kCudnnFrontendContestWarmupScreenRatio * fastest_warmup_ms + kCudnnFrontendContestWarmupScreenSlackMilliseconds;
}

double medianCudnnFrontendContestHostMicroseconds(const std::vector<double>& samples_us) {
    if (samples_us.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    std::vector<double> sorted = samples_us;
    std::sort(sorted.begin(), sorted.end());
    const size_t middle = sorted.size() / 2;
    return sorted.size() % 2 == 1 ? sorted[middle] : 0.5 * (sorted[middle - 1] + sorted[middle]);
}

bool cudnnFrontendContestScoreBeats(float a_ms, int64_t a_plan_index, float b_ms, int64_t b_plan_index) {
    const double tolerance = std::max(static_cast<double>(b_ms) * kCudnnFrontendContestTieTolerance, 1.0e-6);
    if (static_cast<double>(a_ms) + tolerance < static_cast<double>(b_ms)) {
        return true;
    }
    return std::fabs(static_cast<double>(a_ms) - static_cast<double>(b_ms)) <= tolerance && a_plan_index < b_plan_index;
}

std::optional<size_t> fastestCudnnFrontendContestCandidate(const std::vector<CudnnFrontendContestCandidate*>& candidates) {
    std::optional<size_t> fastest;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const CudnnFrontendContestCandidate& candidate = *candidates[i];
        if (candidate.failed || !std::isfinite(candidate.score_ms)) {
            continue;
        }
        if (!fastest.has_value() || cudnnFrontendContestScoreBeats(candidate.score_ms,
                                                                    candidate.plan_index,
                                                                    candidates[fastest.value()]->score_ms,
                                                                    candidates[fastest.value()]->plan_index)) {
            fastest = i;
        }
    }
    return fastest;
}

int cudnnFrontendContestRotationSlots(uint64_t rotating_slot_bytes,
                                      const TensorPlacement& placement,
                                      uint64_t workspace_bytes,
                                      size_t candidate_count) {
    if (rotating_slot_bytes == 0 || candidate_count <= 1) {
        return 1;
    }

    uint64_t available = std::numeric_limits<uint64_t>::max();
    if (placement.getMemDevice() == TensorPlacement::MemDevices::GPU) {
        const uint64_t free_bytes = static_cast<uint64_t>(MachineEvaluator::instance().getFreeMemBytes(placement.getDeviceNum()));
        const uint64_t reserve_bytes = std::min(free_bytes, kMinFreeMemReserveBytes);
        available = (free_bytes - reserve_bytes) / kMaxFreeMemFractionDivisor;
        // The one shared workspace comes out of the same budget, once.
        available = available > workspace_bytes ? available - workspace_bytes : 0;
    }

    const uint64_t affordable_slots = std::max<uint64_t>(1, available / rotating_slot_bytes);
    const uint64_t target_slots = std::max<uint64_t>(1, saturatingAdd(kTargetRotationBytes, rotating_slot_bytes - 1) / rotating_slot_bytes);
    const uint64_t slots =
        std::min<uint64_t>(static_cast<uint64_t>(kCudnnFrontendContestMaxRotationSlots), std::min(target_slots, affordable_slots));
    return static_cast<int>(std::max<uint64_t>(1, slots));
}

}  // namespace ThorImplementation

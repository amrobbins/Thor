#include "Utilities/Common/CudnnFrontendPlanContest.h"

#include "Utilities/Common/Event.h"
#include "Utilities/Common/TimingContestHold.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"

#include <cudnn_frontend.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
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
};

void selectPlan(fe::graph::Graph& graph, const Stream& stream, int64_t plan_index, const char* op_name) {
    auto status = graph.build_plan_at_index(stream.getCudnnHandle(), plan_index);
    if (!status.is_good()) {
        throw std::runtime_error(std::string("Failed to build cuDNN Frontend ") + op_name +
                                 " execution plan during the contest: " + status.get_message());
    }
}

// Milliseconds per execution of the graph's selected plan.
float timeSample(fe::graph::Graph& graph,
                 const Stream& stream,
                 const CudnnFrontendContestExecute& execute,
                 ContestTimer& timer,
                 int& iteration,
                 uint32_t launches) {
    launches = std::max(launches, 1u);
    float milliseconds = std::numeric_limits<float>::infinity();
    for (int attempt = 0; attempt < 2; ++attempt) {
        const double hold_microseconds =
            std::clamp(1.5 * timer.queue_microseconds_per_launch * static_cast<double>(launches) + 20.0, 20.0, kMaxHoldMicroseconds);
        holdStreamForTimingContest(stream, static_cast<uint32_t>(hold_microseconds));
        const auto queue_start = std::chrono::steady_clock::now();
        timer.start.record(stream);
        for (uint32_t i = 0; i < launches; ++i) {
            execute(graph, iteration++);
        }
        timer.stop.record(stream);
        const double queue_microseconds =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
        timer.queue_microseconds_per_launch = queue_microseconds / static_cast<double>(launches);
        milliseconds = timer.stop.synchronizeAndReportElapsedTimeInMilliseconds(timer.start) / static_cast<float>(launches);
        if (queue_microseconds <= hold_microseconds) {
            break;
        }
    }
    return milliseconds;
}

uint32_t launchesPerSample(float launch_milliseconds) {
    if (!(launch_milliseconds > 0.0f) || !std::isfinite(launch_milliseconds)) {
        return 1;
    }
    const double launches =
        std::ceil(kCudnnFrontendContestSampleTargetMicroseconds / (1000.0 * static_cast<double>(launch_milliseconds)));
    return static_cast<uint32_t>(std::clamp(launches, 1.0, static_cast<double>(kCudnnFrontendContestMaxLaunchesPerSample)));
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

uint64_t saturatingAdd(uint64_t a, uint64_t b) { return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b; }

}  // namespace

void markCudnnFrontendContestCandidateFailed(CudnnFrontendContestCandidate& candidate, const Stream& stream, std::string reason) {
    candidate.failed = true;
    candidate.score_ms = std::numeric_limits<float>::infinity();
    candidate.rejection_reason = std::move(reason);
    candidate.samples_ms.clear();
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
    if (!execute) {
        throw std::invalid_argument(std::string("cuDNN Frontend ") + op_name + " contest requires an execute callback.");
    }
    if (candidates.empty()) {
        return;
    }
    std::vector<CudnnFrontendContestCandidate*> live;
    for (CudnnFrontendContestCandidate* candidate : candidates) {
        candidate->samples_ms.clear();
        candidate->samples_ms.reserve(kCudnnFrontendContestTimedRounds);
        candidate->score_ms = std::numeric_limits<float>::infinity();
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
            selectPlan(graph, stream, candidate.plan_index, op_name);
            execute(graph, iteration++);
            Stream check_stream = stream;
            check_stream.synchronize();
            const float milliseconds = timeSample(graph, stream, execute, timer, iteration, 2);
            if (std::isfinite(milliseconds)) {
                candidate.samples_ms.push_back(milliseconds);
                candidate.score_ms = milliseconds;
            } else {
                markCudnnFrontendContestCandidateFailed(candidate, stream, "timing produced a non-finite latency");
            }
        } catch (const std::exception& e) {
            markCudnnFrontendContestCandidateFailed(candidate, stream, std::string("execution failed: ") + e.what());
        }
        return;
    }

    for (int warmup = 0; warmup < kCudnnFrontendContestWarmupRounds; ++warmup) {
        for (size_t offset = 0; offset < candidates.size(); ++offset) {
            CudnnFrontendContestCandidate& candidate = *candidates[(offset + static_cast<size_t>(warmup)) % candidates.size()];
            if (candidate.failed) {
                continue;
            }
            try {
                selectPlan(graph, stream, candidate.plan_index, op_name);
                execute(graph, iteration++);
                // build_plan_at_index() changes the graph's selected plan; do not switch it while a previously selected
                // plan may still run. The timed samples end with their stop event's synchronize instead.
                Stream warmup_stream = stream;
                warmup_stream.synchronize();
            } catch (const std::exception& e) {
                markCudnnFrontendContestCandidateFailed(candidate, stream, std::string("warmup execution failed: ") + e.what());
            }
        }
    }

    ContestTimer timer(stream.getGpuNum());
    for (CudnnFrontendContestCandidate* candidate : candidates) {
        if (candidate->failed) {
            continue;
        }
        try {
            selectPlan(graph, stream, candidate->plan_index, op_name);
            candidate->launches_per_sample = launchesPerSample(timeSample(graph, stream, execute, timer, iteration, 2));
        } catch (const std::exception& e) {
            markCudnnFrontendContestCandidateFailed(*candidate, stream, std::string("calibration execution failed: ") + e.what());
        }
    }

    for (int round = 0; round < kCudnnFrontendContestTimedRounds; ++round) {
        for (size_t offset = 0; offset < candidates.size(); ++offset) {
            CudnnFrontendContestCandidate& candidate = *candidates[(offset + static_cast<size_t>(round)) % candidates.size()];
            if (candidate.failed) {
                continue;
            }
            try {
                selectPlan(graph, stream, candidate.plan_index, op_name);
                const float milliseconds = timeSample(graph, stream, execute, timer, iteration, candidate.launches_per_sample);
                if (std::isfinite(milliseconds)) {
                    candidate.samples_ms.push_back(milliseconds);
                } else {
                    markCudnnFrontendContestCandidateFailed(candidate, stream, "timing produced a non-finite latency");
                }
            } catch (const std::exception& e) {
                markCudnnFrontendContestCandidateFailed(candidate, stream, std::string("timed execution failed: ") + e.what());
            }
        }
    }

    for (CudnnFrontendContestCandidate* candidate : candidates) {
        if (!candidate->failed && !candidate->samples_ms.empty()) {
            candidate->score_ms = scoreSamples(candidate->samples_ms);
        }
    }

    Stream done_stream = stream;
    done_stream.synchronize();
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

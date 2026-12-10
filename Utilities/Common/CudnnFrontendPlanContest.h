#pragma once

#include "DeepLearning/Implementation/Tensor/TensorPlacement.h"
#include "Utilities/Common/Stream.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cudnn_frontend {
namespace graph {
class Graph;
}
}  // namespace cudnn_frontend

namespace ThorImplementation {

/**
 * Thor's timed contest between the execution plans of one cuDNN Frontend graph. The cuDNN convolutions
 * (StampedEquation.cpp) and cuDNN attention (CudnnAttention.cpp) choose their plans with it; it replaces cuDNN
 * Frontend's own Graph::autotune, which times one execution per sample between new events (so small operations
 * measure the host), stops after a sample that is not 5% faster than the best so far (often two samples), scores the
 * minimum, times each plan in one block on warm operands, and ignores failed executions while timing.
 *
 * The contest, as in the cuBLASLt contest (CublasMatrixMultiply.cpp, runGemmContestRounds):
 * - A warm-up round: every candidate once, each execution followed by a synchronize; its queueing time is kept.
 * - A screening round: one warm execution of each candidate, timed as a sample is (below) with the hold sized by its
 *   warm-up queueing, and not retaken. A candidate slower than kCudnnFrontendContestScreenRatio times the fastest
 *   there, plus kCudnnFrontendContestScreenSlackMicroseconds, cannot win the timed rounds: it is screened out, with
 *   that sample as its score (so a caller that walks the ranking still reaches it) and no further executions. On
 *   grouped and depthwise convolutions the slowest plans run 3x to 600x the fastest's time and queue for up to 84 ms
 *   an execution, and timing them in every round made stamps take up to 30 s (Convolution1d Close log 8).
 * - One untimed two-execution sample per candidate left sets its executions per sample: about
 *   kCudnnFrontendContestSampleTargetMicroseconds of GPU time, 1 to kCudnnFrontendContestMaxLaunchesPerSample.
 * - Ten timed rounds in rotated order. A sample is one event pair around that many back-to-back executions; its time
 *   is the pair's time over the executions. Before them a hold kernel (TimingContestHold.h) keeps the GPU busy while
 *   the host queues them, so the GPU runs them back to back; the hold is 1.5x the host's queueing time per execution in
 *   the previous sample, times the executions, plus 20 us (20 us to 20 ms). A sample whose queueing outlasted its hold
 *   is taken once more. Every sample ends with a synchronize: the graph has one selected plan at a time.
 * - The score is the mean of the samples without the fastest and the slowest (with five or more).
 * - Each sample also times the host's queueing of its executions (a steady clock around the launches). A candidate's
 *   host_us is the median over its samples of that time per execution: what the plan costs the CPU each run. Some
 *   plans queue work per group, so their host time is many times another's at the same GPU time. The contest does
 *   not score it: a convolution whose plan queues for 20 us or more replays it as a CUDA graph (ConvolutionStage.h),
 *   one launch. The convolution diagnostics print it.
 * - Scores within kCudnnFrontendContestTieTolerance are a tie, broken by cuDNN's heuristic rank (the plan index).
 * - A candidate whose execution throws at any point is out of the contest.
 * - A lone candidate (one not already failed) is not timed in rounds: one execution checks that it runs, and one
 *   two-execution sample is its score (on one operand slot, so warm).
 * - Callers skip a plan whose configuration repeats an earlier one before building it
 *   (cudnnFrontendPlanConfigIdentityAtIndex, CudnnFrontendPlan.h).
 *
 * The caller's execute callback runs one execution of the graph's selected plan; its iteration argument counts every
 * execution of the contest, so a caller can rotate operands through slots (cudnnFrontendContestRotationSlots) and keep
 * them cold, as a stamped operation's operands are.
 */
// The warm-up round and the screening round.
inline constexpr int kCudnnFrontendContestWarmupRounds = 2;
inline constexpr double kCudnnFrontendContestScreenRatio = 2.0;
inline constexpr double kCudnnFrontendContestScreenSlackMicroseconds = 20.0;
inline constexpr int kCudnnFrontendContestTimedRounds = 10;
inline constexpr int kCudnnFrontendContestMaxRotationSlots = kCudnnFrontendContestWarmupRounds + kCudnnFrontendContestTimedRounds;
inline constexpr double kCudnnFrontendContestSampleTargetMicroseconds = 20.0;
inline constexpr uint32_t kCudnnFrontendContestMaxLaunchesPerSample = 8;
inline constexpr double kCudnnFrontendContestTieTolerance = 0.001;

struct CudnnFrontendContestCandidate {
    int64_t plan_index = -1;
    bool failed = false;
    float score_ms = std::numeric_limits<float>::infinity();
    std::string rejection_reason;
    std::vector<float> samples_ms;
    // Host microseconds to queue one execution: the median over the samples (non-finite until timed).
    double host_us = std::numeric_limits<double>::infinity();
    std::vector<double> host_samples_us;
    uint32_t launches_per_sample = 1;
    // Out of the contest after the screening round (not failed: score_ms holds its one sample).
    bool screened_out = false;
};

// One execution of the graph's currently selected plan. `iteration` counts the contest's executions.
using CudnnFrontendContestExecute = std::function<void(cudnn_frontend::graph::Graph& graph, int iteration)>;

// Times every candidate not already failed and sets its score_ms (or marks it failed). The candidates' plans must have
// been built on `graph` (build_plan_at_index).
void runCudnnFrontendPlanContest(cudnn_frontend::graph::Graph& graph,
                                 const Stream& stream,
                                 const std::vector<CudnnFrontendContestCandidate*>& candidates,
                                 const CudnnFrontendContestExecute& execute,
                                 const char* op_name);

// Takes a candidate out of the contest: failed, no score, the reason kept. Synchronizes the stream (ignoring an error
// it reports) so a failed plan's work is done before the next is selected.
void markCudnnFrontendContestCandidateFailed(CudnnFrontendContestCandidate& candidate, const Stream& stream, std::string reason);

// True when score a beats score b: faster beyond the tie tolerance, or tied and ranked earlier by cuDNN.
[[nodiscard]] bool cudnnFrontendContestScoreBeats(float a_ms, int64_t a_plan_index, float b_ms, int64_t b_plan_index);

// True when a screening sample of screen_ms cannot win against the fastest one (fastest_screen_ms).
[[nodiscard]] bool cudnnFrontendContestScreenedOut(float screen_ms, float fastest_screen_ms);

// The median of the host samples, or infinity when there are none.
[[nodiscard]] double medianCudnnFrontendContestHostMicroseconds(const std::vector<double>& samples_us);

// The index of the fastest candidate with a finite score (ties to the lower plan index), or nullopt.
[[nodiscard]] std::optional<size_t> fastestCudnnFrontendContestCandidate(const std::vector<CudnnFrontendContestCandidate*>& candidates);

// How many rotation slots of `rotating_slot_bytes` each the contest uses: enough for about 512 MiB of operands (so a
// slot is cold when it comes round again), at most kCudnnFrontendContestMaxRotationSlots, and within a quarter of the
// GPU's free memory after a 512 MiB reserve and the workspace. At least 1. A lone candidate gets 1: it is not timed in
// rounds, so there is nothing to rotate for.
[[nodiscard]] int cudnnFrontendContestRotationSlots(uint64_t rotating_slot_bytes,
                                                    const TensorPlacement& placement,
                                                    uint64_t workspace_bytes,
                                                    size_t candidate_count);

}  // namespace ThorImplementation

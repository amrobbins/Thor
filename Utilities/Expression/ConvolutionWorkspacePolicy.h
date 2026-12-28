#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ThorImplementation {

/**
 * How Thor's convolution contest weighs a plan's workspace against its speed.
 *
 * A stamped convolution leases its workspace from its stream's scratch buffer, so a large workspace is paid once per
 * stream, not once per layer. Speed therefore comes first. Two rules keep memory reasonable:
 *
 * - Affordability. The limit is an eighth of the GPU's free memory at selection, at least 256 MiB, rounded down to a
 *   power of two so that it changes only when free memory halves. A candidate over it wins only where it takes less
 *   than half the time of the best within it, and one over the ceiling, half of the free memory rounded down so, is
 *   not timed. Both are part of the selection cache key. THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB=N sets both to N MiB
 *   instead. (Through patch 2566 nothing over the limit was timed. A 3x3x3 of 64 channels to 32 at 128^3 in FP32 then
 *   had its filter's gradient in 17 ms while 16 GiB were free, and in 9.1 s on cuDNN's reference engine with less,
 *   for all its other plans take 1.5 GiB: plans/Thor_Convolution_Performance_Log275.)
 * - Near-ties. Among the candidates within 2% of the fastest, the one with the smallest workspace wins when it saves
 *   at least 32 MiB and at least a quarter of the fastest one's workspace. Otherwise the fastest wins.
 */

inline constexpr uint64_t kConvolutionWorkspaceLimitFloorBytes = 256ULL << 20;
inline constexpr uint64_t kConvolutionWorkspaceLimitFreeMemoryDivisor = 8;
inline constexpr uint64_t kConvolutionWorkspaceCeilingFreeMemoryDivisor = 2;
// What a workspace over the limit has to bring the time down to.
inline constexpr double kConvolutionWorkspaceOverLimitGain = 0.5;
inline constexpr double kConvolutionWorkspaceTieBand = 0.02;
inline constexpr uint64_t kConvolutionWorkspaceMinSavingBytes = 32ULL << 20;
// Scores within 0.1% are a tie, broken by cuDNN's heuristic rank (plan index): the contest's rule
// (CudnnFrontendPlanContest.h, kCudnnFrontendContestTieTolerance).

struct ConvolutionWorkspaceLimits {
    uint64_t limit_bytes = 0;
    uint64_t ceiling_bytes = 0;  // at least the limit
};
// For a GPU with free_bytes free, or the environment override.
[[nodiscard]] ConvolutionWorkspaceLimits convolutionWorkspaceLimits(uint64_t free_bytes);

struct ConvolutionContestScore {
    float score_ms;  // non-finite: not eligible
    uint64_t workspace_bytes;
    int64_t plan_index;
};

// The index of the contestant to try next under the rules above, or nullopt when none is eligible. The contestants are
// all within the ceiling, but for one that is alone.
[[nodiscard]] std::optional<size_t> chooseConvolutionContestant(const std::vector<ConvolutionContestScore>& contestants, uint64_t limit_bytes);

}  // namespace ThorImplementation

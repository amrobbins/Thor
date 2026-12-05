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
 * - Affordability. A candidate whose workspace exceeds the limit is not timed. The limit is an eighth of the GPU's
 *   free memory at selection, at least 256 MiB, rounded down to a power of two so that it changes only when free
 *   memory halves. The limit is part of the selection cache key. THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB=N sets it to
 *   N MiB instead.
 * - Near-ties. Among the candidates within 2% of the fastest, the one with the smallest workspace wins when it saves
 *   at least 32 MiB and at least a quarter of the fastest one's workspace. Otherwise the fastest wins.
 */

inline constexpr uint64_t kConvolutionWorkspaceLimitFloorBytes = 256ULL << 20;
inline constexpr uint64_t kConvolutionWorkspaceLimitFreeMemoryDivisor = 8;
inline constexpr double kConvolutionWorkspaceTieBand = 0.02;
inline constexpr uint64_t kConvolutionWorkspaceMinSavingBytes = 32ULL << 20;
// Scores within 0.1% are a tie, broken by cuDNN's heuristic rank (plan index): the contest's rule
// (CudnnFrontendPlanContest.h, kCudnnFrontendContestTieTolerance).

// The workspace limit for a GPU with free_bytes free, or the environment override.
[[nodiscard]] uint64_t convolutionWorkspaceLimitBytes(uint64_t free_bytes);

struct ConvolutionContestScore {
    float score_ms;  // non-finite: not eligible
    uint64_t workspace_bytes;
    int64_t plan_index;
};

// The index of the contestant to try next under the rules above, or nullopt when none is eligible.
[[nodiscard]] std::optional<size_t> chooseConvolutionContestant(const std::vector<ConvolutionContestScore>& contestants);

}  // namespace ThorImplementation

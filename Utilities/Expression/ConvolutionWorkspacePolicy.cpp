#include "Utilities/Expression/ConvolutionWorkspacePolicy.h"

#include "Utilities/Common/CudnnFrontendPlanContest.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ThorImplementation {

namespace {

uint64_t floorPowerOfTwo(uint64_t value) {
    uint64_t power = 1;
    while (power <= value / 2) {
        power *= 2;
    }
    return power;
}

// True when a's score beats b's: the contest's tie rule (CudnnFrontendPlanContest.h).
bool fasterContestant(const ConvolutionContestScore& a, const ConvolutionContestScore& b) {
    return cudnnFrontendContestScoreBeats(a.score_ms, a.plan_index, b.score_ms, b.plan_index);
}

// The fastest of those that `among` takes, or a near-tie with a much smaller workspace.
template <typename Among>
std::optional<size_t> chooseAmong(const std::vector<ConvolutionContestScore>& contestants, const Among& among) {
    const auto takes = [&](const ConvolutionContestScore& contestant) { return std::isfinite(contestant.score_ms) && among(contestant); };
    std::optional<size_t> fastest;
    for (size_t i = 0; i < contestants.size(); ++i) {
        if (!takes(contestants[i])) {
            continue;
        }
        if (!fastest.has_value() || fasterContestant(contestants[i], contestants[fastest.value()])) {
            fastest = i;
        }
    }
    if (!fastest.has_value()) {
        return std::nullopt;
    }

    const ConvolutionContestScore& best = contestants[fastest.value()];
    const double band_ms = static_cast<double>(best.score_ms) * (1.0 + kConvolutionWorkspaceTieBand);
    std::optional<size_t> smallest;
    for (size_t i = 0; i < contestants.size(); ++i) {
        const ConvolutionContestScore& contestant = contestants[i];
        if (!takes(contestant) || static_cast<double>(contestant.score_ms) > band_ms) {
            continue;
        }
        if (!smallest.has_value() || contestant.workspace_bytes < contestants[smallest.value()].workspace_bytes ||
            (contestant.workspace_bytes == contestants[smallest.value()].workspace_bytes &&
             fasterContestant(contestant, contestants[smallest.value()]))) {
            smallest = i;
        }
    }

    const uint64_t smallest_bytes = contestants[smallest.value()].workspace_bytes;
    const bool saves_enough = best.workspace_bytes >= smallest_bytes + kConvolutionWorkspaceMinSavingBytes &&
                              smallest_bytes <= best.workspace_bytes - best.workspace_bytes / 4;
    return saves_enough ? smallest : fastest;
}

}  // namespace

ConvolutionWorkspaceLimits convolutionWorkspaceLimits(uint64_t free_bytes) {
    if (const char* value = std::getenv("THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB"); value != nullptr && value[0] != '\0') {
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(value, &end, 10);
        if (end == value || *end != '\0' || mib > (UINT64_MAX >> 20)) {
            throw std::runtime_error("THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB must be a non-negative integer number of MiB.");
        }
        return {static_cast<uint64_t>(mib) << 20, static_cast<uint64_t>(mib) << 20};
    }
    const uint64_t limit = floorPowerOfTwo(std::max(free_bytes / kConvolutionWorkspaceLimitFreeMemoryDivisor, kConvolutionWorkspaceLimitFloorBytes));
    return {limit, std::max(limit, floorPowerOfTwo(free_bytes / kConvolutionWorkspaceCeilingFreeMemoryDivisor))};
}

std::optional<size_t> chooseConvolutionContestant(const std::vector<ConvolutionContestScore>& contestants, uint64_t limit_bytes) {
    const std::optional<size_t> within = chooseAmong(contestants, [&](const ConvolutionContestScore& contestant) { return contestant.workspace_bytes <= limit_bytes; });
    const std::optional<size_t> over = chooseAmong(contestants, [&](const ConvolutionContestScore& contestant) { return contestant.workspace_bytes > limit_bytes; });
    if (!within.has_value() || !over.has_value()) {
        return within.has_value() ? within : over;
    }
    return static_cast<double>(contestants[*over].score_ms) < kConvolutionWorkspaceOverLimitGain * static_cast<double>(contestants[*within].score_ms) ? over : within;
}

}  // namespace ThorImplementation

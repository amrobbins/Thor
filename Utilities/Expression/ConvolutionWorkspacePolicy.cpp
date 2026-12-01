#include "Utilities/Expression/ConvolutionWorkspacePolicy.h"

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

// True when a's score beats b's: faster beyond the tie tolerance, or tied and ranked earlier by cuDNN.
bool fasterContestant(const ConvolutionContestScore& a, const ConvolutionContestScore& b) {
    const double tolerance = std::max(static_cast<double>(b.score_ms) * kConvolutionScoreTieTolerance, 1.0e-6);
    if (static_cast<double>(a.score_ms) + tolerance < static_cast<double>(b.score_ms)) {
        return true;
    }
    return std::fabs(static_cast<double>(a.score_ms) - static_cast<double>(b.score_ms)) <= tolerance &&
           a.plan_index < b.plan_index;
}

}  // namespace

uint64_t convolutionWorkspaceLimitBytes(uint64_t free_bytes) {
    if (const char* value = std::getenv("THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB"); value != nullptr && value[0] != '\0') {
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(value, &end, 10);
        if (end == value || *end != '\0' || mib > (UINT64_MAX >> 20)) {
            throw std::runtime_error("THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB must be a non-negative integer number of MiB.");
        }
        return static_cast<uint64_t>(mib) << 20;
    }
    const uint64_t share = free_bytes / kConvolutionWorkspaceLimitFreeMemoryDivisor;
    return floorPowerOfTwo(share > kConvolutionWorkspaceLimitFloorBytes ? share : kConvolutionWorkspaceLimitFloorBytes);
}

std::optional<size_t> chooseConvolutionContestant(const std::vector<ConvolutionContestScore>& contestants) {
    std::optional<size_t> fastest;
    for (size_t i = 0; i < contestants.size(); ++i) {
        if (!std::isfinite(contestants[i].score_ms)) {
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
        if (!std::isfinite(contestant.score_ms) || static_cast<double>(contestant.score_ms) > band_ms) {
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

}  // namespace ThorImplementation

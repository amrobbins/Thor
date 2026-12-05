#pragma once

#include "Utilities/Common/Stream.h"

#include <cstdint>

namespace ThorImplementation {

// Keeps the stream busy for about `microseconds` with a one-thread kernel, so the host can queue a batch of timed
// launches before the GPU reaches them. Used by the kernel contests (cuBLASLt GEMMs; cuDNN convolutions and attention,
// CudnnFrontendPlanContest.h). A small kernel runs faster than the host can launch it and record events around it;
// without the hold the GPU waits on the host, and each timed sample measures the host's launch cost (and any stall of
// the host thread) instead of the kernel.
void holdStreamForTimingContest(const Stream &stream, uint32_t microseconds);

}  // namespace ThorImplementation

#pragma once

// The end of a gated run (a gate kernel holds the inputs' streams while the host queues the batches): timed events on the
// streams its last batch ends on. Its finish is recorded on its first input's stream, which every processing stream joins
// first (StampedNetwork::sendPhysicalBatch), and an output's ready event on the output's download stream, where it has
// one. Recorded after the last batch is queued, each is the last thing on its stream.
//
// Not one event on another stream that waits for those: about half the time such an event was recorded some 150 us after
// the last batch's work had ended (RTX 5090, thor_loss_step_benchmark at 256 to 4096 rows; the work itself ran at the
// same speed; plans/Thor_Reducer_Fusion_Log7_2026-12-24.md, sections 8 to 10). Spread over 16 batches that showed as
// 8 us a batch.

#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>

namespace GatedBatchEnd {

// Timed events on the streams the last queued batch of the stamp ends on.
inline std::vector<Event> record(ThorImplementation::StampedNetwork& stamp) {
    std::vector<Event> ends;
    const std::vector<std::shared_ptr<ThorImplementation::NetworkInput>> inputs = stamp.getInputs();
    if (inputs.empty()) return ends;
    const int gpu = inputs.front()->getStream().getGpuNum();
    ends.emplace_back(gpu, /*enableTiming=*/true);
    ends.back().record(inputs.front()->getStream());
    for (const std::shared_ptr<ThorImplementation::NetworkOutput>& output : stamp.getOutputs()) {
        if (const std::optional<Stream> download = output->getIndependentOutputReadyEventStream(); download.has_value()) {
            ends.emplace_back(gpu, /*enableTiming=*/true);
            ends.back().record(download.value());
        }
    }
    return ends;
}

// Milliseconds from `start` to the last of `ends`, once all have been reached.
inline float elapsedToLast(Event& start, std::vector<Event>& ends) {
    float ms = 0.0f;
    for (Event& end : ends) ms = std::max(ms, end.synchronizeAndReportElapsedTimeInMilliseconds(start));
    return ms;
}

}  // namespace GatedBatchEnd

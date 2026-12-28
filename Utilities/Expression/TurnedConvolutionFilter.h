#pragma once

// A convolution's filter as the convolution the other way round reads it: from this one's output channels to its input
// channels, at stride 1. ConvolutionForms.h and ForwardAsBackwardDataFilter.h say what it is for.

#include "Utilities/Common/Stream.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ThorImplementation {

// The element of a filter [outputs, taps, group_inputs] (Thor's channels-last filter, `taps` the product of its taps) in
// groups of group_outputs outputs that is element e of the turned one, [group_inputs * groups, taps, group_outputs]: each
// group's input and output channels exchanged, and the taps, counted row-major, in the other order, so reversed on every
// axis.
template <typename Integer>
[[nodiscard]] __host__ __device__ inline Integer turnedFilterSource(Integer e, Integer group_outputs, Integer taps, Integer group_inputs) {
    const Integer row = e / group_outputs, k = e % group_outputs;
    const Integer input = row / taps, tap = taps - 1 - row % taps;
    const Integer group = input / group_inputs, c = input % group_inputs;
    return ((group * group_outputs + k) * taps + tap) * group_inputs + c;
}

// The turn of a filter [outputs, taps, group_inputs] of `groups` groups.
struct FilterTurn {
    uint64_t outputs = 0, taps = 0, group_inputs = 0, groups = 1;

    [[nodiscard]] uint64_t elements() const { return outputs * taps * group_inputs; }
    // The turn that gives the filter back from the turned one.
    [[nodiscard]] FilterTurn back() const { return {group_inputs * groups, taps, outputs / groups, groups}; }

    bool operator==(const FilterTurn&) const = default;
};

// Queues the turn on `stream`: turned[e] = filter[turnedFilterSource(e, ...)]. Elements of two bytes (FP16, BF16) or four
// (FP32), fewer than 2^32 of them, on the stream's GPU; the two do not overlap. Throws std::invalid_argument otherwise.
void launchFilterTurn(const FilterTurn& turn, const void* filter, void* turned, uint32_t element_bytes, const Stream& stream);

}  // namespace ThorImplementation

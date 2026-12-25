#pragma once

// A convolution's forward as another convolution's backward-data pass: the filter that makes it one.
//
// At stride 1, with as many zeros behind an axis as before it (dilation * (taps of the axis - 1) / 2 each), a
// convolution's forward is the backward-data pass of the convolution the other way round: x where that pass reads dY,
// y where it writes dX, and the filter below. cuDNN's backward-data engines are not its forward engines, and for some
// grouped rank 3 convolutions only the first are fast (a 3-d ResNeXt's third stage: 6 us against the forward's 47;
// plans/Thor_Convolution_Performance_Log237, Log238). Convolution3d times the two for an inference layer
// (ConvNdLayerContest.h); benchmarks/ConvolutionProductionBenchmark.cpp --forward-as-dgrad measures them by themselves.

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ThorImplementation {

// The filter w': for a filter [K, taps..., C / groups]
// (`outputs` K, `taps` the product of its taps, `group_inputs` C / groups) of `groups` groups, the filter
// [C, taps..., K / groups] of the convolution the other way round,
//   w'[g * group_inputs + c][taps - 1 - t][k] = w[g * (K / groups) + k][t][c],
// the taps counted row-major, so reversed on every axis. Then, at stride 1 with pre_padding == post_padding ==
// dilation * (taps of the axis - 1) / 2 on every axis,
//   forward(x, w) == backward_data(dY = x, w')   (x [N, spatial..., C] read as a dY of C channels; y as a dX of K).
template <typename T>
[[nodiscard]] std::vector<T> forwardAsBackwardDataFilter(const std::vector<T>& filter,
                                                         uint64_t outputs,
                                                         uint64_t taps,
                                                         uint64_t group_inputs,
                                                         uint64_t groups) {
    if (groups == 0 || outputs % groups != 0 || filter.size() != outputs * taps * group_inputs) {
        throw std::invalid_argument("forwardAsBackwardDataFilter: the filter is not [outputs, taps, group_inputs] in these groups.");
    }
    const uint64_t group_outputs = outputs / groups;
    std::vector<T> transposed(filter.size());
    for (uint64_t g = 0; g < groups; ++g)
        for (uint64_t k = 0; k < group_outputs; ++k)
            for (uint64_t t = 0; t < taps; ++t)
                for (uint64_t c = 0; c < group_inputs; ++c)
                    transposed[((g * group_inputs + c) * taps + (taps - 1 - t)) * group_outputs + k] =
                        filter[((g * group_outputs + k) * taps + t) * group_inputs + c];
    return transposed;
}

}  // namespace ThorImplementation

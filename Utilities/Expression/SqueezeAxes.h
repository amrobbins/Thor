#pragma once

#include <cstdint>
#include <vector>

namespace ThorImplementation {

std::vector<uint64_t> normalizeSqueezeAxesForInputDims(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& squeeze_axes);

// The axes to unsqueeze a squeeze's output by to get its input's dims back. When the squeeze removes every dim its
// output is [1], which already holds one of them, so one axis fewer comes back.
std::vector<uint64_t> normalizedSqueezeUnsqueezeAxes(const std::vector<uint64_t>& input_dims,
                                                     const std::vector<uint64_t>& squeeze_axes);

std::vector<uint64_t> normalizedReductionUnsqueezeAxes(const std::vector<uint64_t>& input_dims,
                                                       const std::vector<uint64_t>& reduction_axes,
                                                       const std::vector<uint64_t>& squeeze_axes);

std::vector<uint64_t> normalizeUnsqueezeAxesForInputDims(const std::vector<uint64_t>& input_dims,
                                                         const std::vector<uint64_t>& unsqueeze_axes);

}  // namespace ThorImplementation

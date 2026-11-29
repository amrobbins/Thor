#pragma once

#include "Utilities/Common/Stream.h"

#include <cstdint>

namespace ThorImplementation {

void launchAccumulateBatchNormGradientFp32(float* dest_d, const float* addend_d, uint64_t num_channels, Stream stream);

}  // namespace ThorImplementation

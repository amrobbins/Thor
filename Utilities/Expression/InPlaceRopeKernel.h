#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

void runGroupedInPlaceRotaryPositionEmbedding(std::vector<Tensor>& tensors,
                                              const std::vector<RotaryPositionEmbeddingOptions>& options,
                                              const Stream& stream);

}  // namespace ThorImplementation

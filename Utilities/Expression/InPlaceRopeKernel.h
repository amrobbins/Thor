#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// Rotates one or two dense BSHD tensors in place, all with the ROPE node attributes `rope` (as built, so with any
// derived attention_factor). turns_tables[i] is tensors[i]'s FP32 [rotary_dim / 2, 2] table of turns per position,
// {hi, lo} per pair (inPlaceRopeTurnsTable, with any scaling already resolved for the tensor's sequence length), on
// the tensor's GPU: the angles match the emitted RoPE's.
void runGroupedInPlaceRotaryPositionEmbedding(std::vector<Tensor>& tensors,
                                              const RopeAttributes& rope,
                                              const std::vector<Tensor>& turns_tables,
                                              const Stream& stream);

}  // namespace ThorImplementation

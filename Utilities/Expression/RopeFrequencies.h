#pragma once

// RoPE rotation frequencies, computed on the host in double / long double: the one source for both the emitted
// RoPE (CudaSourceEmitterNodes.cpp) and the in-place RoPE kernel (InPlaceRopeKernel.cu), so the two rotate by the
// same angles. Both evaluate the angle in turns (theta / 2pi) from a per-pair {hi, lo} float pair and reduce it
// exactly; see emitRopeSinCos.

#include <cstdint>
#include <utility>
#include <vector>

#include "Utilities/Expression/Expression.h"

namespace ThorImplementation {

// RoPE frequency of each rotation pair, in double, for the scaling kinds whose frequencies depend only on the
// attributes (all but DynamicNTK, which throws). Linear's 1/factor is folded in, so the position is never divided.
// LongRoPE takes the long factor list when long_rope_long_factors is set, else the short one.
[[nodiscard]] std::vector<double> ropeStaticFrequencies(const RopeAttributes& rope, uint64_t rotary_dim, bool long_rope_long_factors);

// Turns per position (freq / 2pi) of each pair as {hi, lo}: hi the float nearest to freq / 2pi, lo the float
// nearest to the remainder, ~48 bits together.
[[nodiscard]] std::vector<std::pair<float, float>> ropeTurnsPerPosition(const RopeAttributes& rope,
                                                                        uint64_t rotary_dim,
                                                                        bool long_rope_long_factors);

// DynamicNTK with a known sequence length: its scaled base is a constant, so the rotation equals an unscaled one
// (scaling_kind None) with base' = base * ratio^(R/(R-2)), ratio = factor * L / orig - (factor - 1), where
// L = max(sequence_length + max(0, position_offset), 1); the base is left alone when L <= orig. The base is
// computed in long double.
[[nodiscard]] RopeAttributes ropeWithDynamicNtkResolved(const RopeAttributes& rope, uint64_t rotary_dim, uint64_t sequence_length);

}  // namespace ThorImplementation

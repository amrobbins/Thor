#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"

// Thor's stochastic-rounding setting: per storage dtype, whether stores that accumulate (optimizer weights and the
// optimizer state declared accumulating) round stochastically or to nearest. BF16, FP8 E4M3 and FP8 E5M2 default to
// stochastic, FP16 to nearest. Every other store rounds to nearest whatever the setting.
//
// Process-wide. It is read when a JIT kernel's signature is built (FusedEquation::buildSignature and the other
// signature builders), compiled into the kernel (Rounding.h's to*Stochastic functions) and kept in the signature, so in
// every JIT cache key: a change affects kernels compiled afterwards, and a kernel keeps the rounding it was compiled
// with.
namespace thor::rounding {

// dtype: BF16, FP16, FP8_E4M3 or FP8_E5M2 (anything else throws std::invalid_argument).
void setStochasticRounding(ThorImplementation::DataType dtype, bool stochastic);
[[nodiscard]] bool usesStochasticRounding(ThorImplementation::DataType dtype);

// The whole setting as Rounding.h's kStochasticRounding* bits.
[[nodiscard]] unsigned int stochasticRoundingSetting();

// Back to the defaults (kStochasticRoundingDefault).
void resetStochasticRounding();

}  // namespace thor::rounding

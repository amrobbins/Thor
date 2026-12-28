#pragma once

#include "Utilities/Expression/Expression.h"

// Binary cross entropy with logits as expressions, for the losses built on it (BinaryCrossEntropy, BinaryFocalLoss). Defined in
// BinaryCrossEntropy.cpp. Each takes the logits x and the labels y as FP32 inputs and computes exp(-|x|) itself; a loss that
// uses several of them computes it once, as the compiler keeps one of equal subexpressions.

namespace Thor::BinaryCrossEntropyMath {

// log1p(t) for t in [0, 1], here exp(-|x|): t times a polynomial of degree 9, fitted to the relative error of the product. At
// most 1.6 ulp in FP32 with the FMAs the kernels contract its products and sums into (log1pf's is 1), in 10 FMAs where log1pf
// takes some 24 instructions.
[[nodiscard]] ThorImplementation::Expression log1pOnUnitInterval(const ThorImplementation::Expression& t);

// max(x, 0) - x * y + log1p(exp(-|x|)): numerically stable for every x.
[[nodiscard]] ThorImplementation::Expression withLogits(const ThorImplementation::Expression& logits,
                                                        const ThorImplementation::Expression& labels);

// Its derivative in x, sigmoid(x) - y, from the same exp(-|x|), t: 1 / (1 + t) where x >= 0, t / (1 + t) where not.
[[nodiscard]] ThorImplementation::Expression gradientWithLogits(const ThorImplementation::Expression& logits,
                                                                const ThorImplementation::Expression& labels);

}  // namespace Thor::BinaryCrossEntropyMath

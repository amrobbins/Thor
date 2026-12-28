#pragma once

// What an upsampling is, from its definition and in double precision, for the tests of the kernels
// (UpsamplingKernelsTest.cpp) and of the expression (test/Utilities/Expression/UpsamplingExpressionTest.cpp).

#include "Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ThorImplementation::UpsamplingReference {

// The input position an output position repeats, from the definition and without a division: the i whose share of
// the output, [i * output / input, (i + 1) * output / input), holds it.
inline uint64_t sourceByDefinition(uint64_t outputPosition, uint64_t input, uint64_t output) {
    uint64_t i = 0;
    while ((i + 1) * output <= outputPosition * input)
        ++i;
    return i;
}

// A linear upsampling's taps along an axis, from the definition in doubles: the coordinate, the two positions around
// it and how near the upper one is.
struct Taps {
    uint64_t lower, upper;
    double upperWeight;
};
inline Taps tapsByDefinition(uint64_t outputPosition, uint64_t input, uint64_t output, bool alignCorners) {
    const double o = static_cast<double>(outputPosition), in = static_cast<double>(input), out = static_cast<double>(output);
    const double coordinate = alignCorners ? (output > 1 ? o * (in - 1.0) / (out - 1.0) : 0.0) : std::max(0.0, (o + 0.5) * in / out - 0.5);
    const uint64_t lower = std::min<uint64_t>(static_cast<uint64_t>(std::floor(coordinate)), input - 1);
    return {lower, lower + 1 < input ? lower + 1 : lower, coordinate - static_cast<double>(lower)};
}

// What the passes are, in double precision: y, and dx of dy; and beside each element the sizes of the values it was
// summed from (a linear upsampling's weights are floats, right to about 1e-7 of 1, so a term is right to that of
// the value it weighs). The tensors are [N, spatial..., C], a lower rank's axes placed last.
struct Reference {
    std::vector<double> y, dx, ySizes, dxSizes;
};

inline Reference referenceOf(const UpsamplingShape& shape, const std::vector<float>& x, const std::vector<float>& dy) {
    std::array<uint64_t, 3> in = {1, 1, 1}, out = {1, 1, 1};
    for (uint32_t a = 0; a < shape.rank; ++a) {
        in[3 - shape.rank + a] = shape.input[a];
        out[3 - shape.rank + a] = shape.output[a];
    }
    Reference reference;
    reference.y.assign(dy.size(), 0.0);
    reference.ySizes.assign(dy.size(), 0.0);
    reference.dx.assign(x.size(), 0.0);
    reference.dxSizes.assign(x.size(), 0.0);
    const uint64_t channels = shape.channels;
    const bool linear = shape.kind == UpsamplingKind::Linear;
    for (uint64_t n = 0; n < shape.batch; ++n) {
        for (uint64_t o0 = 0; o0 < out[0]; ++o0) {
            for (uint64_t o1 = 0; o1 < out[1]; ++o1) {
                for (uint64_t o2 = 0; o2 < out[2]; ++o2) {
                    const std::array<uint64_t, 3> o = {o0, o1, o2};
                    std::array<Taps, 3> taps;
                    for (uint32_t a = 0; a < 3; ++a) {
                        // Nearest is the one position, at weight 1.
                        const uint64_t nearest = sourceByDefinition(o[a], in[a], out[a]);
                        taps[a] = linear ? tapsByDefinition(o[a], in[a], out[a], shape.align_corners) : Taps{nearest, nearest, 0.0};
                    }
                    for (uint32_t corner = 0; corner < 8; ++corner) {
                        double weight = 1.0;
                        std::array<uint64_t, 3> at;
                        for (uint32_t a = 0; a < 3; ++a) {
                            const bool upper = ((corner >> (2 - a)) & 1u) != 0;
                            weight *= upper ? taps[a].upperWeight : 1.0 - taps[a].upperWeight;
                            at[a] = upper ? taps[a].upper : taps[a].lower;
                        }
                        if (weight == 0.0) continue;
                        for (uint64_t c = 0; c < channels; ++c) {
                            const uint64_t to = (((n * out[0] + o0) * out[1] + o1) * out[2] + o2) * channels + c;
                            const uint64_t from = (((n * in[0] + at[0]) * in[1] + at[1]) * in[2] + at[2]) * channels + c;
                            reference.y[to] += weight * x[from];
                            reference.ySizes[to] += std::fabs(x[from]);
                            reference.dx[from] += weight * dy[to];
                            reference.dxSizes[from] += std::fabs(dy[to]);
                        }
                    }
                }
            }
        }
    }
    return reference;
}

}  // namespace ThorImplementation::UpsamplingReference

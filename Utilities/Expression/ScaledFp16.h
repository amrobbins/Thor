#pragma once

// The filter gradient of an FP16 convolution, written in FP32: scaled FP16.
//
// It is a sum over the batch and every position, and cuDNN writes it in FP16 (cuDNN 9.29 writes no FP32 filter gradient of FP16
// operands: plans/Thor_Convolution_Performance_Log289): past 65504 it is infinite, under 2^-14 it loses bits and under 2^-25 it is 0.
// So x and dY are given to cuDNN each channel times a power of two, and the gradient is times the powers back in FP32: it has
// FP16's 10 bits of mantissa at any size, where BF16's has 7.
//
// The power is of a channel's norm, the root of the sum of its squares over all rows:
//
//   |dW[k, tap, c]| = |sum of x[., c] * dY[., k]| <= norm(x's channel c) * norm(dY's channel k)
//
// so with both norms under 2^7 no sum of finite values passes FP16's largest, whatever the values.
//
// What it does to a value: the power itself loses nothing. One under 2^-14 after it (2^-21 of its channel's norm) has fewer
// bits than 10, one under 2^-25 is 0: beside the rounding of the channel's others that is nothing. A channel with a value that is
// not finite keeps its values as they are, and it reaches the gradient.
//
// The forward and the input gradient of an FP16 convolution are not scaled: what they write is stored in FP16, the sums are
// taken in FP32 and rounded to that once, and scaling could only round them a second time.

#include "Utilities/Common/Stream.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace ThorImplementation {

// The channels' norms are under 2 to this.
inline constexpr int32_t kScaledNormExponent = 7;

// The power of two that puts a channel's norm under 2^kScaledNormExponent, by the sum of its squares. 0, so the values as they are, where
// the sum is not finite or there is none (all zeros): FP16's least value has a square of 2^-48, its largest one under 2^32.
[[nodiscard]] __host__ __device__ inline int32_t scaledFp16Exponent(float sum_of_squares) {
    constexpr float kLargest = 3.40282347e+38F;
    if (!(sum_of_squares > 0.0F && sum_of_squares <= kLargest)) return 0;
    uint32_t bits = 0;
    memcpy(&bits, &sum_of_squares, sizeof(bits));
    const int32_t above = static_cast<int32_t>(bits >> 23) - 126;  // sum < 2^above
    return kScaledNormExponent - ((above + 1) >> 1);                // sqrt(sum) < 2^ceil(above / 2)
}

// An operand [rows, channels], scaled: the plan's values, and behind them the channels' exponents and the sums they are made from.
struct ScaledOperand {
    uint64_t rows = 0;
    uint32_t channels = 0;

    [[nodiscard]] uint64_t elements() const { return rows * channels; }
    [[nodiscard]] uint64_t exponentsAt() const;  // bytes from the plan's values
    [[nodiscard]] uint64_t bytes() const;
};

// Queues the operand's making on the stream: three launches, no synchronization. `values`: FP16, on the stream's GPU; `plan`: the
// operand's bytes(), at a multiple of 256. Throws std::invalid_argument for an empty operand or an address that is not aligned.
void launchScaledOperand(const ScaledOperand& operand, const void* values, void* plan, const Stream& stream);

// The filter gradient [outputs, taps, group_inputs] of `groups` groups, from what the plan wrote of the scaled operands.
struct UnscaledFilter {
    uint64_t outputs = 0, taps = 0, group_inputs = 0, groups = 1;
    bool turned = false;  // the plan's is of the convolution turned round: [inputs, taps, a group's outputs] (TurnedConvolutionFilter.h)

    [[nodiscard]] uint64_t elements() const { return outputs * taps * group_inputs; }
};

// Queues it: filter[e] = the plan's value of e (FP16), without the powers of its input and its output channel. filter: FP32, fewer than
// 2^32 elements. The exponents: a ScaledOperand's of x and of dY, at exponentsAt().
void launchUnscaledFilter(const UnscaledFilter& unscaled, const void* plan, const int32_t* input_exponents, const int32_t* output_exponents, void* filter,
                          const Stream& stream);

}  // namespace ThorImplementation

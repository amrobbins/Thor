#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ThorImplementation {

// Canonical resolved spatial metadata for a dense 1D convolution. This is
// intentionally geometry-only: semantic padding modes are resolved before the
// physical expression is built, just as modern Conv2D resolves SAME/VALID to
// concrete pre/post padding before lowering.
struct ConvolutionSpatial3d;

struct ConvolutionSpatial1d {
    int32_t stride = 1;
    int32_t dilation = 1;
    int32_t pre_padding = 0;   // left
    int32_t post_padding = 0;  // right

    bool operator==(const ConvolutionSpatial1d& other) const = default;

    // The same convolution as rank 3 geometry: the width, the depth and height entries at their defaults.
    [[nodiscard]] ConvolutionSpatial3d asRank3() const;

    static ConvolutionSpatial1d valid(int32_t stride = 1, int32_t dilation = 1) {
        validateBase(stride, dilation);
        return {.stride = stride, .dilation = dilation};
    }

    static ConvolutionSpatial1d explicitPadding(int32_t left, int32_t right, int32_t stride = 1, int32_t dilation = 1) {
        validateBase(stride, dilation);
        if (left < 0 || right < 0) {
            throw std::invalid_argument("ConvolutionSpatial1d explicit padding must be non-negative.");
        }
        return {.stride = stride, .dilation = dilation, .pre_padding = left, .post_padding = right};
    }

    static ConvolutionSpatial1d causal(uint64_t kernel_width, int32_t stride = 1, int32_t dilation = 1) {
        validateBase(stride, dilation);
        validateExtent(kernel_width, "kernel_width");
        const uint64_t left = checkedEffectiveKernelMinusOne(kernel_width, dilation);
        return {.stride = stride, .dilation = dilation, .pre_padding = checkedPadding(left), .post_padding = 0};
    }

    static ConvolutionSpatial1d sameUpper(uint64_t input_width,
                                          uint64_t kernel_width,
                                          int32_t stride = 1,
                                          int32_t dilation = 1) {
        validateBase(stride, dilation);
        validateExtent(input_width, "input_width");
        validateExtent(kernel_width, "kernel_width");

        const uint64_t s = static_cast<uint64_t>(stride);
        const uint64_t output_width = (input_width - 1) / s + 1;
        const uint64_t effective_kernel_minus_one = checkedEffectiveKernelMinusOne(kernel_width, dilation);
        if (effective_kernel_minus_one == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("ConvolutionSpatial1d effective kernel size overflows uint64_t.");
        const uint64_t effective_kernel = effective_kernel_minus_one + 1;
        const uint64_t output_span = output_width - 1;
        if (output_span != 0 && s > (std::numeric_limits<uint64_t>::max() - effective_kernel) / output_span)
            throw std::overflow_error("ConvolutionSpatial1d SAME_UPPER extent calculation overflows uint64_t.");
        const uint64_t required = output_span * s + effective_kernel;
        const uint64_t total_padding = required > input_width ? required - input_width : 0;
        const uint64_t left = total_padding / 2;
        const uint64_t right = total_padding - left;
        return {.stride = stride,
                .dilation = dilation,
                .pre_padding = checkedPadding(left),
                .post_padding = checkedPadding(right)};
    }

    // Output width over an input of input_width with a kernel of kernel_width taps. Throws when the dilated kernel is
    // wider than the padded input.
    [[nodiscard]] uint64_t outputWidth(uint64_t input_width, uint64_t kernel_width) const {
        validateBase(stride, dilation);
        validateExtent(input_width, "input_width");
        validateExtent(kernel_width, "kernel_width");
        if (pre_padding < 0 || post_padding < 0)
            throw std::invalid_argument("ConvolutionSpatial1d padding must be non-negative.");
        const uint64_t effective_kernel_minus_one = checkedEffectiveKernelMinusOne(kernel_width, dilation);
        const uint64_t padding = static_cast<uint64_t>(pre_padding) + static_cast<uint64_t>(post_padding);
        if (input_width > std::numeric_limits<uint64_t>::max() - padding)
            throw std::overflow_error("ConvolutionSpatial1d padded input width overflows uint64_t.");
        const uint64_t padded_input = input_width + padding;
        if (effective_kernel_minus_one >= padded_input) {
            throw std::invalid_argument("Convolution effective filter width " + std::to_string(effective_kernel_minus_one + 1) +
                                        " is larger than the padded input width " + std::to_string(padded_input) + ".");
        }
        return 1 + (padded_input - effective_kernel_minus_one - 1) / static_cast<uint64_t>(stride);
    }

   private:
    static void validateBase(int32_t stride, int32_t dilation) {
        if (stride <= 0)
            throw std::invalid_argument("ConvolutionSpatial1d stride must be positive.");
        if (dilation <= 0)
            throw std::invalid_argument("ConvolutionSpatial1d dilation must be positive.");
    }

    static void validateExtent(uint64_t value, const char* name) {
        if (value == 0)
            throw std::invalid_argument(std::string("ConvolutionSpatial1d ") + name + " must be positive.");
    }

    static uint64_t checkedEffectiveKernelMinusOne(uint64_t kernel_width, int32_t dilation) {
        const uint64_t km1 = kernel_width - 1;
        const uint64_t d = static_cast<uint64_t>(dilation);
        if (km1 != 0 && d > std::numeric_limits<uint64_t>::max() / km1)
            throw std::overflow_error("ConvolutionSpatial1d effective kernel size overflows uint64_t.");
        return d * km1;
    }

    static int32_t checkedPadding(uint64_t padding) {
        if (padding > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            throw std::overflow_error("ConvolutionSpatial1d padding exceeds int32_t range.");
        return static_cast<int32_t>(padding);
    }
};

// Canonical spatial metadata for a 3D convolution. The physical expression
// surface accepts the full descriptor; the high-level Convolution3d layer may
// resolve a narrower semantic padding API into these concrete values.
struct ConvolutionSpatial3d {
    int32_t stride_d = 1;
    int32_t stride_h = 1;
    int32_t stride_w = 1;
    int32_t dilation_d = 1;
    int32_t dilation_h = 1;
    int32_t dilation_w = 1;
    int32_t pre_padding_d = 0;
    int32_t post_padding_d = 0;
    int32_t pre_padding_h = 0;
    int32_t post_padding_h = 0;
    int32_t pre_padding_w = 0;
    int32_t post_padding_w = 0;

    bool operator==(const ConvolutionSpatial3d& other) const = default;
};

inline ConvolutionSpatial3d ConvolutionSpatial1d::asRank3() const {
    ConvolutionSpatial3d lifted{};
    lifted.stride_w = stride;
    lifted.dilation_w = dilation;
    lifted.pre_padding_w = pre_padding;
    lifted.post_padding_w = post_padding;
    return lifted;
}

// Canonical spatial metadata for a 2D convolution. Padding is represented
// explicitly as independent pre/post values in each spatial dimension.
struct ConvolutionSpatial2d {
    int32_t stride_h = 1;
    int32_t stride_w = 1;
    int32_t dilation_h = 1;
    int32_t dilation_w = 1;
    int32_t pre_padding_h = 0;
    int32_t post_padding_h = 0;
    int32_t pre_padding_w = 0;
    int32_t post_padding_w = 0;

    bool operator==(const ConvolutionSpatial2d& other) const = default;

    // The same convolution as rank 3 geometry: height and width, the depth entries at their defaults.
    [[nodiscard]] ConvolutionSpatial3d asRank3() const {
        ConvolutionSpatial3d lifted{};
        lifted.stride_h = stride_h;
        lifted.stride_w = stride_w;
        lifted.dilation_h = dilation_h;
        lifted.dilation_w = dilation_w;
        lifted.pre_padding_h = pre_padding_h;
        lifted.post_padding_h = post_padding_h;
        lifted.pre_padding_w = pre_padding_w;
        lifted.post_padding_w = post_padding_w;
        return lifted;
    }
};

}  // namespace ThorImplementation

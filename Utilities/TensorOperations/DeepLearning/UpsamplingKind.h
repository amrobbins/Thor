#pragma once

namespace ThorImplementation {

// How an upsampling makes its outputs (UpsamplingKernels.h, Expression::upsample): each a repeat of one input position,
// or between the two around it along each axis (bilinear over two axes, trilinear over three).
enum class UpsamplingKind { Nearest, Linear };

}  // namespace ThorImplementation

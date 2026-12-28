#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/StitchedKernels.h"
#include "Utilities/TensorOperations/DeepLearning/UpsamplingKind.h"

#include <array>
#include <cstdint>
#include <string>

namespace ThorImplementation {

/**
 * Thor's upsampling kernels: nearest and linear upsampling of a channels-last tensor [N, spatial..., C] over one to
 * three spatial axes to any output size, forward and backward, in FP32, FP16 or BF16, each tensor of a launch in its
 * own of them. An output shorter than its input is taken too.
 *
 * Nearest: along an axis output position o repeats input position floor(o * input / output), in whole-number
 * arithmetic (PyTorch's `nearest` in exact arithmetic; ONNX Resize's asymmetric coordinates with floor). Input
 * positions an output skips have a gradient of 0.
 *
 * Linear (bilinear at two axes, trilinear at three): along an axis output position o is at input coordinate
 *   max(0, (o + 0.5) * input / output - 0.5)    half-pixel centres (PyTorch's align_corners=False; ONNX half_pixel)
 *   o * (input - 1) / (output - 1)              align_corners (0 where the output is 1 long)
 * and is the two input positions around it, weighted by how near each is; over several axes, that along each. The
 * coordinate is kept as a ratio of whole numbers, so which positions an output reads is exact.
 *
 * What a launch is (thor_upsampling_benchmark, RTX 5090, batch 16: plans/Thor_Convolution_Performance_Log262 to Log268):
 *
 *   nearest forward    one launch, a thread an output slot: 0.93 to 0.97 of what its bytes cost to move. Where every
 *                      axis's output is a whole multiple of its input the same values are an expression the tree
 *                      has, x.reshape(..).broadcastTo(..).reshape(..): one fused stage at this kernel's time (0.99 to
 *                      1.01 of it) which fuses with what reads it (an upsampling and the add after it are one
 *                      launch, 1.7 to 2.1 times as fast as two). Expression::upsample takes that form there
 *                      (Utilities/Expression/GeneralFormLowering.h); this kernel is for the other sizes.
 *   nearest backward   one launch, a thread an input slot: the sum of dy over the outputs that repeat it, at 1.02 to
 *                      1.06 of what its bytes cost to move. At whole factors the same sum is the broadcast's
 *                      gradient, on Thor's reducer: one pass over the separated axes, at this kernel's time (0.98 to
 *                      1.02 of it over 13 shapes in BF16 and FP32), so Expression::upsample's backward is that there.
 *   linear forward     one launch, a thread an output slot: it reads the 1 to 8 input slots around its coordinate, at
 *                      0.91 to 0.98 of what its bytes cost to move (the nearest forward's 0.90 to 0.98).
 *   linear backward    one launch, a thread an input slot: it gathers the dy of the outputs between the position
 *                      before and the position after along each axis, each by its weight. FP32: 0.95 to 1.05 of what
 *                      its bytes cost to move. BF16: 0.94 to 1.05 on the larger maps and one axis, 0.72 to 0.85 where
 *                      a thread reads most (4x, three axes), the map is small or the channels are few (64).
 *
 * A launch of a few microseconds is short of these whatever the kernel (13x13x256 to 25x25 at batch 16: the nearest
 * backward at 0.67 in BF16, at 1.00 at batch 64).
 *
 * They are JIT kernels: UpsamplingKernels.cuh is their text, taken as Utilities/Expression/AnnotatedKernels.h says. A
 * network fuses them with their neighbours (NetworkKernelFusion): each with what reads its output, element by element (an
 * upsampling to its lateral's size and the add after it are one launch), and the nearest backward also with what makes its
 * dy. thor_upsampling_benchmark's last table has what that gives.
 */

struct UpsamplingShape {
    UpsamplingKind kind = UpsamplingKind::Nearest;
    // Linear only: output position 0 is at input position 0 and the last at the last. Else half-pixel centres.
    bool align_corners = false;
    // The forward's x and y; the backward's dy and dx.
    DataType x_dtype = DataType::FP32, y_dtype = DataType::FP32, dy_dtype = DataType::FP32, dx_dtype = DataType::FP32;
    uint64_t batch = 0, channels = 0;
    uint32_t rank = 2;  // spatial axes, 1 to 3: the first `rank` entries of each array below, outermost axis first
    std::array<uint64_t, 3> input = {1, 1, 1}, output = {1, 1, 1};
    // The tensors are 16-byte aligned. Where the tensors of a launch are of one element size and a pixel's channels
    // are whole 16-byte packets, a thread then has a packet; else an element.
    bool aligned = true;

    // Every tensor of the one type.
    void setDTypes(DataType dtype) { x_dtype = y_dtype = dy_dtype = dx_dtype = dtype; }

    [[nodiscard]] bool operator==(const UpsamplingShape&) const = default;
};

// The input position that output position `output_position` repeats along an axis: floor(o * input / output).
[[nodiscard]] uint64_t upsamplingNearestSource(uint64_t output_position, uint64_t input_extent, uint64_t output_extent);

// A linear upsampling's taps along an axis: the two input positions output position `output_position` is between
// (`upper` is `lower` + 1, or `lower` at the last position) and the weight of the upper one, in [0, 1).
struct UpsamplingLinearTaps {
    uint64_t lower = 0, upper = 0;
    double upper_weight = 0.0;
};
[[nodiscard]] UpsamplingLinearTaps upsamplingLinearTaps(uint64_t output_position, uint64_t input_extent, uint64_t output_extent, bool align_corners);

// True where the kernels take the shape: FP32, FP16 or BF16 types; 1 to 3 spatial axes, every extent at least 1; fewer
// than 2^31 elements in each tensor; for a linear upsampling every extent less than 2^30; align_corners only with
// a linear one.
[[nodiscard]] bool upsamplingKernelsCover(const UpsamplingShape& shape);

// True where the shape is a nearest upsampling and every axis's output is a whole multiple of its input: the forward
// is then the broadcast form's.
[[nodiscard]] bool upsamplingIsByWholeFactors(const UpsamplingShape& shape);

// The elements of x (and dx) and of y (and dy).
[[nodiscard]] uint64_t upsamplingInputElements(const UpsamplingShape& shape);
[[nodiscard]] uint64_t upsamplingOutputElements(const UpsamplingShape& shape);

// y = x upsampled, all of it, of one shape on one GPU. A kernel compiles when it is constructed.
class UpsamplingForwardKernel {
   public:
    // Throws where upsamplingKernelsCover is false.
    UpsamplingForwardKernel(const UpsamplingShape& shape, int device_num);

    [[nodiscard]] const UpsamplingShape& shape() const noexcept { return shape_; }
    // The same kernel as the kernel stitcher takes it, from `x` to `y`. Values that a kernel after it reads are read as they
    // were made, in FP32.
    [[nodiscard]] static FusableKernel fusable(const UpsamplingShape& shape, const std::string& x, const std::string& y);

    // Queues the kernel. Tensors of at least the shape's elements, of its types and on its GPU; else it throws.
    void launch(const Tensor& x, const Tensor& y, Stream stream) const;

   private:
    UpsamplingShape shape_;
    int device_num_;
    uint32_t packet_elements_ = 1;  // a slot's elements: a 16-byte packet's, or 1
    DirectConv1dKernel kernel_;
};

// dx = the gradient of x from dy, all of it (zeros where no output repeats an input), of one shape on one GPU.
class UpsamplingBackwardKernel {
   public:
    // Throws where upsamplingKernelsCover is false.
    UpsamplingBackwardKernel(const UpsamplingShape& shape, int device_num);

    [[nodiscard]] const UpsamplingShape& shape() const noexcept { return shape_; }
    // The same kernel as the kernel stitcher takes it, from `dy` to `dx`.
    [[nodiscard]] static FusableKernel fusable(const UpsamplingShape& shape, const std::string& dy, const std::string& dx);

    // Queues the kernel.
    void launch(const Tensor& dy, const Tensor& dx, Stream stream) const;

   private:
    UpsamplingShape shape_;
    int device_num_;
    uint32_t packet_elements_ = 1;
    DirectConv1dKernel kernel_;
};

}  // namespace ThorImplementation

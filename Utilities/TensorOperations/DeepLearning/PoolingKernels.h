#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace ThorImplementation {

/**
 * Thor's pooling kernels: max and average pooling over one to three spatial axes, channels last, forward and backward,
 * in FP32, FP16 or BF16, each tensor of a launch in its own of them.
 *
 * The tensors are [N, spatial..., C]. A window's first input position along an axis is output * stride - padBefore;
 * positions outside the input are not part of it: a maximum is of the positions inside, and an average divides by how
 * many are inside (cuDNN's CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING). Of equal maxima the first in row order takes
 * the gradient, as cuDNN's does.
 *
 * What a launch is (thor_pooling_benchmark, RTX 5090, batch 32: plans/Thor_Convolution_Performance_Log254 to Log257):
 *
 *   windows that do not overlap     forward: one launch.  backward: one launch from x (a maximum's only) and dy, a
 *   (stride >= window on every      thread a stride cell. Both at what their bytes cost to move; cuDNN's backward
 *   axis)                           takes 6 to 14 times as long in BF16.
 *   average, overlapping            forward: one launch.  backward: one launch, each input gathers its windows' dy.
 *   maximum, overlapping            forward: one launch; in training it also writes where each maximum is, a byte an
 *                                   output element (four where a window has more than 255 positions).  backward: one
 *                                   launch gathering dy by those places, without x.
 *                                   The places cut a step's pooling by 19 to 33% against finding the maxima again.
 *
 * A window as long as its axis (a global pooling) is given a stride of its window: it then counts as not overlapping.
 * An average whose windows tile the input, or are the whole of it, is a mean: Expression::averagePool takes it to Thor's
 * reducer and its gradient to a broadcast (Utilities/Expression/GeneralFormLowering.h). These kernels do such a shape too.
 *
 * They are JIT kernels: PoolingKernels.cuh is their text, taken as Utilities/Expression/AnnotatedKernels.h says.
 */

enum class PoolingKind { Max, Average };

struct PoolingShape {
    PoolingKind kind = PoolingKind::Max;
    // The forward's x and y; the backward's x (read by a maximum whose windows do not overlap), dy and dx.
    DataType x_dtype = DataType::FP32, y_dtype = DataType::FP32, dy_dtype = DataType::FP32, dx_dtype = DataType::FP32;
    uint64_t batch = 0, channels = 0;
    uint32_t rank = 2;  // spatial axes, 1 to 3: the first `rank` entries of each array below, outermost axis first
    std::array<uint64_t, 3> input = {1, 1, 1}, output = {1, 1, 1};
    std::array<uint64_t, 3> window = {1, 1, 1}, stride = {1, 1, 1}, padBefore = {0, 0, 0};
    // The tensors are 16-byte aligned. Where the tensors of a launch are of one element size and a pixel's channels
    // are whole 16-byte packets, a thread then has a packet; else an element.
    bool aligned = true;

    // Every tensor of the one type.
    void setDTypes(DataType dtype) { x_dtype = y_dtype = dy_dtype = dx_dtype = dtype; }

    [[nodiscard]] bool operator==(const PoolingShape&) const = default;
};

// An axis's outputs: every window whose first position is inside the padded input and that fits in it. 0 where none does.
[[nodiscard]] uint64_t poolingOutputExtent(uint64_t input, uint64_t window, uint64_t stride, uint64_t padBefore, uint64_t padAfter);

// True where the kernels take the shape: FP32, FP16 or BF16 types; every extent, window and stride at least 1; a
// padding less than its window; every window with an input position in it; fewer than 2^31 elements in each tensor and
// positions in a window.
[[nodiscard]] bool poolingKernelsCover(const PoolingShape& shape);

// What a place is stored as for windows of this many positions: UINT8 up to 255, else UINT32.
[[nodiscard]] DataType poolingPlacesDType(uint64_t windowPositions);
[[nodiscard]] DataType poolingPlacesDType(const PoolingShape& shape);

// No two windows share an input position: a stride at least its window on every axis. Where poolingKernelsCover is
// false: false.
[[nodiscard]] bool poolingWindowsAreApart(const PoolingShape& shape);

// A maximum whose windows share input positions: a training forward writes each maximum's place and the backward
// reads them. One an output element, of poolingPlacesDType, 16-byte aligned like the others where the shape says they are.
[[nodiscard]] bool poolingKeepsPlaces(const PoolingShape& shape);

[[nodiscard]] uint64_t poolingInputElements(const PoolingShape& shape);
[[nodiscard]] uint64_t poolingOutputElements(const PoolingShape& shape);

// y = pool(x) of one shape on one GPU. Compiled when it is made (one compile a kernel in the process while one of
// them exists).
class PoolingForwardKernel {
   public:
    // keeps_places: the forward of a training pass where poolingKeepsPlaces; it throws where that is false, and for
    // any forward where poolingKernelsCover is.
    PoolingForwardKernel(const PoolingShape& shape, bool keeps_places, int device_num);

    [[nodiscard]] const PoolingShape& shape() const noexcept { return shape_; }
    [[nodiscard]] bool keepsPlaces() const noexcept { return keeps_places_; }
    // The same kernel as the kernel stitcher takes it, from `x` to `y`, and to `places` where it keeps them. What reads y can
    // join it; what makes x can where each input is in one window (stride and window the same, nothing padded or left over).
    [[nodiscard]] static FusableKernel fusable(const PoolingShape& shape, const std::string& x, const std::string& y, const std::optional<std::string>& places);

    // Queues the kernel. `places` is there exactly where keepsPlaces(). Tensors of at least the shape's elements, of
    // its types and on its GPU; else it throws.
    void launch(const Tensor& x, const Tensor& y, const std::optional<Tensor>& places, Stream stream) const;

   private:
    PoolingShape shape_;
    bool keeps_places_;
    int device_num_;
    uint32_t packet_elements_ = 1;  // a slot's elements: a 16-byte packet's, or 1
    uint64_t threads_ = 0;
    DirectConv1dKernel kernel_;
};

// dx = the gradient of x from dy, all of it (zeros where no window is), of one shape on one GPU.
class PoolingBackwardKernel {
   public:
    // Throws where poolingKernelsCover is false.
    PoolingBackwardKernel(const PoolingShape& shape, int device_num);

    [[nodiscard]] const PoolingShape& shape() const noexcept { return shape_; }
    // It reads x: a maximum whose windows do not overlap.
    [[nodiscard]] bool readsInput() const noexcept { return shape_.kind == PoolingKind::Max && apart_; }
    // It reads the places the forward kept: poolingKeepsPlaces.
    [[nodiscard]] bool readsPlaces() const noexcept { return shape_.kind == PoolingKind::Max && !apart_; }
    // The same kernel as the kernel stitcher takes it, from `dy` to `dx`. locator: the x or the places it reads (a maximum's).
    // What reads dx can join it, and what makes dy where windows do not overlap.
    [[nodiscard]] static FusableKernel fusable(const PoolingShape& shape, const std::optional<std::string>& locator, const std::string& dy, const std::string& dx);

    // Queues the kernel. `x` is there exactly where readsInput(), `places` (as the forward of the same x wrote them)
    // exactly where readsPlaces().
    void launch(const std::optional<Tensor>& x, const std::optional<Tensor>& places, const Tensor& dy, const Tensor& dx, Stream stream) const;

   private:
    PoolingShape shape_;
    int device_num_;
    bool apart_;
    uint32_t packet_elements_ = 1;
    uint64_t threads_ = 0;
    DirectConv1dKernel kernel_;
};

}  // namespace ThorImplementation

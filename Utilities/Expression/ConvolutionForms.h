#pragma once

// The forms in which cuDNN can be asked for a convolution's pass.
//
// cuDNN's engines differ by the rank, by the pass and by the axis, and they are not equally good at one convolution. The
// same arithmetic on the same bytes, asked for otherwise, was measured at up to 6 times the speed (RTX 5090, cuDNN 9.29;
// plans/Thor_Convolution_Performance_Log275):
//   a 3x1x1 of 144 channels to 64 at 16x56x56, BF16   dW 961 us, of rank 2 151
//   a 3x3 of 256 channels to 64 at 40x40, BF16        dW 258 us, turned round 50
//   a 3x3x3 of 32 channels at 128^3, FP32             dX 9.7 ms, turned round 3.3
// So a stamped pass times cuDNN's plans of every form against each other (ConvolutionStage.cpp), and
// thor_model_gap_benchmark --forms shows each form by itself.

#include "Utilities/Expression/TurnedConvolutionFilter.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {

inline constexpr const char* kTurnedForm = " turned round";
inline constexpr const char* kAnySizeForm = " / any size";
inline constexpr const char* kScaledFp16Form = " / scaled FP16";
inline constexpr const char* kExchangedForm = "examples as channels";

// A dense tensor's elements in another order: the element at an index of `dims`, row-major, is the one at the sum of the
// index times `strides` of the tensor.
struct TensorOrder {
    std::vector<uint64_t> dims, strides;
};

/**
 * A convolution y = x * w on Thor's packed channels-last tensors, whatever pass of it is run: a gradient's tensors lie
 * where x, w and y do.
 *
 *   as it is                 as the layer has it (a rank 1 convolution along the height of a rank 2 one)
 *   of rank 2                a rank 3 one with a unit filter on some axes, which are then none of the convolution's:
 *                            the depth is more examples, the height and the width together are one axis
 *   along the other axis     a rank 2 one with an axis of one position and one tap, with that axis on the other side
 *   ... turned round         any of these at stride 1 as the convolution from y's channels to x's, which reads the
 *                            filter turned (TurnedConvolutionFilter.h), padded by a filter's reach less this one's
 *                            zeros. Its forward is this one's input gradient, its input gradient this one's forward, and
 *                            its filter gradient this one's, turned
 *
 *   examples as channels     filterGradientAsForward's, which is for the filter gradient alone
 *
 * All but the turned and the exchanged ones describe the same tensors, filter included, by other extents.
 */
struct ConvolutionForm {
    std::string name = "as it is";
    // [N, axes..., C], [K, taps..., C / groups], [N, axes..., K]; of a turned form its own, so x is where y was; of an exchanged
    // one x, dY and dW, each in the order that exchange() gives.
    std::vector<uint64_t> x, w, y;
    std::vector<int64_t> strides, dilations, pre_padding, post_padding;  // an axis each
    uint64_t groups = 1;
    bool turned = false;
    bool exchanged = false;
    bool scaled_fp16 = false;  // an FP32 filter gradient of FP16 tensors: cuDNN gets x and dY scaled (ScaledFp16.h); its name ends in kScaledFp16Form
    bool any_size = false;  // asked for as a graph of any size (ConvolutionStage.cpp), for which cuDNN has other kernels; its name ends in kAnySizeForm

    // Of a turned form: the turn that makes its filter from the layer's.
    [[nodiscard]] FilterTurn turn() const;

    // Of an exchanged form: the orders of the layer's x and dY that make its x and its filter, and that of its output that is dW.
    struct Exchange {
        TensorOrder x, dy, dw;
    };
    [[nodiscard]] Exchange exchange() const;
};

// The form and every other one, the form first; it alone where all its filter's axes have one tap (nothing to gain:
// a 1x1x1 ran within 4% in every form). Throws std::invalid_argument for a form that is not of rank 2 or 3, or is turned.
[[nodiscard]] std::vector<ConvolutionForm> convolutionForms(const ConvolutionForm& as_it_is);

// A convolution's filter gradient as the forward of another one, whose examples are this one's channels and whose channels are this
// one's examples:
//
//   dW[k, r, c] = sum over n and i of  x[n, r * dilation + i * stride - zeros, c] * dY[n, i, k]
//
// is, in each group, y'[c, r, k] of a convolution of x'[c, position, n] with the filter w'[k, i, n]: dY is the filter, with as many
// taps as it has positions; the stride and the dilation change places; and there are as many outputs as taps. cuDNN runs its
// forwards on other engines than its filter gradients, those for graphs of any size among them, which it has for no filter gradient.
// So its x is [C / groups, axes..., groups * N], its w [K, axes..., N] and its y [C / groups, taps..., K].
// Nothing where the layer leaves out positions at the end of x, which cuDNN would have to leave out too (fewer than no zeros).
[[nodiscard]] std::optional<ConvolutionForm> filterGradientAsForward(const ConvolutionForm& as_it_is);

// Which of them a stamped pass times: all, and those of any size, or only the first with THOR_CONVOLUTION_FORMS=0 (to measure
// what they give).
// Read when a pass is stamped.
[[nodiscard]] bool convolutionFormsTimed();

// For tests: a pass that has the form of this name runs it and no other, for the object's life.
class ScopedConvolutionFormForTests {
   public:
    explicit ScopedConvolutionFormForTests(std::string name);
    ~ScopedConvolutionFormForTests();
    ScopedConvolutionFormForTests(const ScopedConvolutionFormForTests&) = delete;
    ScopedConvolutionFormForTests& operator=(const ScopedConvolutionFormForTests&) = delete;
};
[[nodiscard]] const std::optional<std::string>& convolutionFormForTests();

}  // namespace ThorImplementation

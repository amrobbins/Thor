#pragma once

// A measurement of one cuDNN convolution pass of rank 2 or 3 on packed channels-last tensors, and of a convolution's
// forward run as another convolution's backward-data pass (plans/Thor_Convolution_Performance_Log237).
//
// A 3-d ResNeXt's third stage (a 3x3x3 of 512 channels in 32 groups at 2x7x7) has three forward plans in cuDNN, the
// fastest 47 us, where its backward-data pass of the same tensors takes 6 us. At stride 1 with as many zeros behind an
// axis as before it, a convolution's forward is the backward-data pass of the convolution whose filter is this one's
// with its taps reversed on every axis and each group's input and output channels exchanged
// (forwardAsBackwardDataFilter): x in the place of dY, y in the place of dX. Whether that is the faster forward, and at
// which shapes, is the question.
//
// Each pass is a graph of its own, its plans listed, built and timed by Thor's plan contest on cold rotating operands
// and the winner run on the caller's tensors, as CudnnChannelSliceConv2dProbe.h's are.
//
// The bench is benchmarks/ConvolutionProductionBenchmark.cpp --forward-as-dgrad.

#include <cstdint>
#include <optional>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudnnChannelSliceConv2dProbe.h"
#include "Utilities/Expression/CudnnFusedConv1dProbe.h"
#include "Utilities/Expression/ForwardAsBackwardDataFilter.h"

namespace ThorImplementation {

// What cuDNN is given behind a pass, in its graph. A RegNetX's 3x3 of 432 channels in 9 groups at 14x14 takes 45 us in BF16 as a
// graph of its own and 28 in an inference layer's, with a bias and a ReLU behind it, which are more work (RTX 5090, cuDNN 9.29,
// plans/Thor_Convolution_Performance_Log279). The zeros alone do not give it that: 53 us (Log281).
//
// cuDNN 9.29 does not refuse all that it cannot run: with zeros behind the filter gradient of a ResNeXt-50's 3x3 (128 channels in 32
// groups, 56x56, BF16) the process ends without a word (Log281). By its documentation nothing may stand behind a grouped or a strided
// backward-data pass. The probe asks for neither.
enum class CudnnBehindPass {
    NOTHING,
    IDENTITY,        // the pointwise mode of that name
    ZERO_BIAS,       // an addition of [1, channels, 1...] zeros of the pass's dtype, as a convolution's bias stands behind it
    ZERO_BIAS_RELU,  // and a ReLU: an inference layer's graph, for its time. The values are then not the pass's
};

struct CudnnConvNdPassProbeSpec {
    CudnnConv2dProbePass pass = CudnnConv2dProbePass::FORWARD;
    // One entry a spatial axis, outermost first: two ({H, W}) or three ({D, H, W}).
    std::vector<int64_t> stride, dilation, pre_padding, post_padding;
    DataType dtype = DataType::BF16;  // x, w and y
    std::optional<DataType> written_dtype = std::nullopt;  // of the one that the pass writes, where it is another
    DataType compute_dtype = DataType::FP32;
    CudnnBehindPass behind = CudnnBehindPass::NOTHING;
    // The graph marked as of any size, with a kernel cache: cuDNN then lists other plans for it, engine 71's behind nothing and engine
    // 7's among those with a step behind them. It takes forwards alone. A stamped pass times them too (ConvolutionStage.cpp).
    bool any_size = false;
};

// x [N, spatial..., C], w [K, taps..., C / groups], y [N, spatial'..., K]: channels-last, packed, of the spec's dtypes on the
// stream's GPU; the groups are C over the filter's channels. The pass writes y (FORWARD), x (BACKWARD_DATA, y being dY)
// or w (BACKWARD_FILTER). Throws only on invalid arguments; a graph cuDNN cannot run comes back as supported = false
// with cuDNN's reason.
[[nodiscard]] CudnnFusedConv1dProbeResult probeCudnnConvNdPass(const CudnnConvNdPassProbeSpec& spec,
                                                               Tensor& x,
                                                               Tensor& w,
                                                               Tensor& y,
                                                               const Stream& stream);

}  // namespace ThorImplementation

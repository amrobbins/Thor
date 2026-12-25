#pragma once

// A measurement of cuDNN's convolution on the first channels of wider channels-last tensors, read and written where they
// lie (plans/Thor_Convolution_Performance_Log233).
//
// cuDNN's grouped 3x3 on groups of 48 channels and more runs at a third to a half of the rate its dense convolution of
// one group's size does. A grouped convolution is its groups' dense convolutions, so running them one by one would be
// that much faster, if a group's channels did not have to be copied out of the layer's tensor and back: in a
// channels-last tensor [N, H, W, C] a group's channels are not contiguous. The Frontend reads a tensor's layout from its
// strides alone (ConvolutionStage.cpp), and a group's channels are a tensor [N, C/groups, H, W] with the strides of the
// tensor they lie in ({H W C, 1, W C, C}) at an offset of the group's first channel. Whether cuDNN's engines take such a
// tensor, and at what speed, is the question.
//
// This builds one convolution pass on such tensors, enumerates its plans and runs Thor's plan contest on rotating copies
// of the operands exactly as the fused Conv1d probe does (CudnnFusedConv1dProbe.h: cold operands, the stage's policy),
// then runs the winner on the caller's tensors. With the tensors' channels equal to the convolution's it is the
// convolution on packed tensors, timed the same way: a grouped convolution as the stage runs it (channels_in over
// filter_channels groups), or one group's on tensors of its own.
//
// The bench is benchmarks/ConvBlockBenchmark.cpp --grouped.

#include <cstdint>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/CudnnFusedConv1dProbe.h"

namespace ThorImplementation {

enum class CudnnConv2dProbePass { FORWARD, BACKWARD_DATA, BACKWARD_FILTER };

struct CudnnChannelSliceConv2dProbeSpec {
    CudnnConv2dProbePass pass = CudnnConv2dProbePass::FORWARD;
    // The convolution's input and output channels and its filter's: channels_in / filter_channels groups.
    uint64_t channels_in = 0;
    uint64_t channels_out = 0;
    uint64_t filter_channels = 0;
    uint64_t kernel_height = 0;
    uint64_t kernel_width = 0;
    ConvolutionSpatial2d spatial;
    DataType dtype = DataType::BF16;  // x, w and y
    DataType compute_dtype = DataType::FP32;
};

// x [N, H, W, C_x] and y [N, H', W', C_y], channels-last, with C_x >= spec.channels_in and C_y >= spec.channels_out: the
// convolution reads and writes the tensors' first channels, the rest of a wider tensor left as it is.
// w [channels_out, R, S, filter_channels]. The pass writes y's channels (FORWARD), x's (BACKWARD_DATA, y's being dY) or w
// (BACKWARD_FILTER). All spec.dtype, on the stream's GPU. Throws only on invalid arguments; a graph cuDNN cannot run
// comes back as supported = false with cuDNN's reason.
[[nodiscard]] CudnnFusedConv1dProbeResult probeCudnnChannelSliceConv2d(const CudnnChannelSliceConv2dProbeSpec& spec,
                                                                       Tensor& x,
                                                                       Tensor& w,
                                                                       Tensor& y,
                                                                       const Stream& stream);

}  // namespace ThorImplementation

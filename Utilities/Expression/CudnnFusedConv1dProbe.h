#pragma once

// A measurement of cuDNN's fused convolution + bias + activation on Thor's dense Conv1d geometry (Convolution1d Close
// plan, step 4b). Today the dense forward is two stages: cuDNN's convolution writes z, and Thor's fused kernel reads z
// and the bias and writes y = act(z + bias), a whole extra pass over the output that costs 6-88 % of the convolution
// (Close log 10). A cuDNN Frontend graph of conv_fprop -> add(bias) -> relu / gelu does it in one launch where an engine
// accepts it.
//
// This answers whether such engines exist for Thor's layout and how fast they are, before the compiler is taught to fold
// an epilogue into the convolution stage. It builds the fused graph for one geometry, enumerates its plans (heuristic
// modes A, B and fallback, the stage's numerical-note policy), runs Thor's plan contest (CudnnFrontendPlanContest.h) on
// rotating copies of the operands, as a stamped convolution's contest does (cold: a slot comes round again only after
// about 512 MiB of others), then runs the winner on the caller's operands, leaving its result in y (and z). The score is
// therefore comparable with the stage's and with the benchmark's rotated timings of Thor's own stages.
//
// - Layout: [N, C, W] as [N, C, 1, W] (NCHW, the stage's), or channels_last: NWC tensors (x [N, W, C_in],
//   w [C_out, R, C_in / groups], y and z [N, W_out, C_out]) given to cuDNN as NHWC. Thor's Conv1d tensors are NCW, so a
//   caller transposes into and out of channels_last (the benchmark does, to check its results and time the transposes).
// - keep_preactivation: z = conv + bias is also written (what a training forward keeps for a GELU backward).
// - activation NONE without bias is the convolution alone, timed the same way, for the comparison.
// The bench is benchmarks/Convolution1dBenchmark.cpp --paths=dense_fused (forward), dense_fused_bwd (backward) and
// dense_layout (whole training steps in NCW, cuDNN's NHWC and Thor's NWC kernels).

#include <cstddef>
#include <cstdint>
#include <string>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"

namespace ThorImplementation {

enum class CudnnFusedConv1dActivation { NONE, RELU, GELU };

struct CudnnFusedConv1dProbeSpec {
    uint64_t n = 0;
    uint64_t c_in = 0;
    uint64_t width = 0;
    uint64_t c_out = 0;
    uint64_t kernel_width = 0;
    uint64_t groups = 1;
    ConvolutionSpatial1d spatial;
    DataType dtype = DataType::FP32;  // x, w, bias, y and z
    DataType compute_dtype = DataType::FP32;
    bool bias = true;
    CudnnFusedConv1dActivation activation = CudnnFusedConv1dActivation::RELU;
    bool keep_preactivation = false;
    bool channels_last = false;
};

struct CudnnFusedConv1dProbeResult {
    bool supported = false;    // at least one plan built and ran
    std::string message;       // why not, when not
    int64_t plans = 0;         // execution plans cuDNN listed
    size_t candidates = 0;     // distinct plans built (within the workspace limit and the contest's cap)
    double us = 0.0;           // the contest winner's score, microseconds per run (GPU time, operands cold)
    double host_us = 0.0;      // the winner's host time to queue one run (median over its samples), microseconds
    std::string winner;        // its engine, knobs and workspace
    std::string timed;         // microseconds of each engine's fastest plan that ran, the fastest first: "e7 28.4 e52 53.2"
};

// x [N, C_in, W], w [C_out, C_in / groups, R], bias [C_out] (when spec.bias), y [N, C_out, W_out], z like y (when
// spec.keep_preactivation); channels_last: x [N, W, C_in], w [C_out, R, C_in / groups], y and z [N, W_out, C_out]. All
// spec.dtype, on the stream's GPU. Throws only on invalid arguments; a graph cuDNN cannot
// run comes back as supported = false.
[[nodiscard]] CudnnFusedConv1dProbeResult probeCudnnFusedConv1d(const CudnnFusedConv1dProbeSpec& spec,
                                                                const Tensor& x,
                                                                const Tensor& w,
                                                                const Tensor* bias,
                                                                Tensor& y,
                                                                Tensor* z,
                                                                const Stream& stream);

// The backward, for the layout question (Close log 12): cuDNN's gradients of the same geometry, timed the same way.
// spec.bias and spec.keep_preactivation don't apply (the bias gradient is a reduction Thor runs itself).
//
// Data gradient: dx = dgrad(dy) with spec.activation NONE; otherwise dx = dgrad(dy * act'(z)), the activation's backward
// fused into the data gradient where an engine takes it, z the forward's pre-activation (conv + bias), and dz (when
// given) receives dy * act'(z) too, which the filter and bias gradients need. dy, z and dz are y-shaped, dx x-shaped,
// w the filter, in the spec's layout (channels_last: NWC as above).
[[nodiscard]] CudnnFusedConv1dProbeResult probeCudnnConv1dBackwardData(const CudnnFusedConv1dProbeSpec& spec,
                                                                       const Tensor& dy,
                                                                       const Tensor* z,
                                                                       const Tensor& w,
                                                                       Tensor& dx,
                                                                       Tensor* dz,
                                                                       const Stream& stream);

// Filter gradient: dw = wgrad(dy, x). x x-shaped, dy y-shaped, dw filter-shaped, in the spec's layout.
[[nodiscard]] CudnnFusedConv1dProbeResult probeCudnnConv1dBackwardFilter(const CudnnFusedConv1dProbeSpec& spec,
                                                                         const Tensor& x,
                                                                         const Tensor& dy,
                                                                         Tensor& dw,
                                                                         const Stream& stream);

}  // namespace ThorImplementation

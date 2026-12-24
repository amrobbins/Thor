#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cstdint>
#include <optional>
#include <string>

namespace ThorImplementation {

/**
 * Thor's LayerNorm forward: y = (x - mean) * invStd * scale + bias over each row of [rows, features], with
 * invStd = 1 / sqrt(variance + epsilon) (the row's population variance). FP16, BF16 or FP32 rows in and out (the output
 * type may differ from the input's), FP32 scale and bias, FP32 arithmetic, round to nearest even.
 *
 * And the same kernels for the other row norms:
 *   RMSNorm             not centered: y = x * invStd * scale (+ bias), invStd = 1 / sqrt(mean(x^2) + epsilon); no mean
 *   AdaptiveLayerNorm   a row of scale and bias for each sample's rows, not one for all
 *
 * Every width. Five forms, by the rows (layerNormForwardKernelForm):
 *   RowPackets    rows of whole 16-byte packets, at most 256 (up to 2048 16-bit features, 1024 FP32), one type in and
 *                 out, every tensor 16-byte aligned: 1 to 16 threads a row, or a warp with up to 8 packets a thread.
 *   BlockPackets  the same up to 4096 packets (32768 16-bit features, 16384 FP32): a block a row.
 *   WidePackets   the same past 4096 packets: a block a row, a few packets of a thread in flight at a time.
 *   WarpElements  any other row up to 1024 features: a warp a row, one value a load.
 *   BlockElements any other row past that: a block a row, one value a load.
 * RowPackets and BlockPackets read a row once into registers and write it once. WidePackets and the element forms read
 * it three times (sum, squares about the mean, output), the second and third from the cache.
 *
 * A training forward also writes each row's mean and invStd, FP32 [rows], which Thor's LayerNorm backward
 * (PackedLayerNormBackwardKernel.h) reads. On an RTX 5090, BF16, back-to-back runs, cuDNN's forward took 32 to 35 times
 * as long at 96 features, 10 times at 384, 4 times at 1024, and the same at 4096, where both run at the DRAM's rate
 * (plans/Thor_Convolution_Performance_Log182).
 *
 * They are JIT kernels: LayerNormForwardKernels.cuh is their text, taken as AnnotatedKernels.h says, so other kernels can be
 * fused with them (fusableNormForward).
 */

enum class LayerNormForwardKernelForm { RowPackets, BlockPackets, WarpElements, BlockElements, WidePackets };

// True for FP16, BF16 or FP32 rows of at least one feature.
[[nodiscard]] bool layerNormForwardKernelCovers(DataType ioDataType, uint64_t features);

// The same for both tensors (their types may differ), on one GPU.
[[nodiscard]] bool layerNormForwardKernelCovers(const Tensor& input, const Tensor& output, uint64_t features);

// The form a launch on these tensors takes (above). Throws where layerNormForwardKernelCovers is false.
[[nodiscard]] LayerNormForwardKernelForm layerNormForwardKernelForm(const Tensor& input,
                                                                    const Tensor& output,
                                                                    const Tensor& scale,
                                                                    const std::optional<Tensor>& bias,
                                                                    uint64_t features);

// The kernel for tensors like these: their types, their alignment and the row's width. Compiled when it is made (one compile
// a kernel in the process while one of them exists), so whoever launches it every batch makes it when it is placed.
class NormForwardKernel {
   public:
    // Throws where layerNormForwardKernelCovers is false.
    NormForwardKernel(const Tensor& input, const Tensor& output, const Tensor& scale, const std::optional<Tensor>& bias, uint64_t features);

    [[nodiscard]] LayerNormForwardKernelForm form() const noexcept { return form_; }

    // Queues the kernel on the first `rows` rows, 1 <= rows < 2^31.
    //   rows_per_scale   rows that share a row of scale and bias: `rows` where there is one of each (LayerNorm, RMSNorm); a
    //                    sample's rows, and rows a multiple of it, for scale and bias [rows / rows_per_scale, features]
    //   centered         false: RMSNorm, and mean must be absent
    //   bias             absent: none
    //   mean, inv_std    FP32, at least `rows` elements, each written where it is there
    // The tensors are of the types the kernel was made for, and 16-byte aligned if those were; else it throws.
    void launch(const Tensor& input,
                const Tensor& output,
                const Tensor& scale,
                const std::optional<Tensor>& bias,
                const std::optional<Tensor>& mean,
                const std::optional<Tensor>& inv_std,
                uint64_t rows,
                uint64_t rows_per_scale,
                bool centered,
                double epsilon,
                Stream stream) const;

   private:
    DataType input_dtype_, output_dtype_;
    uint64_t features_;
    int device_num_;
    LayerNormForwardKernelForm form_;
    DirectConv1dKernel kernel_;
};

// LayerNorm's forward, RMSNorm's or AdaptiveLayerNorm's, on all of [rows, features] for the kernel stitcher: the kernel above,
// with the names of its tensors in the sequence. A pointwise kernel after it joins it in every form; one before it where the
// row is read once (RowPackets, BlockPackets). For tensors that are 16-byte aligned.
struct NormForwardFusion {
    DataType input_dtype = DataType::BF16, output_dtype = DataType::BF16;
    uint64_t rows = 0, features = 0;
    uint64_t rows_per_scale = 0;  // how many consecutive rows a row of scale and bias is for; 0: all, one row of them
    double epsilon = 1.0e-5;
    bool centered = true;  // false: RMSNorm, which has no mean
    std::string input, output, scale;
    std::optional<std::string> bias;           // absent: none
    std::optional<std::string> mean, inv_std;  // each written where it is there
};
[[nodiscard]] FusableKernel fusableNormForward(const NormForwardFusion& norm);

}  // namespace ThorImplementation

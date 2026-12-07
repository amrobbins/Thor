#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dSource.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernel.h"

// A channel-mixing convolution along the rows of a ragged tensor, run as GEMMs and folds over chunks of its taps.
//
// The convolution of RaggedExpression::mixConv1d: the packed values X [A, C_in], the filter in the GEMM's layout
// W [C_in, R * m] (m = C_out / groups; W[ci, k * m + c] is the weight of input channel ci in tap k of output channel
// (ci / cg) * m + c, cg = C_in / groups), stride 1, `pre_padding` zeros before each row.
//
// Whole, it is P = X x W (every tap's products at every value, the tap planes [A, R * C_out], by column group when
// grouped) and a fold of the planes along each row. The planes are R times the output, written once and read once, and
// once they are larger than the GPU's L2 they move at DRAM's rate (measured on an RTX 5090, L2 96 MiB: 1.4 to 1.6 TB/s
// against 2.5 to 3.0 while they fit; logs 76 to 79 of the Convolution1d redo). So the taps are cut into chunks whose
// planes fit a cap, and every chunk goes through the same plane buffer:
//
//   forward   per chunk: the GEMM of X with that chunk's columns of W (read where they are: a column window of each
//             group's matrix), then the chunk's fold (DirectConv1dSource.h: tap_chunk), which adds its taps to a running
//             FP32 sum [A, C_out]. The last chunk's fold applies the epilogue and writes y. The folds add the taps in
//             the order a whole fold does, so for the same planes the output is bitwise the whole fold's.
//   backward  per chunk: the chunk's unfold of dY into the plane buffer (the first one also reduces dBias), then
//             dX += dP x W^T on that window and the window's columns of dW = X^T x dP, written where they belong.
//             dX is added to once a chunk in its own dtype (the GEMM's beta), so a 16-bit dX is rounded once a chunk.
//
// A bucket whose planes fit the cap is one chunk, and is run as the whole convolution is: the whole fold's and unfold's
// kernels (no running sum) and GEMMs on the whole filter.
//
// The chunks are sized for the row bucket a run selects (RaggedMatmulCapacityBuckets.h, the buckets the GEMMs of a
// ragged matmul use), not for the capacity: a partly filled batch has smaller planes and takes fewer, larger chunks
// (sized by capacity instead, rows at 41 to 44 % of capacity measured up to 15 % slower). Every bucket's GEMMs and
// kernels are selected and compiled at construction.
//
// The plane buffer, the running sum, cuBLASLt's workspace and the unfold's sums live in `scratch`, bytes that need not
// outlive a run (a stage's StageScratch).

namespace ThorImplementation {

// How a convolution's taps are cut for one row bucket: `chunks` chunks of chunk_taps taps, the last of last_taps.
struct MixConv1dChunks {
    uint32_t chunks = 1;
    uint32_t chunk_taps = 0;
    uint32_t last_taps = 0;

    [[nodiscard]] uint32_t tapsOf(uint32_t chunk) const { return chunk + 1 == chunks ? last_taps : chunk_taps; }
    [[nodiscard]] uint32_t firstTapOf(uint32_t chunk) const { return chunk * chunk_taps; }
    bool operator==(const MixConv1dChunks& other) const = default;
};

// As few chunks as keep a chunk's planes (bucket_rows * taps * output_channels elements) within plane_cap_bytes, of
// equal size but the last. A cap of 0, or one the whole planes fit, gives one chunk; a cap below one tap's planes
// gives a tap a chunk.
[[nodiscard]] MixConv1dChunks mixConv1dChunks(uint64_t bucket_rows,
                                              uint64_t output_channels,
                                              uint32_t kernel_width,
                                              uint64_t element_bytes,
                                              uint64_t plane_cap_bytes);

// Chunks of chunk_taps taps (the last what is left), whatever the rows: the layout a tuning asks for by its width.
[[nodiscard]] MixConv1dChunks mixConv1dChunksOf(uint32_t kernel_width, uint32_t chunk_taps);

// The backward chunks its taps only for groups narrower than this many input channels (below).
inline constexpr uint64_t kMixConv1dBackwardChunkGroupChannels = 128;

// The rule's cap for a direction of a convolution with `channels_per_group` input channels a group, on a device whose
// L2 is l2_bytes; 0: one chunk. Measured on an RTX 5090, L2 96 MiB (logs 78 to 81 of the Convolution1d redo):
//   forward   half of L2, at every group width. 48 MiB was the best of 24, 48 and 96 on full rows (the whole L2 is too
//             much: X, the filter's window, the running sum and the output need room too), and against one chunk the
//             forward took 0.51 to 0.88 of the time from 48 to 192 channels a group and 0.88 to 0.96 ungrouped at 256
//             (within 2 to 9 % the other way in BF16 on partly filled rows from 128 channels a group).
//   backward  half of L2 below kMixConv1dBackwardChunkGroupChannels channels a group, else one chunk: 0.62 to 0.74 at
//             48 channels a group and 0.79 to 0.95 at 96, but 0.90 to 1.07 at 128, 0.93 to 1.00 at 192 and 1.00 to
//             1.11 at 256. A wide group's backward is its two GEMMs' arithmetic, not its planes.
[[nodiscard]] uint64_t mixConv1dPlaneCapBytes(uint64_t l2_bytes, bool backward, uint64_t channels_per_group);
// The same for a device (its L2 from the device's properties; 0 when it reports none).
[[nodiscard]] uint64_t mixConv1dPlaneCapBytes(int device_num, bool backward, uint64_t channels_per_group);
// For tests: every device's rule as if half of its L2 were `bytes` (so that small convolutions run in chunks);
// std::nullopt restores the devices' own.
void setMixConv1dPlaneCapBytesForTests(std::optional<uint64_t> bytes);

struct RaggedMixConv1dSpec {
    DataType dtype = DataType::FP32;         // X, the filter, the planes, dX and dW: FP16, BF16 or FP32
    DataType output_dtype = DataType::FP32;  // y, the pre-activation and dY
    DataType offsets_dtype = DataType::UINT32;
    uint64_t capacity = 0;  // the packed rows the value tensors hold; the largest row bucket
    uint64_t input_channels = 0;
    uint64_t output_channels = 0;
    uint32_t groups = 1;  // divides both channel counts
    uint32_t kernel_width = 0;
    uint32_t dilation = 1;
    uint32_t pre_padding = 0;  // 0 ... dilation * (kernel_width - 1)
    DirectConv1d::Epilogue epilogue;
    // The GEMMs' compute type; std::nullopt: the dtype's own (TF32 puts FP32 on tensor cores).
    std::optional<DataType> gemm_compute_dtype;
    // The most bytes one chunk's planes take at a bucket's rows (mixConv1dPlaneCapBytes is the rule's, by direction);
    // 0: one chunk.
    uint64_t plane_cap_bytes = 0;
    // Tuning: when not 0, every bucket is cut into chunks of this many taps (mixConv1dChunksOf) and the cap is not read.
    uint32_t chunk_taps = 0;
    // The GEMMs run on a bucket's rows and read X between the active rows and the bucket's. true: a run zeroes those
    // rows of X first (it writes to X). false: the caller has (a plan's SanitizePackedTail stage).
    bool zero_input_tail = true;
    // The GEMMs' selection contests are told which operands are the same memory on every launch (CublasOperandReuse):
    // the planes and their gradient, which live in the scratch, and x and dX, which every chunk of a run reads or adds
    // to. Tuning: true holds the contests on cold operands, as before patch 1912, when the kernel selected for a
    // grouped shape changed from contest to contest and with it the convolution's time by up to 24 %.
    bool cold_gemm_contests = false;
};

// What both directions build for every row bucket.
struct RaggedMixConv1dBucket {
    uint64_t rows = 0;
    MixConv1dChunks chunks;
};

class RaggedMixConv1dForward {
   public:
    // Selects the GEMMs and compiles the fold kernels of every row bucket on device_num. keep_preactivation: the last
    // chunk's fold also stores the sums before the epilogue (RaggedForwardSpec::keep_preactivation).
    RaggedMixConv1dForward(const RaggedMixConv1dSpec& spec, bool keep_preactivation, int device_num);

    // y for the first active_values values, which the first num_rows rows of offsets partition. Of y (and the
    // pre-activation) only the active values are written.
    //   x                 [capacity, C_in] of spec.dtype (see RaggedMixConv1dSpec::zero_input_tail)
    //   offsets           at least num_rows + 1 elements of the spec's offsets dtype
    //   filter            [C_in, R * m] of spec.dtype
    //   channel_operands  one [C_out] tensor per epilogue channel operand
    //   y                 [capacity, C_out] of spec.output_dtype
    //   preactivation     as y, with keep_preactivation; nullptr otherwise
    //   scratch           a UINT8 tensor of at least scratchBytes() bytes, 256-byte aligned; its contents before and
    //                     after a run mean nothing
    void run(const Tensor& x,
             const Tensor& offsets,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& y,
             Tensor* preactivation,
             const Tensor& scratch,
             uint64_t active_values,
             uint64_t num_rows,
             Stream& stream) const;

    [[nodiscard]] uint64_t scratchBytes() const { return scratch_bytes_; }
    [[nodiscard]] const RaggedMixConv1dSpec& spec() const { return spec_; }
    [[nodiscard]] std::vector<RaggedMixConv1dBucket> buckets() const;
    // The bucket a run on active_values values selects.
    [[nodiscard]] RaggedMixConv1dBucket bucketFor(uint64_t active_values) const;
    // For diagnostics: the cuBLASLt kernels the contests selected for that bucket's GEMMs (CublasKernel::toString), the
    // whole chunks' and the last chunk's.
    [[nodiscard]] std::string gemmDescription(uint64_t active_values) const;
    // Distinct fold kernels compiled, over every bucket.
    [[nodiscard]] size_t kernelCount() const { return folds_.size(); }
    // The source of the largest bucket's last (or only) fold kernel, for tests and diagnostics.
    [[nodiscard]] const std::string& kernelSource() const { return buckets_.back().last->source(); }

   private:
    struct Bucket {
        uint64_t rows = 0;
        MixConv1dChunks chunks;
        std::optional<CublasKernel> whole_gemm, last_gemm;  // the planes of a whole chunk, and of the last one
        std::shared_ptr<RaggedDirectConv1dForward> first, middle, last;
    };

    RaggedMixConv1dSpec spec_;
    bool keep_preactivation_ = false;
    int device_num_ = 0;
    std::vector<uint64_t> bucket_rows_;
    mutable std::vector<Bucket> buckets_;
    // By (taps, role).
    std::map<std::pair<uint32_t, int>, std::shared_ptr<RaggedDirectConv1dForward>> folds_;
    uint64_t planes_offset_ = 0, sum_offset_ = 0, scratch_bytes_ = 0;
};

class RaggedMixConv1dBackward {
   public:
    struct Gradients {
        bool input = true;   // dX
        bool filter = true;  // dW
        bool bias = true;    // dBias, where the epilogue has a bias operand
        DataType bias_dtype = DataType::FP32;
        // What the epilogue's derivative is taken at: the forward's output, or its kept pre-activation.
        DirectConv1d::DerivativeFrom derivative_from = DirectConv1d::DerivativeFrom::RESULT;
    };

    // Selects the GEMMs and compiles the unfold kernels of every row bucket on device_num.
    RaggedMixConv1dBackward(const RaggedMixConv1dSpec& spec, const Gradients& gradients, int device_num);

    // The gradients asked for, from dY, for the first active_values values. dW and dBias are written, not added to; an
    // empty batch writes zero dW and dBias. dX is written for the rows of the selected bucket (zeros past the active
    // ones).
    //   derivative_at     [capacity, C_out] of spec.output_dtype: the forward's output or its pre-activation, as
    //                     Gradients::derivative_from says. Not read where the epilogue has no derivative
    //   dy                [capacity, C_out] of spec.output_dtype
    //   x                 the forward's (read for dW; see RaggedMixConv1dSpec::zero_input_tail)
    //   offsets, filter, channel_operands   the forward's
    //   dx                [capacity, C_in] of spec.dtype, with Gradients::input; nullptr otherwise
    //   dw                [C_in, R * m] of spec.dtype, with Gradients::filter; nullptr otherwise
    //   dbias             [C_out] of Gradients::bias_dtype, where biasGradient(); nullptr otherwise
    //   scratch           as the forward's, of this object's scratchBytes()
    void run(const Tensor& derivative_at,
             const Tensor& dy,
             const Tensor& x,
             const Tensor& offsets,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor* dx,
             Tensor* dw,
             Tensor* dbias,
             const Tensor& scratch,
             uint64_t active_values,
             uint64_t num_rows,
             Stream& stream) const;

    [[nodiscard]] uint64_t scratchBytes() const { return scratch_bytes_; }
    [[nodiscard]] const RaggedMixConv1dSpec& spec() const { return spec_; }
    [[nodiscard]] const Gradients& gradients() const { return gradients_; }
    // Whether a run writes dBias: asked for, and the epilogue has a bias operand.
    [[nodiscard]] bool biasGradient() const { return bias_gradient_; }
    [[nodiscard]] bool takesDerivative() const { return takes_derivative_; }
    [[nodiscard]] std::vector<RaggedMixConv1dBucket> buckets() const;
    [[nodiscard]] RaggedMixConv1dBucket bucketFor(uint64_t active_values) const;
    // For diagnostics: the cuBLASLt kernels the contests selected for that bucket's GEMMs (CublasKernel::toString): dX's
    // and dW's, the whole chunks' and the last chunk's.
    [[nodiscard]] std::string gemmDescription(uint64_t active_values) const;
    // Distinct unfold kernels compiled, over every bucket.
    [[nodiscard]] size_t kernelCount() const { return unfolds_.size(); }
    // The source of the largest bucket's first (or only) unfold kernel, for tests and diagnostics.
    [[nodiscard]] const std::string& kernelSource() const { return buckets_.back().first->source(); }

   private:
    struct Bucket {
        uint64_t rows = 0;
        MixConv1dChunks chunks;
        std::optional<CublasKernel> whole_dx, last_dx, whole_dw, last_dw;
        std::shared_ptr<RaggedDirectConv1dUnfold> first, middle, last;
    };

    RaggedMixConv1dSpec spec_;
    Gradients gradients_;
    int device_num_ = 0;
    bool bias_gradient_ = false;
    bool takes_derivative_ = false;
    std::vector<uint64_t> bucket_rows_;
    mutable std::vector<Bucket> buckets_;
    // By (taps, whether it reduces dBias and whether it is the whole unfold).
    std::map<std::pair<uint32_t, int>, std::shared_ptr<RaggedDirectConv1dUnfold>> unfolds_;
    uint64_t planes_offset_ = 0, sums_offset_ = 0, sums_bytes_ = 0, scratch_bytes_ = 0;
};

}  // namespace ThorImplementation

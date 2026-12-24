#pragma once

// A dense 2-D convolution's pass as one block-scaled FP8 GEMM: the operands stored as FP8 blocks (Fp8UnfoldStore,
// Fp8BlockStore) and multiplied by cuBLASLt. Tensors are channels last: x [N, H, W, C_in], filter [C_out, taps of H,
// taps of W, C_in], y [N, H', W', C_out], in FP32, FP16 or BF16; what the GEMM writes is the pass's result as it lies in
// memory. With T the filter's taps, R = N * H' * W' of y's positions, and K those with N to the next multiple of 32:
//
//   FORWARD          y  = planes(x)       [R, T C_in]  x  filter^T            [C_out, T C_in]   blocks along the rows
//   INPUT_GRADIENT   dX = planes(dY)      [R, T C_out] x  the filter mirrored [T C_out, C_in]   along rows; along columns
//   FILTER_GRADIENT  dW = dY^T            [K, C_out]   x  planes(x)           [K, T C_in]       blocks along the columns
//
// planes(v) holds at each position its T neighbours' channels side by side, 0 outside the image (Fp8UnfoldStoreSource.h);
// mirrored, the filter's tap q is tap T - 1 - q and its outputs are the rows. A 1x1 has one plane: its operands are x, dY
// and the filter themselves, each stored by one launch, and K is R.
//
// GRADIENTS is the last two together: dY is read and quantized once for both of its matrices, and the two sets of planes
// take turns in one place of the scratch.
//
// The channel counts are multiples of 16. Where the unfold stores x's planes or dY's along rows and the count is 16 more
// than a multiple of 32, a plane is as wide as the next multiple of 32, its last 16 columns 0, and the filter's taps are
// laid out as wide: T C above is then T (C + 16), and the GEMM's K that much longer (Fp8UnfoldStoreSource.h has why).
// The tensors along columns and a 1x1's at stride 1 are exactly their channels wide.
//
// At stride 1 with half a filter's side of padding all around ("same": y is as large as x, the filter's sides odd) all of
// these run. Strided, or padded otherwise, the forward and the filter gradient do: planes(x) is then x's neighbours at y's
// positions, every stride-th of x's, and a 1x1's operands go through the unfold as well, their K's rows in its order. The
// input gradient does not: dY's planes at x's positions are 0 at most taps there (dX = dY spread out by the stride, times
// the filter), so one GEMM over them does stride^2 times the forward's work, and cuDNN keeps that pass.
//
// Its accuracy is FP8's: E4M3 with a scale for each 32 values along K, rounded to nearest, the sums in FP32.
// Whether a pass runs so is Fp8ConvolutionStage.h's to say.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernel.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {

class Fp8BlockStoreKernel;
class Fp8UnfoldStoreKernel;

enum class Fp8ConvolutionPass { FORWARD, INPUT_GRADIENT, FILTER_GRADIENT, GRADIENTS };
[[nodiscard]] const char* fp8ConvolutionPassName(Fp8ConvolutionPass pass);

// A pass's tensors by what they are, those it does not have left uninitialized. y: what the forward writes, and dY to
// the gradients, which read it.
struct Fp8ConvolutionTensors {
    Tensor x;
    Tensor filter;
    Tensor y;
    Tensor dx;
    Tensor dw;
};

struct Fp8ConvolutionSpec {
    Fp8ConvolutionPass pass = Fp8ConvolutionPass::FORWARD;
    uint64_t images = 0;
    uint32_t height = 0;  // x's
    uint32_t width = 0;
    uint32_t channels_in = 0;   // x's
    uint32_t channels_out = 0;  // y's
    uint32_t kernel_height = 0;
    uint32_t kernel_width = 0;
    // The stride; the zeros above x and to its left (unset: half the filter's side); y's size (0: x's). As they are here
    // the convolution is "same", and fp8ConvolutionSpec leaves such a one's so.
    uint32_t stride_height = 1;
    uint32_t stride_width = 1;
    std::optional<uint32_t> padding_height;
    std::optional<uint32_t> padding_width;
    uint32_t out_height = 0;
    uint32_t out_width = 0;
    // Of the tensors the pass has; the others' are left as they are here.
    DataType x_dtype = DataType::BF16;
    DataType filter_dtype = DataType::BF16;
    DataType y_dtype = DataType::BF16;
    DataType dx_dtype = DataType::BF16;
    DataType dw_dtype = DataType::BF16;
    DataType fp8_dtype = DataType::FP8_E4M3;  // or E5M2

    [[nodiscard]] uint32_t taps() const { return kernel_height * kernel_width; }
    [[nodiscard]] uint32_t outHeight() const { return out_height == 0 ? height : out_height; }
    [[nodiscard]] uint32_t outWidth() const { return out_width == 0 ? width : out_width; }
    [[nodiscard]] uint32_t paddingHeight() const { return padding_height.value_or(kernel_height / 2); }
    [[nodiscard]] uint32_t paddingWidth() const { return padding_width.value_or(kernel_width / 2); }
    [[nodiscard]] uint64_t xPositions() const { return images * height * width; }
    [[nodiscard]] uint64_t yPositions() const { return images * outHeight() * outWidth(); }
    [[nodiscard]] bool same() const {
        return stride_height == 1 && stride_width == 1 && kernel_height % 2 == 1 && kernel_width % 2 == 1 && paddingHeight() == kernel_height / 2 &&
               paddingWidth() == kernel_width / 2 && outHeight() == height && outWidth() == width;
    }
    [[nodiscard]] bool forward() const { return pass == Fp8ConvolutionPass::FORWARD; }
    [[nodiscard]] bool writesDx() const { return pass == Fp8ConvolutionPass::INPUT_GRADIENT || pass == Fp8ConvolutionPass::GRADIENTS; }
    [[nodiscard]] bool writesDw() const { return pass == Fp8ConvolutionPass::FILTER_GRADIENT || pass == Fp8ConvolutionPass::GRADIENTS; }
    [[nodiscard]] bool readsX() const { return forward() || writesDw(); }
    [[nodiscard]] bool readsFilter() const { return forward() || writesDx(); }
    bool operator==(const Fp8ConvolutionSpec&) const = default;
};
[[nodiscard]] std::string toString(const Fp8ConvolutionSpec& spec);

// The spec of a forward or of one gradient by its operands' and its output's dims and dtypes, the operands in the order of
// the pass's convolution op (FORWARD x, filter; INPUT_GRADIENT filter, dY; FILTER_GRADIENT x, dY), where the class below
// runs it: dilation 1, one group, at most 25 taps, both channel counts multiples of 16; and either "same" (stride 1, odd
// filter sides reaching no farther than the image's side, half a side of padding all around), or a forward or a filter
// gradient of any stride and padding that Fp8UnfoldStore::axisPlan takes (y no larger than x; a filter narrower than its
// stride has one tap along that axis). Else nullopt, with why in *refusal where one is given.
[[nodiscard]] std::optional<Fp8ConvolutionSpec> fp8ConvolutionSpec(Fp8ConvolutionPass pass,
                                                                   const ConvolutionSpatial2d& spatial,
                                                                   uint64_t groups,
                                                                   const std::vector<uint64_t>& first_dims,
                                                                   DataType first_dtype,
                                                                   const std::vector<uint64_t>& second_dims,
                                                                   DataType second_dtype,
                                                                   const std::vector<uint64_t>& output_dims,
                                                                   DataType output_dtype,
                                                                   std::string* refusal = nullptr);
// The tensors of such a pass, its operands in that order.
[[nodiscard]] Fp8ConvolutionTensors fp8ConvolutionTensors(Fp8ConvolutionPass pass, const Tensor& first, const Tensor& second, const Tensor& output);
// The two gradients of one convolution as one pass; nullopt where they are not of one (their shapes or dY's dtypes differ).
[[nodiscard]] std::optional<Fp8ConvolutionSpec> fp8GradientsSpec(const Fp8ConvolutionSpec& input_gradient, const Fp8ConvolutionSpec& filter_gradient);

// Whether the device's GEMMs take block scales: compute capability 10 and later.
[[nodiscard]] bool deviceRunsFp8BlockScales(int device_num);

// The pass's kernels, compiled and chosen for a device. An instance's runs are enqueued by one thread at a time.
class Fp8Convolution {
   public:
    // output_address: where a run writes, or an address no more aligned (the GEMMs are chosen for its alignment, up to 256
    // bytes; of two outputs, their addresses or'ed). Throws where no GEMM runs the pass.
    Fp8Convolution(const Fp8ConvolutionSpec& spec, int device_num, uint64_t output_address);
    ~Fp8Convolution();
    Fp8Convolution(const Fp8Convolution&) = delete;
    Fp8Convolution& operator=(const Fp8Convolution&) = delete;

    [[nodiscard]] const Fp8ConvolutionSpec& spec() const { return spec_; }
    // The scratch of a run: UINT8, 256-byte aligned. Nothing is read of what it held, nothing is left in it.
    [[nodiscard]] uint64_t scratchBytes() const { return scratch_bytes_; }
    // kept_filter: where keepFilter put the filter quantized, which a run then reads and does not quantize; else null.
    void run(const Fp8ConvolutionTensors& tensors, const Tensor& scratch, Stream& stream, const Tensor* kept_filter = nullptr) const;

    // The filter quantized once, for a pass that reads it unchanged many times (an inference's forward): into a UINT8
    // tensor of keptFilterBytes(), 256-byte aligned; 0 for a pass that reads no filter.
    [[nodiscard]] uint64_t keptFilterBytes() const;
    void keepFilter(const Tensor& filter, const Tensor& kept_filter, Stream& stream) const;

    // The launches of a run, by name in order, for diagnostics.
    [[nodiscard]] std::string describe() const;

   private:
    // An FP8 matrix of a GEMM, and where in scratch it and its scales lie.
    struct Matrix {
        uint64_t rows = 0;
        uint64_t columns = 0;
        uint64_t scale_bytes = 0;
        uint64_t values_offset = 0;
        uint64_t scales_offset = 0;
    };
    // The launch that quantizes a tensor of the pass into one or two of the matrices.
    struct Store {
        std::unique_ptr<Fp8UnfoldStoreKernel> unfold;  // one of the two
        std::unique_ptr<Fp8BlockStoreKernel> store;
        const char* what = "";
        Tensor Fp8ConvolutionTensors::* from = nullptr;
        uint64_t count = 0;  // the launch's images (unfold) or rows (store)
        std::optional<Matrix> along_rows;
        std::optional<Matrix> along_columns;
        uint64_t scratch_bytes = 0;
    };
    struct Gemm {
        // cuBLASLt's descriptor takes the scales' addresses at each launch.
        mutable CublasKernel kernel;
        const Matrix* a = nullptr;
        const Matrix* b = nullptr;
        Tensor Fp8ConvolutionTensors::* to = nullptr;
    };
    // x's planes, or dY's: along rows its planes; along columns its planes, or itself (columns_planes false).
    Store images(const char* what, Tensor Fp8ConvolutionTensors::* from, bool along_rows, bool along_columns, bool columns_planes) const;
    Store filter(bool mirrored) const;
    Gemm gemm(const Matrix& a, const Matrix& b, bool transpose_a, bool transpose_b, DataType output, Tensor Fp8ConvolutionTensors::* to,
              uint64_t output_address) const;
    void launch(const Store& store, const Fp8ConvolutionTensors& tensors, uint8_t* scratch, Stream& stream) const;
    // kept_b: B lies there and not in the scratch, as keepFilter laid it out.
    void launch(const Gemm& gemm, const Fp8ConvolutionTensors& tensors, const Tensor& scratch, Stream& stream, const Tensor* kept_b = nullptr) const;
    [[nodiscard]] const Matrix& filterMatrix() const;

    const Fp8ConvolutionSpec spec_;
    const int device_num_;
    // In the order they run: the filter's store (forward, dX); the images' (x's, or dY's); the GEMM of y or dX; then, of
    // dW, x's store and the GEMM.
    std::optional<Store> filter_store_, images_store_, x_store_;
    std::optional<Gemm> first_gemm_, dw_gemm_;
    uint64_t store_scratch_offset_ = 0;
    uint64_t scratch_bytes_ = 0;
};

}  // namespace ThorImplementation

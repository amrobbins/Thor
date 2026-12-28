#include "Utilities/Expression/Fp8Convolution.h"

#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/Fp8BlockStore.h"
#include "Utilities/Expression/Fp8UnfoldStore.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ThorImplementation {

namespace {

bool isValueDType(DataType dtype) { return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16; }

int gemmDimension(uint64_t value) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw std::invalid_argument("FP8 convolution: too large for one GEMM.");
    return static_cast<int>(value);
}

uint64_t keptScalesOffset(uint64_t value_bytes) { return (value_bytes + 255) / 256 * 256; }
// Behind a kept filter's scales: the scratch of the unfold that stores it, where one does.
uint64_t keptScratchOffset(uint64_t value_bytes, uint64_t scale_bytes) { return keptScalesOffset(value_bytes) + (scale_bytes + 255) / 256 * 256; }

// Scratch, dealt out in spans on 256 bytes with 256 or more between them.
class Spans {
   public:
    uint64_t take(uint64_t bytes) {
        const uint64_t offset = end_;
        if (bytes > 0) end_ += (bytes + 255) / 256 * 256 + 256;
        return offset;
    }
    [[nodiscard]] uint64_t bytes() const { return end_; }

   private:
    uint64_t end_ = 0;
};

}  // namespace

const char* fp8ConvolutionPassName(Fp8ConvolutionPass pass) {
    switch (pass) {
        case Fp8ConvolutionPass::FORWARD:
            return "forward";
        case Fp8ConvolutionPass::INPUT_GRADIENT:
            return "input gradient";
        case Fp8ConvolutionPass::FILTER_GRADIENT:
            return "filter gradient";
        case Fp8ConvolutionPass::GRADIENTS:
            return "gradients";
    }
    return "?";
}

std::string toString(const Fp8ConvolutionSpec& spec) {
    std::ostringstream ss;
    ss << fp8ConvolutionPassName(spec.pass) << " x=" << spec.images << 'x' << spec.height << 'x' << spec.width << 'x' << spec.channels_in
       << " out=" << spec.channels_out << " taps=" << spec.kernel_height << 'x' << spec.kernel_width;
    if (!spec.same())
        ss << " stride=" << spec.stride_height << 'x' << spec.stride_width << " padding=" << spec.paddingHeight() << 'x' << spec.paddingWidth()
           << " y=" << spec.outHeight() << 'x' << spec.outWidth();
    ss << " dtypes=" << static_cast<int>(spec.x_dtype) << ',' << static_cast<int>(spec.filter_dtype) << ',' << static_cast<int>(spec.y_dtype) << ','
       << static_cast<int>(spec.dx_dtype) << ',' << static_cast<int>(spec.dw_dtype) << " fp8=" << static_cast<int>(spec.fp8_dtype);
    return ss.str();
}

std::optional<Fp8ConvolutionSpec> fp8ConvolutionSpec(Fp8ConvolutionPass pass,
                                                     const ConvolutionSpatial2d& spatial,
                                                     uint64_t groups,
                                                     const std::vector<uint64_t>& first_dims,
                                                     DataType first_dtype,
                                                     const std::vector<uint64_t>& second_dims,
                                                     DataType second_dtype,
                                                     const std::vector<uint64_t>& output_dims,
                                                     DataType output_dtype,
                                                     std::string* refusal) {
    const auto refuse = [&](const char* why) -> std::optional<Fp8ConvolutionSpec> {
        if (refusal != nullptr) *refusal = why;
        return std::nullopt;
    };
    if (pass == Fp8ConvolutionPass::GRADIENTS) throw std::invalid_argument("FP8 convolution: the two gradients' spec is fp8GradientsSpec's.");
    if (first_dims.size() != 4 || second_dims.size() != 4 || output_dims.size() != 4) return refuse("its tensors are not of rank 4");
    const std::vector<uint64_t>& x = pass == Fp8ConvolutionPass::INPUT_GRADIENT ? output_dims : first_dims;
    const std::vector<uint64_t>& filter = pass == Fp8ConvolutionPass::FORWARD          ? second_dims
                                          : pass == Fp8ConvolutionPass::INPUT_GRADIENT ? first_dims
                                                                                       : output_dims;
    const std::vector<uint64_t>& y = pass == Fp8ConvolutionPass::FORWARD ? output_dims : second_dims;
    if (groups != 1) return refuse("it has groups");
    if (spatial.stride_h < 1 || spatial.stride_w < 1) return refuse("it has no stride");
    if (spatial.dilation_h != 1 || spatial.dilation_w != 1) return refuse("it is dilated");
    const uint64_t kh = filter[1], kw = filter[2];
    if (kh == 0 || kw == 0) return refuse("its filter has no taps");
    if (spatial.pre_padding_h < 0 || spatial.post_padding_h < 0 || spatial.pre_padding_w < 0 || spatial.post_padding_w < 0)
        return refuse("its padding is negative");
    if (kh > Fp8UnfoldStore::kMaxTaps || kw > Fp8UnfoldStore::kMaxTaps || kh * kw > Fp8UnfoldStore::kMaxTaps) return refuse("its filter has too many taps");
    if (x[0] == 0 || x[1] == 0 || x[2] == 0 || y[1] == 0 || y[2] == 0) return refuse("it is empty");
    constexpr uint64_t kMaxExtent = std::numeric_limits<int32_t>::max();
    if (x[3] == 0 || y[3] == 0 || x[3] % Fp8UnfoldStore::kChannelStep != 0 || y[3] % Fp8UnfoldStore::kChannelStep != 0)
        return refuse("its channels are not multiples of 16");
    // A plane is as wide as its channels' next multiple of 32.
    if (x[0] > kMaxExtent || x[1] > kMaxExtent || x[2] > kMaxExtent || y[1] > kMaxExtent || y[2] > kMaxExtent || (x[3] + 16) * kh * kw > kMaxExtent ||
        (y[3] + 16) * kh * kw > kMaxExtent || x[1] * x[2] > kMaxExtent || (x[0] + 31) * x[1] * x[2] > kMaxExtent || y[1] * y[2] > kMaxExtent ||
        (x[0] + 31) * y[1] * y[2] > kMaxExtent)
        return refuse("it is too large for one GEMM");
    // y's size along an axis is the convolution's: the filter's places in x and its padding, a stride apart.
    const auto fits = [](uint64_t size, uint64_t side, int32_t stride, int32_t before, int32_t after, uint64_t out) {
        const uint64_t padded = size + static_cast<uint64_t>(before) + static_cast<uint64_t>(after);
        return padded >= side && out == (padded - side) / static_cast<uint64_t>(stride) + 1;
    };
    if (filter[3] != x[3] || filter[0] != y[3] || y[0] != x[0] || !fits(x[1], kh, spatial.stride_h, spatial.pre_padding_h, spatial.post_padding_h, y[1]) ||
        !fits(x[2], kw, spatial.stride_w, spatial.pre_padding_w, spatial.post_padding_w, y[2]))
        return refuse("its tensors do not fit together");
    if (!isValueDType(first_dtype) || !isValueDType(second_dtype) || !isValueDType(output_dtype))
        return refuse("its tensors are not FP32, FP16 or BF16");
    const auto half = [](int32_t padding, uint64_t side) { return static_cast<uint64_t>(padding) == side / 2; };
    const bool same = spatial.stride_h == 1 && spatial.stride_w == 1 && kh % 2 == 1 && kw % 2 == 1 && half(spatial.pre_padding_h, kh) &&
                      half(spatial.post_padding_h, kh) && half(spatial.pre_padding_w, kw) && half(spatial.post_padding_w, kw);
    if (same) {
        if (kh / 2 > x[1] || kw / 2 > x[2]) return refuse("its filter reaches farther than the image's side");
    } else {
        if (pass == Fp8ConvolutionPass::INPUT_GRADIENT)
            return refuse("it is an input gradient, and its stride is not 1 or its padding not half the odd filter's side all around");
        if (static_cast<uint64_t>(spatial.pre_padding_h) >= kh || static_cast<uint64_t>(spatial.pre_padding_w) >= kw)
            return refuse("its padding is a filter's side or more");
        const char* why = nullptr;
        if (!Fp8UnfoldStore::axisPlan(static_cast<uint32_t>(x[1]), static_cast<uint32_t>(kh), static_cast<uint32_t>(spatial.stride_h),
                                      static_cast<uint32_t>(spatial.pre_padding_h), static_cast<uint32_t>(y[1]), &why)
                 .has_value() ||
            !Fp8UnfoldStore::axisPlan(static_cast<uint32_t>(x[2]), static_cast<uint32_t>(kw), static_cast<uint32_t>(spatial.stride_w),
                                      static_cast<uint32_t>(spatial.pre_padding_w), static_cast<uint32_t>(y[2]), &why)
                 .has_value())
            return refuse(why);
    }
    Fp8ConvolutionSpec spec;
    spec.pass = pass;
    spec.images = x[0];
    spec.height = static_cast<uint32_t>(x[1]);
    spec.width = static_cast<uint32_t>(x[2]);
    spec.channels_in = static_cast<uint32_t>(x[3]);
    spec.channels_out = static_cast<uint32_t>(y[3]);
    spec.kernel_height = static_cast<uint32_t>(kh);
    spec.kernel_width = static_cast<uint32_t>(kw);
    if (!same) {
        spec.stride_height = static_cast<uint32_t>(spatial.stride_h);
        spec.stride_width = static_cast<uint32_t>(spatial.stride_w);
        spec.padding_height = static_cast<uint32_t>(spatial.pre_padding_h);
        spec.padding_width = static_cast<uint32_t>(spatial.pre_padding_w);
        spec.out_height = static_cast<uint32_t>(y[1]);
        spec.out_width = static_cast<uint32_t>(y[2]);
    }
    (pass == Fp8ConvolutionPass::INPUT_GRADIENT ? spec.filter_dtype : spec.x_dtype) = first_dtype;
    (pass == Fp8ConvolutionPass::FORWARD ? spec.filter_dtype : spec.y_dtype) = second_dtype;
    (pass == Fp8ConvolutionPass::FORWARD ? spec.y_dtype : pass == Fp8ConvolutionPass::INPUT_GRADIENT ? spec.dx_dtype : spec.dw_dtype) = output_dtype;
    return spec;
}

Fp8ConvolutionTensors fp8ConvolutionTensors(Fp8ConvolutionPass pass, const Tensor& first, const Tensor& second, const Tensor& output) {
    Fp8ConvolutionTensors tensors;
    switch (pass) {
        case Fp8ConvolutionPass::FORWARD:
            tensors.x = first;
            tensors.filter = second;
            tensors.y = output;
            break;
        case Fp8ConvolutionPass::INPUT_GRADIENT:
            tensors.filter = first;
            tensors.y = second;
            tensors.dx = output;
            break;
        case Fp8ConvolutionPass::FILTER_GRADIENT:
            tensors.x = first;
            tensors.y = second;
            tensors.dw = output;
            break;
        case Fp8ConvolutionPass::GRADIENTS:
            throw std::invalid_argument("FP8 convolution: the two gradients have five tensors.");
    }
    return tensors;
}

std::optional<Fp8ConvolutionSpec> fp8GradientsSpec(const Fp8ConvolutionSpec& input_gradient, const Fp8ConvolutionSpec& filter_gradient) {
    if (input_gradient.pass != Fp8ConvolutionPass::INPUT_GRADIENT || filter_gradient.pass != Fp8ConvolutionPass::FILTER_GRADIENT) return std::nullopt;
    Fp8ConvolutionSpec spec = input_gradient;
    spec.pass = Fp8ConvolutionPass::GRADIENTS;
    spec.x_dtype = filter_gradient.x_dtype;
    spec.dw_dtype = filter_gradient.dw_dtype;
    // The rest is the same in both, or they are not of one convolution.
    Fp8ConvolutionSpec other = spec;
    other.pass = filter_gradient.pass;
    other.filter_dtype = filter_gradient.filter_dtype;
    other.dx_dtype = filter_gradient.dx_dtype;
    if (!(other == filter_gradient)) return std::nullopt;
    return spec;
}

bool deviceRunsFp8BlockScales(int device_num) { return CublasMatrixMultiply::deviceRunsFp8Gemms(device_num); }

Fp8Convolution::Store Fp8Convolution::images(
    const char* what, Tensor Fp8ConvolutionTensors::* from, bool along_rows, bool along_columns, bool columns_planes) const {
    const bool of_x = from == &Fp8ConvolutionTensors::x;
    const uint32_t channels = of_x ? spec_.channels_in : spec_.channels_out;
    const DataType dtype = of_x ? spec_.x_dtype : spec_.y_dtype;
    Store launch;
    launch.what = what;
    launch.from = from;
    const bool same = spec_.same();
    if (same && spec_.taps() == 1) {
        Fp8BlockStore::Spec store;
        store.input_dtype = dtype;
        store.columns = channels;
        if (along_rows) store.along_rows = spec_.fp8_dtype;
        if (along_columns) store.along_columns = spec_.fp8_dtype;
        const uint64_t rows = launch.count = spec_.xPositions();
        if (along_rows) launch.along_rows = Matrix{rows, channels, Fp8BlockStore::alongRowsScaleBytes(store, rows)};
        if (along_columns) launch.along_columns = Matrix{rows, channels, Fp8BlockStore::alongColumnsScaleBytes(store, rows)};
        launch.store = std::make_unique<Fp8BlockStoreKernel>(store, device_num_);
        return launch;
    }
    Fp8UnfoldStore::Spec store;
    store.input_dtype = dtype;
    store.channels = channels;
    if (same || of_x) {
        store.height = spec_.height;
        store.width = spec_.width;
        store.kernel_height = spec_.kernel_height;
        store.kernel_width = spec_.kernel_width;
        store.stride_height = spec_.stride_height;
        store.stride_width = spec_.stride_width;
        store.padding_height = spec_.padding_height;
        store.padding_width = spec_.padding_width;
        store.out_height = spec_.out_height;
        store.out_width = spec_.out_width;
    } else {
        // dY of a convolution that is not "same": itself, its rows in the order of x's planes.
        if (along_rows || columns_planes) throw std::invalid_argument("FP8 convolution: only a \"same\" convolution's dY has planes.");
        store.height = spec_.outHeight();
        store.width = spec_.outWidth();
        store.kernel_height = store.kernel_width = 1;
    }
    if (along_rows) store.along_rows = spec_.fp8_dtype;
    if (along_columns) store.along_columns = spec_.fp8_dtype;
    store.columns_unfolded = columns_planes;
    const uint64_t images = launch.count = spec_.images;
    if (along_rows)
        launch.along_rows = Matrix{Fp8UnfoldStore::alongRowsRows(store, images), store.rowsColumns(), Fp8UnfoldStore::alongRowsScaleBytes(store, images)};
    if (along_columns)
        launch.along_columns =
            Matrix{Fp8UnfoldStore::alongColumnsRows(store, images), store.columnsColumns(), Fp8UnfoldStore::alongColumnsScaleBytes(store, images)};
    launch.scratch_bytes = Fp8UnfoldStore::scratchBytes(store, images);
    launch.unfold = std::make_unique<Fp8UnfoldStoreKernel>(store, device_num_);
    return launch;
}

Fp8Convolution::Store Fp8Convolution::filter(bool mirrored) const {
    Store launch;
    launch.from = &Fp8ConvolutionTensors::filter;
    launch.count = spec_.channels_out;
    if (mirrored && spec_.taps() > 1) {
        // Its outputs are images of 1 x taps positions; the positions first, reversed, then the outputs: [taps * C_out, C_in].
        Fp8UnfoldStore::Spec store;
        store.input_dtype = spec_.filter_dtype;
        store.height = 1;
        store.width = spec_.taps();
        store.channels = spec_.channels_in;
        store.kernel_height = store.kernel_width = 1;
        store.along_columns = spec_.fp8_dtype;
        store.columns_unfolded = false;
        store.reversed = true;
        launch.what = "mirrored filter";
        launch.along_columns = Matrix{
            Fp8UnfoldStore::alongColumnsRows(store, launch.count), store.columnsColumns(), Fp8UnfoldStore::alongColumnsScaleBytes(store, launch.count)};
        launch.scratch_bytes = Fp8UnfoldStore::scratchBytes(store, launch.count);
        launch.unfold = std::make_unique<Fp8UnfoldStoreKernel>(store, device_num_);
        return launch;
    }
    // A forward whose x goes through the unfold multiplies planes as wide as the channels' next multiple of 32
    // (Fp8UnfoldStoreSource.h). Where that is wider than the channels, the filter's taps are laid out as wide by the same
    // kernel: its outputs are images of kh x kw positions, a row an image.
    if (!mirrored && !(spec_.same() && spec_.taps() == 1) && spec_.channels_in % Fp8UnfoldStore::kTile != 0) {
        Fp8UnfoldStore::Spec store;
        store.input_dtype = spec_.filter_dtype;
        store.height = spec_.kernel_height;
        store.width = spec_.kernel_width;
        store.channels = spec_.channels_in;
        store.kernel_height = store.kernel_width = 1;
        store.along_rows = spec_.fp8_dtype;
        store.rows_by_image = true;
        launch.what = "filter, a tap as wide as a plane";
        launch.along_rows =
            Matrix{Fp8UnfoldStore::alongRowsRows(store, launch.count), store.rowsColumns(), Fp8UnfoldStore::alongRowsScaleBytes(store, launch.count)};
        launch.scratch_bytes = Fp8UnfoldStore::scratchBytes(store, launch.count);
        launch.unfold = std::make_unique<Fp8UnfoldStoreKernel>(store, device_num_);
        return launch;
    }
    Fp8BlockStore::Spec store;
    store.input_dtype = spec_.filter_dtype;
    store.columns = static_cast<uint64_t>(spec_.taps()) * spec_.channels_in;
    (mirrored ? store.along_columns : store.along_rows) = spec_.fp8_dtype;
    launch.what = "filter";
    if (mirrored)
        launch.along_columns = Matrix{launch.count, store.columns, Fp8BlockStore::alongColumnsScaleBytes(store, launch.count)};
    else
        launch.along_rows = Matrix{launch.count, store.columns, Fp8BlockStore::alongRowsScaleBytes(store, launch.count)};
    launch.store = std::make_unique<Fp8BlockStoreKernel>(store, device_num_);
    return launch;
}

Fp8Convolution::Gemm Fp8Convolution::gemm(const Matrix& a,
                                          const Matrix& b,
                                          bool transpose_a,
                                          bool transpose_b,
                                          DataType output,
                                          Tensor Fp8ConvolutionTensors::* to,
                                          uint64_t output_address) const {
    const auto types = CublasMatrixMultiply::MatmulDataTypes::fp8BlockScaled(spec_.fp8_dtype, spec_.fp8_dtype, output);
    CublasMatrixMultiply& gemms = CublasMatrixMultiply::instance();
    const int rows_a = gemmDimension(a.rows), columns_a = gemmDimension(a.columns);
    const int rows_b = gemmDimension(b.rows), columns_b = gemmDimension(b.columns);
    const int columns_d = transpose_b ? rows_b : columns_b;
    CublasOperandAlignment alignment;
    alignment.c = alignment.d = CublasOperandAlignment::of(output_address);
    // Its operands are in the scratch, written just before it: the same memory every time, in L2 as far as they fit. (Chosen
    // on cold ones through patch 2441, the GEMM of a forward at 28x28x128 took 28.8 us in one run and 34.7 in another.)
    const CublasOperandReuse reuse{.a = true, .b = true};
    gemms.chooseOptimalGemmKernel(device_num_, rows_a, columns_a, rows_b, columns_b, columns_a, columns_b, columns_d, columns_d, transpose_a,
                                  transpose_b, false, types, false, alignment, reuse);
    Gemm gemm;
    gemm.kernel = gemms.materializeSelectedGemmKernel(device_num_, rows_a, columns_a, rows_b, columns_b, columns_a, columns_b, columns_d, columns_d,
                                                      transpose_a, transpose_b, false, types, true, CublasStridedBatchConfig::single(), alignment, reuse);
    gemm.a = &a;
    gemm.b = &b;
    gemm.to = to;
    return gemm;
}

Fp8Convolution::Fp8Convolution(const Fp8ConvolutionSpec& spec, int device_num, uint64_t output_address) : spec_(spec), device_num_(device_num) {
    if (!deviceRunsFp8BlockScales(device_num)) throw std::invalid_argument("FP8 convolution: the GPU's GEMMs take no block scales.");
    if (!spec_.same() && spec_.writesDx())
        throw std::invalid_argument("FP8 convolution: the input gradient of a convolution that is strided, or not padded by half its filter's side.");
    using Tensors = Fp8ConvolutionTensors;
    if (spec_.readsFilter()) filter_store_ = filter(/*mirrored=*/!spec_.forward());
    if (spec_.forward()) {
        images_store_ = images("x's planes", &Tensors::x, true, false, false);
        first_gemm_ = gemm(images_store_->along_rows.value(), filter_store_->along_rows.value(), false, true, spec_.y_dtype, &Tensors::y, output_address);
    } else {
        images_store_ = images(!spec_.writesDw() ? "dY's planes" : spec_.writesDx() ? "dY's planes and dY" : "dY", &Tensors::y, spec_.writesDx(),
                               spec_.writesDw(), /*columns_planes=*/false);
    }
    if (spec_.writesDx())
        first_gemm_ = gemm(images_store_->along_rows.value(), filter_store_->along_columns.value(), false, false, spec_.dx_dtype, &Tensors::dx, output_address);
    if (spec_.writesDw()) {
        x_store_ = images("x's planes", &Tensors::x, false, true, /*columns_planes=*/true);
        dw_gemm_ = gemm(images_store_->along_columns.value(), x_store_->along_columns.value(), true, false, spec_.dw_dtype, &Tensors::dw, output_address);
    }

    // The GEMMs' workspace first: cuBLASLt's is handed over as a tensor, and the scratch is that one.
    Spans spans;
    uint64_t workspace = 0;
    for (const std::optional<Gemm>* gemm : {&first_gemm_, &dw_gemm_})
        if (gemm->has_value()) workspace = std::max<uint64_t>(workspace, gemm->value().kernel.getWorkspaceSizeInBytes(device_num_));
    (void)spans.take(workspace);
    const auto place = [&](Matrix& matrix) {
        matrix.values_offset = spans.take(matrix.rows * matrix.columns);
        matrix.scales_offset = spans.take(matrix.scale_bytes);
    };
    if (filter_store_.has_value()) place(filter_store_->along_rows.has_value() ? *filter_store_->along_rows : *filter_store_->along_columns);
    if (images_store_->along_columns.has_value()) place(*images_store_->along_columns);
    // Two sets of planes take turns: the first is read by the first GEMM alone, before x's are stored for the second.
    Matrix turns;
    for (const Matrix* planes : {images_store_->along_rows.has_value() ? &*images_store_->along_rows : nullptr, x_store_.has_value() ? &*x_store_->along_columns : nullptr}) {
        if (planes == nullptr) continue;
        turns.rows = std::max(turns.rows, planes->rows * planes->columns);
        turns.scale_bytes = std::max(turns.scale_bytes, planes->scale_bytes);
    }
    turns.columns = 1;
    place(turns);
    for (Matrix* planes : {images_store_->along_rows.has_value() ? &*images_store_->along_rows : nullptr, x_store_.has_value() ? &*x_store_->along_columns : nullptr}) {
        if (planes == nullptr) continue;
        planes->values_offset = turns.values_offset;
        planes->scales_offset = turns.scales_offset;
    }
    // One store is done with its own scratch before the next begins.
    uint64_t store_scratch = 0;
    for (const std::optional<Store>* store : {&filter_store_, &images_store_, &x_store_})
        if (store->has_value()) store_scratch = std::max(store_scratch, store->value().scratch_bytes);
    store_scratch_offset_ = spans.take(store_scratch);
    scratch_bytes_ = spans.bytes();
}

Fp8Convolution::~Fp8Convolution() = default;

void Fp8Convolution::launch(const Store& store, const Fp8ConvolutionTensors& tensors, uint8_t* scratch, Stream& stream) const {
    const void* const from = (tensors.*store.from).getMemPtr<void>();
    const auto fill = [&](auto& addresses) {
        if (store.along_rows.has_value()) {
            addresses.along_rows = scratch + store.along_rows->values_offset;
            addresses.along_rows_scales = scratch + store.along_rows->scales_offset;
        }
        if (store.along_columns.has_value()) {
            addresses.along_columns = scratch + store.along_columns->values_offset;
            addresses.along_columns_scales = scratch + store.along_columns->scales_offset;
        }
    };
    if (store.unfold) {
        Fp8UnfoldStoreKernel::Addresses addresses;
        addresses.x = from;
        fill(addresses);
        addresses.scratch = scratch + store_scratch_offset_;
        store.unfold->launch(addresses, store.count, stream);
        return;
    }
    Fp8BlockStoreKernel::Addresses addresses;
    addresses.z = from;
    fill(addresses);
    store.store->launch(addresses, store.count, stream);
}

const Fp8Convolution::Matrix& Fp8Convolution::filterMatrix() const {
    return filter_store_->along_rows.has_value() ? *filter_store_->along_rows : *filter_store_->along_columns;
}

// The filter's matrix kept: its values, then its scales on the next 256 bytes; then, where an unfold stores it, that
// kernel's scratch on the next.
uint64_t Fp8Convolution::keptFilterBytes() const {
    if (!filter_store_.has_value()) return 0;
    const Matrix& matrix = filterMatrix();
    if (filter_store_->unfold) return keptScratchOffset(matrix.rows * matrix.columns, matrix.scale_bytes) + filter_store_->scratch_bytes;
    return keptScalesOffset(matrix.rows * matrix.columns) + matrix.scale_bytes;
}

void Fp8Convolution::keepFilter(const Tensor& filter, const Tensor& kept_filter, Stream& stream) const {
    if (!spec_.forward()) throw std::invalid_argument("FP8 convolution: only a forward's filter is kept.");
    const Matrix& matrix = filterMatrix();
    requireDirectKernelTensor(filter, device_num_, spec_.filter_dtype, static_cast<uint64_t>(spec_.taps()) * spec_.channels_in * spec_.channels_out,
                              "filter of an FP8 convolution");
    requireDirectKernelTensor(kept_filter, device_num_, DataType::UINT8, keptFilterBytes(), "kept filter of an FP8 convolution");
    uint8_t* const at = const_cast<uint8_t*>(kept_filter.getMemPtr<uint8_t>());
    if (filter_store_->unfold) {
        // A forward's: along rows.
        Fp8UnfoldStoreKernel::Addresses addresses;
        addresses.x = filter.getMemPtr<void>();
        addresses.along_rows = at;
        addresses.along_rows_scales = at + keptScalesOffset(matrix.rows * matrix.columns);
        addresses.scratch = at + keptScratchOffset(matrix.rows * matrix.columns, matrix.scale_bytes);
        filter_store_->unfold->launch(addresses, filter_store_->count, stream);
        return;
    }
    Fp8BlockStoreKernel::Addresses addresses;
    addresses.z = filter.getMemPtr<void>();
    const bool along_rows = filter_store_->along_rows.has_value();
    (along_rows ? addresses.along_rows : addresses.along_columns) = at;
    (along_rows ? addresses.along_rows_scales : addresses.along_columns_scales) = at + keptScalesOffset(matrix.rows * matrix.columns);
    filter_store_->store->launch(addresses, filter_store_->count, stream);
}

void Fp8Convolution::launch(
    const Gemm& gemm, const Fp8ConvolutionTensors& tensors, const Tensor& scratch, Stream& stream, const Tensor* kept_b) const {
    const uint8_t* const at = scratch.getMemPtr<uint8_t>();
    const uint64_t b_bytes = gemm.b->rows * gemm.b->columns;
    const TensorSpan a(scratch, gemm.a->values_offset, gemm.a->rows * gemm.a->columns);
    const TensorSpan b = kept_b != nullptr ? TensorSpan(*kept_b, 0, b_bytes) : TensorSpan(scratch, gemm.b->values_offset, b_bytes);
    const uint8_t* const b_scales = kept_b != nullptr ? kept_b->getMemPtr<uint8_t>() + keptScalesOffset(b_bytes) : at + gemm.b->scales_offset;
    const TensorSpan d(tensors.*gemm.to);
    gemm.kernel.requireOperandAlignment(a, b, d, d);
    const float alpha = 1.0f, beta = 0.0f;
    // run() has checked the tensors and the scratch (the GEMMs' workspace included): the launch only submits, setting the
    // scale pointers only where they moved (CublasKernel::holdFp8Scales).
    const cublasStatus_t status =
        gemm.kernel.launchUncheckedPrevalidated(a, b, d, d, scratch, &alpha, &beta, stream, CublasScalarPointerMode::Host,
                                                CublasMatrixMultiply::Fp8MatmulScales::blocks(at + gemm.a->scales_offset, b_scales));
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("FP8 convolution: cuBLASLt refused the GEMM, status " + std::to_string(static_cast<int>(status)) + ".");
}

void Fp8Convolution::run(const Fp8ConvolutionTensors& tensors, const Tensor& scratch, Stream& stream, const Tensor* kept_filter) const {
    if (kept_filter != nullptr) {
        if (!spec_.forward()) throw std::invalid_argument("FP8 convolution: only a forward's filter is kept.");
        requireDirectKernelTensor(*kept_filter, device_num_, DataType::UINT8, keptFilterBytes(), "kept filter of an FP8 convolution");
    }
    const uint64_t x = spec_.xPositions() * spec_.channels_in, y = spec_.yPositions() * spec_.channels_out;
    const uint64_t weights = static_cast<uint64_t>(spec_.taps()) * spec_.channels_in * spec_.channels_out;
    if (spec_.readsX()) requireDirectKernelTensor(tensors.x, device_num_, spec_.x_dtype, x, "x of an FP8 convolution");
    if (spec_.readsFilter()) requireDirectKernelTensor(tensors.filter, device_num_, spec_.filter_dtype, weights, "filter of an FP8 convolution");
    requireDirectKernelTensor(tensors.y, device_num_, spec_.y_dtype, y, "y of an FP8 convolution");
    if (spec_.writesDx()) requireDirectKernelTensor(tensors.dx, device_num_, spec_.dx_dtype, x, "dX of an FP8 convolution");
    if (spec_.writesDw()) requireDirectKernelTensor(tensors.dw, device_num_, spec_.dw_dtype, weights, "dW of an FP8 convolution");
    requireDirectKernelTensor(scratch, device_num_, DataType::UINT8, scratch_bytes_, "scratch of an FP8 convolution");
    uint8_t* const at = const_cast<uint8_t*>(scratch.getMemPtr<uint8_t>());

    // Each set of planes right before the GEMM that reads it: that is what the cache has then just taken.
    if (filter_store_.has_value() && kept_filter == nullptr) launch(*filter_store_, tensors, at, stream);
    launch(*images_store_, tensors, at, stream);
    if (first_gemm_.has_value()) launch(*first_gemm_, tensors, scratch, stream, kept_filter);
    if (x_store_.has_value()) launch(*x_store_, tensors, at, stream);
    if (dw_gemm_.has_value()) launch(*dw_gemm_, tensors, scratch, stream);
}

std::string Fp8Convolution::describe() const {
    std::string text = "fp8 convolution " + std::string(fp8ConvolutionPassName(spec_.pass)) + ":";
    const auto add = [&](const std::optional<Store>& store) {
        if (!store.has_value()) return;
        text += std::string(" ") + store->what;
        for (const std::optional<Matrix>* matrix : {&store->along_rows, &store->along_columns})
            if (matrix->has_value()) text += " [" + std::to_string(matrix->value().rows) + ", " + std::to_string(matrix->value().columns) + "]";
        text += ",";
    };
    add(filter_store_);
    add(images_store_);
    if (first_gemm_.has_value()) text += dw_gemm_.has_value() ? " GEMM," : " GEMM";
    add(x_store_);
    if (dw_gemm_.has_value()) text += " GEMM";
    return text;
}

}  // namespace ThorImplementation

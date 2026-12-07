#include "Utilities/Expression/RaggedMixConv1d.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "DeepLearning/Implementation/Tensor/TensorSpan.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"

namespace ThorImplementation {
namespace {

const float kOne = 1.0f;
const float kZero = 0.0f;

uint64_t elementBytes(DataType dtype) { return TensorDescriptor::getArraySizeInBytes(1, dtype); }

// Where the next segment of a scratch buffer starts after one that ends at `end`: 128 bytes of padding past the
// segment, as every Thor tensor has, then the next multiple of 256, the alignment of a tensor's start.
uint64_t nextSegment(uint64_t end) { return (end + 128 + 255) / 256 * 256; }

void validate(const RaggedMixConv1dSpec& spec) {
    const auto fail = [](const std::string& what) { throw std::invalid_argument("Ragged mix conv1d: " + what); };
    if (spec.dtype != DataType::FP16 && spec.dtype != DataType::BF16 && spec.dtype != DataType::FP32) fail("the values are FP16, BF16 or FP32.");
    if (spec.output_dtype != DataType::FP16 && spec.output_dtype != DataType::BF16 && spec.output_dtype != DataType::FP32)
        fail("the output is FP16, BF16 or FP32.");
    if (spec.capacity == 0 || spec.capacity > static_cast<uint64_t>(std::numeric_limits<int>::max())) fail("the capacity is 1 ... 2^31 - 1 rows.");
    if (spec.groups == 0 || spec.input_channels == 0 || spec.output_channels == 0 || spec.input_channels % spec.groups != 0 ||
        spec.output_channels % spec.groups != 0)
        fail("groups divides both channel counts, which are not 0.");
    if (spec.kernel_width == 0 || spec.kernel_width > DirectConv1d::kMaxFoldKernelWidth) fail("the kernel width is 1 ... the widest fold's.");
    if (spec.dilation == 0 || static_cast<uint64_t>(spec.pre_padding) > static_cast<uint64_t>(spec.dilation) * (spec.kernel_width - 1))
        fail("pre_padding is 0 ... dilation * (kernel_width - 1).");
    // The filter and the planes are addressed by cuBLASLt with int dimensions.
    const uint64_t most = static_cast<uint64_t>(std::numeric_limits<int>::max());
    if (spec.input_channels > most || spec.output_channels > most / spec.kernel_width) fail("the filter is too wide for a GEMM.");
}

// One group's shapes: cg input channels, m output channels, n = R * m filter columns.
struct Shape {
    int groups, c_in, cg, m, n;
    explicit Shape(const RaggedMixConv1dSpec& spec)
        : groups(static_cast<int>(spec.groups)),
          c_in(static_cast<int>(spec.input_channels)),
          cg(static_cast<int>(spec.input_channels / spec.groups)),
          m(static_cast<int>(spec.output_channels / spec.groups)),
          n(static_cast<int>(spec.kernel_width) * m) {}
};

enum class Form { PLANES, INPUT_GRADIENT, FILTER_GRADIENT };

// The GEMM of one chunk of `taps` taps on `rows` packed rows; with groups, the batch of the groups' GEMMs over
// column blocks of the packed operands. The filter operand is a column window of each group's [cg, n] matrix: the
// window's first element is chunk_taps * m elements times the chunk's index past the filter's, so the pointer is as
// aligned as that step.
// chunk_taps 0: the whole filter (one chunk), whose operands are whole tensors.
CublasKernel selectGemm(const RaggedMixConv1dSpec& spec, int device_num, Form form, uint64_t rows64, uint32_t taps, uint32_t chunk_taps) {
    const Shape s(spec);
    const int rows = static_cast<int>(rows64);
    const int cols = static_cast<int>(taps) * s.m;  // a chunk's plane columns a group
    int rows_a = rows, cols_a = s.cg, rows_b = s.cg, cols_b = cols, ld_a = s.c_in, ld_b = s.n, ld_d = s.groups * cols;
    bool transpose_a = false, transpose_b = false;
    CublasStridedBatchConfig batch = CublasStridedBatchConfig::single();
    CublasOperandAlignment alignment;
    // What is the same memory on every launch, for the contest (CublasOperandReuse). The planes and their gradient are
    // the scratch's, written and read by every chunk and every run. x, and dX which every chunk after the first adds
    // to, are one tensor for the chunks of a run: reused where there is more than one. The filter's and dW's windows
    // are another part of their tensor each chunk.
    const bool several_chunks = chunk_taps != 0;
    CublasOperandReuse reuse;
    const uint32_t window_alignment =
        chunk_taps == 0 ? CublasOperandAlignment::MAX_BYTES
                        : CublasOperandAlignment::of(static_cast<uint64_t>(chunk_taps) * static_cast<uint64_t>(s.m) * elementBytes(spec.dtype));
    const int64_t group_matrix = static_cast<int64_t>(s.cg) * s.n;
    if (form == Form::PLANES) {
        // P[:, j cols ...] = X[:, j cg ...] x W_j[:, window]
        alignment.b = window_alignment;
        reuse.a = several_chunks;
        reuse.d = true;
        if (s.groups > 1) batch = CublasStridedBatchConfig::strided(s.groups, s.cg, group_matrix, cols, cols);
    } else if (form == Form::INPUT_GRADIENT) {
        // dX[:, j cg ...] (+)= dP[:, j cols ...] x W_j[:, window]^T
        cols_a = cols;
        ld_a = s.groups * cols;
        transpose_b = true;
        ld_d = s.c_in;
        alignment.b = window_alignment;
        reuse.a = true;
        reuse.c = reuse.d = several_chunks;
        if (s.groups > 1) batch = CublasStridedBatchConfig::strided(s.groups, cols, group_matrix, s.cg, s.cg);
    } else {
        // dW_j[:, window] = X[:, j cg ...]^T x dP[:, j cols ...]
        rows_b = rows;
        ld_b = s.groups * cols;
        transpose_a = true;
        ld_d = s.n;
        alignment.c = alignment.d = window_alignment;
        reuse.a = several_chunks;
        reuse.b = true;
        if (s.groups > 1) batch = CublasStridedBatchConfig::strided(s.groups, s.cg, cols, group_matrix, group_matrix);
    }
    const CublasMatrixMultiply::MatmulDataTypes types =
        spec.gemm_compute_dtype.has_value()
            ? CublasMatrixMultiply::MatmulDataTypes(spec.dtype, spec.dtype, spec.dtype, spec.dtype, spec.gemm_compute_dtype.value())
            : CublasMatrixMultiply::MatmulDataTypes(spec.dtype, spec.dtype, spec.dtype, spec.dtype);
    if (spec.cold_gemm_contests) reuse = CublasOperandReuse{};
    CublasMatrixMultiply& cublas = CublasMatrixMultiply::instance();
    if (batch.isBatched()) {
        cublas.chooseOptimalStridedBatchedGemmKernel(device_num, rows_a, cols_a, rows_b, cols_b, ld_a, ld_b, ld_d, ld_d, transpose_a, transpose_b, false,
                                                     types, batch, false, alignment, reuse);
    } else {
        cublas.chooseOptimalGemmKernel(device_num, rows_a, cols_a, rows_b, cols_b, ld_a, ld_b, ld_d, ld_d, transpose_a, transpose_b, false, types, false,
                                       alignment, reuse);
    }
    return cublas.materializeSelectedGemmKernel(device_num, rows_a, cols_a, rows_b, cols_b, ld_a, ld_b, ld_d, ld_d, transpose_a, transpose_b, false,
                                                types, true, batch, alignment, reuse);
}

// The fold of one chunk, before its role's fields; whole: the whole fold, of a bucket that is one chunk.
DirectConv1d::RaggedForwardSpec chunkFoldSpec(const RaggedMixConv1dSpec& spec, uint32_t taps, bool whole = false) {
    DirectConv1d::RaggedForwardSpec fold;
    fold.input_dtype = spec.dtype;
    fold.filter_dtype = spec.dtype;
    fold.output_dtype = spec.output_dtype;
    fold.offsets_dtype = spec.offsets_dtype;
    fold.channels = spec.output_channels;
    fold.kernel_width = taps;
    fold.dilation = spec.dilation;
    fold.pre_padding = spec.pre_padding;
    fold.epilogue = spec.epilogue;
    fold.fold = true;
    fold.tap_chunk = !whole;
    if (spec.groups > 1) fold.fold_group_channels = spec.output_channels / spec.groups;
    return fold;
}

std::vector<uint64_t> bucketRows(const RaggedMixConv1dSpec& spec) { return makeRaggedMatmulCapacityBuckets(spec.capacity); }

// How a bucket of `rows` rows cuts the taps.
MixConv1dChunks chunksFor(const RaggedMixConv1dSpec& spec, uint64_t rows) {
    if (spec.chunk_taps != 0) return mixConv1dChunksOf(spec.kernel_width, spec.chunk_taps);
    return mixConv1dChunks(rows, spec.output_channels, spec.kernel_width, elementBytes(spec.dtype), spec.plane_cap_bytes);
}

size_t selectBucket(const std::vector<uint64_t>& bucket_rows, uint64_t active_values) {
    const uint64_t rows = active_values == 0 ? bucket_rows.front() : chooseRaggedMatmulCapacityBucket(active_values, bucket_rows);
    const auto at = std::lower_bound(bucket_rows.begin(), bucket_rows.end(), rows);
    if (at == bucket_rows.end() || *at != rows || rows < active_values) throw std::runtime_error("Ragged mix conv1d: no row bucket holds the active values.");
    return static_cast<size_t>(at - bucket_rows.begin());
}

void requireTensor(const Tensor& tensor, int device_num, DataType dtype, const std::vector<uint64_t>& dims, const char* what) {
    if (!tensor.isInitialized()) throw std::invalid_argument(std::string("Ragged mix conv1d: ") + what + " is not initialized.");
    const TensorPlacement placement = tensor.getPlacement();
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU || static_cast<int>(placement.getDeviceNum()) != device_num)
        throw std::invalid_argument(std::string("Ragged mix conv1d: ") + what + " is not on the convolution's GPU.");
    if (tensor.getDataType() != dtype) throw std::invalid_argument(std::string("Ragged mix conv1d: ") + what + " has the wrong dtype.");
    if (tensor.getDimensions() != dims) throw std::invalid_argument(std::string("Ragged mix conv1d: ") + what + " has the wrong dimensions.");
}

void requireScratch(const Tensor& scratch, int device_num, uint64_t bytes) {
    if (bytes == 0) return;
    if (!scratch.isInitialized()) throw std::invalid_argument("Ragged mix conv1d: scratch is not initialized.");
    const TensorPlacement placement = scratch.getPlacement();
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU || static_cast<int>(placement.getDeviceNum()) != device_num)
        throw std::invalid_argument("Ragged mix conv1d: scratch is not on the convolution's GPU.");
    if (scratch.getDataType() != DataType::UINT8 || scratch.getTotalNumElements() < bytes)
        throw std::invalid_argument("Ragged mix conv1d: scratch is a UINT8 tensor of at least scratchBytes() bytes.");
    if (!scratch.isAligned(256)) throw std::invalid_argument("Ragged mix conv1d: scratch must be 256-byte aligned.");
}

// The rows of a [capacity, columns] tensor between the active ones and the bucket's, zeroed.
void zeroTail(const Tensor& tensor, uint64_t columns, uint64_t active_values, uint64_t bucket_rows, Stream& stream) {
    if (bucket_rows <= active_values) return;
    Tensor target = tensor;
    target.memsetElementsAsync(stream, 0, active_values * columns, (bucket_rows - active_values) * columns);
}

void launchGemm(CublasKernel& kernel, const TensorSpan& a, const TensorSpan& b, const TensorSpan& d, const Tensor& scratch, const float* beta,
                Stream& stream) {
    if (kernel.launchUncheckedPrevalidated(a, b, d, d, scratch.isInitialized() ? std::optional<Tensor>(scratch) : std::nullopt, &kOne, beta, stream) !=
        CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Ragged mix conv1d: a cuBLASLt GEMM failed.");
    }
}

}  // namespace

MixConv1dChunks mixConv1dChunks(uint64_t bucket_rows, uint64_t output_channels, uint32_t kernel_width, uint64_t element_bytes,
                                uint64_t plane_cap_bytes) {
    if (bucket_rows == 0 || output_channels == 0 || kernel_width == 0 || element_bytes == 0)
        throw std::invalid_argument("mixConv1dChunks: rows, channels, kernel width and element bytes are not 0.");
    if (bucket_rows > std::numeric_limits<uint64_t>::max() / output_channels ||
        bucket_rows * output_channels > std::numeric_limits<uint64_t>::max() / element_bytes)
        throw std::invalid_argument("mixConv1dChunks: one tap's planes overflow.");
    MixConv1dChunks cut;
    if (plane_cap_bytes == 0) {
        cut.chunk_taps = cut.last_taps = kernel_width;
        return cut;
    }
    const uint64_t tap_bytes = bucket_rows * output_channels * element_bytes;
    const uint64_t most = std::clamp<uint64_t>(plane_cap_bytes / tap_bytes, 1, kernel_width);  // the taps the cap holds
    cut.chunks = static_cast<uint32_t>((kernel_width + most - 1) / most);
    cut.chunk_taps = (kernel_width + cut.chunks - 1) / cut.chunks;
    cut.last_taps = kernel_width - (cut.chunks - 1) * cut.chunk_taps;
    return cut;
}

MixConv1dChunks mixConv1dChunksOf(uint32_t kernel_width, uint32_t chunk_taps) {
    if (kernel_width == 0 || chunk_taps == 0) throw std::invalid_argument("mixConv1dChunksOf: the kernel width and the chunk's taps are not 0.");
    MixConv1dChunks cut;
    cut.chunk_taps = std::min(chunk_taps, kernel_width);
    cut.chunks = (kernel_width + cut.chunk_taps - 1) / cut.chunk_taps;
    cut.last_taps = kernel_width - (cut.chunks - 1) * cut.chunk_taps;
    return cut;
}

uint64_t mixConv1dPlaneCapBytes(uint64_t l2_bytes, bool backward, uint64_t channels_per_group) {
    if (backward && channels_per_group >= kMixConv1dBackwardChunkGroupChannels) return 0;
    return l2_bytes / 2;
}

namespace {
// Half of L2 as tests set it; -1: the device's own.
std::atomic<int64_t> plane_cap_bytes_for_tests{-1};
}  // namespace

void setMixConv1dPlaneCapBytesForTests(std::optional<uint64_t> bytes) {
    plane_cap_bytes_for_tests.store(bytes.has_value() ? static_cast<int64_t>(std::min<uint64_t>(bytes.value(), uint64_t{1} << 61)) : -1);
}

uint64_t mixConv1dPlaneCapBytes(int device_num, bool backward, uint64_t channels_per_group) {
    if (const int64_t half = plane_cap_bytes_for_tests.load(); half >= 0) {
        return mixConv1dPlaneCapBytes(static_cast<uint64_t>(half) * 2, backward, channels_per_group);
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device_num) != cudaSuccess) throw std::runtime_error("mixConv1dPlaneCapBytes: no properties for the device.");
    return mixConv1dPlaneCapBytes(properties.l2CacheSize > 0 ? static_cast<uint64_t>(properties.l2CacheSize) : 0, backward, channels_per_group);
}

// ---- forward

namespace {
enum FoldRole { kFirst = 0, kMiddle = 1, kLast = 2 };
}

RaggedMixConv1dForward::RaggedMixConv1dForward(const RaggedMixConv1dSpec& spec, bool keep_preactivation, int device_num)
    : spec_(spec), keep_preactivation_(keep_preactivation), device_num_(device_num), bucket_rows_((validate(spec), bucketRows(spec))) {
    const uint64_t eb = elementBytes(spec_.dtype);
    const auto foldFor = [&](uint32_t taps, int role, bool running_sum) {
        // One chunk is the whole fold; the last chunk of several starts from a sum.
        const bool whole = role == kLast && !running_sum;
        const std::pair<uint32_t, int> key{taps, role * 2 + (running_sum ? 1 : 0)};
        auto found = folds_.find(key);
        if (found != folds_.end()) return found->second;
        DirectConv1d::RaggedForwardSpec fold = chunkFoldSpec(spec_, taps, whole);
        fold.running_sum = running_sum;
        if (role == kLast) {
            fold.keep_preactivation = keep_preactivation_;
        } else {
            // Its output is the running sum.
            fold.output_dtype = DataType::FP32;
            fold.epilogue = DirectConv1d::Epilogue::none();
        }
        auto kernel = std::make_shared<RaggedDirectConv1dForward>(fold, device_num_);
        folds_.emplace(key, kernel);
        return kernel;
    };

    uint64_t workspace_bytes = 0, planes_bytes = 0;
    buckets_.reserve(bucket_rows_.size());
    for (const uint64_t rows : bucket_rows_) {
        Bucket bucket;
        bucket.rows = rows;
        bucket.chunks = chunksFor(spec_, rows);
        const MixConv1dChunks& cut = bucket.chunks;
        bucket.last_gemm.emplace(selectGemm(spec_, device_num_, Form::PLANES, rows, cut.last_taps, cut.chunks > 1 ? cut.chunk_taps : 0));
        workspace_bytes = std::max<uint64_t>(workspace_bytes, bucket.last_gemm->getWorkspaceSizeInBytes(device_num_));
        bucket.last = foldFor(cut.last_taps, kLast, cut.chunks > 1);
        if (cut.chunks > 1) {
            bucket.whole_gemm.emplace(selectGemm(spec_, device_num_, Form::PLANES, rows, cut.chunk_taps, cut.chunk_taps));
            workspace_bytes = std::max<uint64_t>(workspace_bytes, bucket.whole_gemm->getWorkspaceSizeInBytes(device_num_));
            bucket.first = foldFor(cut.chunk_taps, kFirst, false);
        }
        if (cut.chunks > 2) bucket.middle = foldFor(cut.chunk_taps, kMiddle, true);
        planes_bytes = std::max<uint64_t>(planes_bytes, rows * cut.chunk_taps * spec_.output_channels * eb);
        buckets_.push_back(std::move(bucket));
    }
    // cuBLASLt's workspace first (it is addressed as the scratch tensor itself), then the planes, then the sum.
    planes_offset_ = workspace_bytes == 0 ? 0 : nextSegment(workspace_bytes);
    // The running sum, where some bucket has more than one chunk.
    bool chunked = false;
    for (const Bucket& bucket : buckets_) chunked = chunked || bucket.chunks.chunks > 1;
    sum_offset_ = chunked ? nextSegment(planes_offset_ + planes_bytes) : planes_offset_ + planes_bytes;
    scratch_bytes_ = sum_offset_ + (chunked ? spec_.capacity * spec_.output_channels * sizeof(float) : 0);
}

std::vector<RaggedMixConv1dBucket> RaggedMixConv1dForward::buckets() const {
    std::vector<RaggedMixConv1dBucket> result;
    for (const Bucket& bucket : buckets_) result.push_back(RaggedMixConv1dBucket{bucket.rows, bucket.chunks});
    return result;
}

RaggedMixConv1dBucket RaggedMixConv1dForward::bucketFor(uint64_t active_values) const {
    const Bucket& bucket = buckets_[selectBucket(bucket_rows_, active_values)];
    return RaggedMixConv1dBucket{bucket.rows, bucket.chunks};
}

namespace {
void describeGemm(std::string& out, const char* name, std::optional<CublasKernel>& kernel, int device_num) {
    if (!kernel.has_value()) return;
    if (!out.empty()) out += " | ";
    out += name;
    out += ": ";
    out += kernel->toString(device_num);
}
}  // namespace

std::string RaggedMixConv1dForward::gemmDescription(uint64_t active_values) const {
    Bucket& bucket = buckets_[selectBucket(bucket_rows_, active_values)];
    std::string out;
    describeGemm(out, "whole chunks", bucket.whole_gemm, device_num_);
    describeGemm(out, "last chunk", bucket.last_gemm, device_num_);
    return out;
}

void RaggedMixConv1dForward::run(const Tensor& x,
                                 const Tensor& offsets,
                                 const Tensor& filter,
                                 const std::vector<Tensor>& channel_operands,
                                 Tensor& y,
                                 Tensor* preactivation,
                                 const Tensor& scratch,
                                 uint64_t active_values,
                                 uint64_t num_rows,
                                 Stream& stream) const {
    if (active_values > spec_.capacity) throw std::invalid_argument("Ragged mix conv1d: more active values than the capacity.");
    if (keep_preactivation_ != (preactivation != nullptr))
        throw std::invalid_argument("Ragged mix conv1d: a pre-activation is passed exactly when the convolution keeps one.");
    const Shape s(spec_);
    requireTensor(x, device_num_, spec_.dtype, {spec_.capacity, spec_.input_channels}, "x");
    requireTensor(filter, device_num_, spec_.dtype, {spec_.input_channels, static_cast<uint64_t>(s.n)}, "the filter");
    requireTensor(y, device_num_, spec_.output_dtype, {spec_.capacity, spec_.output_channels}, "y");
    requireScratch(scratch, device_num_, scratch_bytes_);
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Ragged mix conv1d: the stream is on another GPU.");
    if (active_values == 0) return;

    Bucket& bucket = buckets_[selectBucket(bucket_rows_, active_values)];
    const MixConv1dChunks& cut = bucket.chunks;
    const uint64_t eb = elementBytes(spec_.dtype);
    if (spec_.zero_input_tail) zeroTail(x, spec_.input_channels, active_values, bucket.rows, stream);

    const uint64_t filter_elements = spec_.input_channels * static_cast<uint64_t>(s.n);
    const TensorSpan sum = cut.chunks > 1 ? TensorSpan(scratch, sum_offset_, spec_.capacity * spec_.output_channels * sizeof(float)) : TensorSpan();
    static const std::vector<Tensor> no_operands;
    for (uint32_t j = 0; j < cut.chunks; ++j) {
        const bool is_last = j + 1 == cut.chunks;
        const uint32_t taps = cut.tapsOf(j), first_tap = cut.firstTapOf(j);
        const uint64_t window_offset = static_cast<uint64_t>(first_tap) * static_cast<uint64_t>(s.m);
        const TensorSpan planes(scratch, planes_offset_, bucket.rows * taps * spec_.output_channels * eb);
        // The rows past the active ones are zero in X, so they are zero in the planes; the fold reads the active ones.
        launchGemm(is_last ? *bucket.last_gemm : *bucket.whole_gemm, x, TensorSpan(filter, window_offset, filter_elements - window_offset), planes,
                   scratch, &kZero, stream);
        if (cut.chunks == 1) {
            if (preactivation != nullptr) {
                bucket.last->runKeeping(planes, offsets, channel_operands, y, *preactivation, active_values, num_rows, stream);
            } else {
                bucket.last->run(planes, offsets, Tensor(), channel_operands, y, active_values, num_rows, stream);
            }
        } else if (is_last) {
            bucket.last->runChunk(planes, offsets, sum, channel_operands, y, preactivation, first_tap, active_values, num_rows, stream);
        } else {
            (j == 0 ? *bucket.first : *bucket.middle).runChunk(planes, offsets, sum, no_operands, sum, nullptr, first_tap, active_values, num_rows, stream);
        }
    }
}

// ---- backward

RaggedMixConv1dBackward::RaggedMixConv1dBackward(const RaggedMixConv1dSpec& spec, const Gradients& gradients, int device_num)
    : spec_(spec), gradients_(gradients), device_num_(device_num), bucket_rows_((validate(spec), bucketRows(spec))) {
    if (!gradients_.input && !gradients_.filter && !gradients_.bias) throw std::invalid_argument("Ragged mix conv1d: a backward computes a gradient.");
    const uint64_t eb = elementBytes(spec_.dtype);
    const auto unfoldFor = [&](uint32_t taps, bool bias, bool whole) {
        const std::pair<uint32_t, int> key{taps, (bias ? 1 : 0) + (whole ? 2 : 0)};
        auto found = unfolds_.find(key);
        if (found != unfolds_.end()) return found->second;
        DirectConv1d::RaggedUnfoldSpec unfold;
        unfold.fold = chunkFoldSpec(spec_, taps, whole);
        unfold.derivative_from = gradients_.derivative_from;
        unfold.bias_gradient = bias;
        unfold.bias_gradient_dtype = gradients_.bias_dtype;
        auto kernel = std::make_shared<RaggedDirectConv1dUnfold>(unfold, device_num_);
        unfolds_.emplace(key, kernel);
        return kernel;
    };

    uint64_t workspace_bytes = 0, planes_bytes = 0, sums_elements = 0;
    buckets_.reserve(bucket_rows_.size());
    for (const uint64_t rows : bucket_rows_) {
        Bucket bucket;
        bucket.rows = rows;
        bucket.chunks = chunksFor(spec_, rows);
        const MixConv1dChunks& cut = bucket.chunks;
        const auto select = [&](std::optional<CublasKernel>& kernel, Form form, uint32_t taps) {
            kernel.emplace(selectGemm(spec_, device_num_, form, rows, taps, cut.chunks > 1 ? cut.chunk_taps : 0));
            workspace_bytes = std::max<uint64_t>(workspace_bytes, kernel->getWorkspaceSizeInBytes(device_num_));
        };
        if (gradients_.input) select(bucket.last_dx, Form::INPUT_GRADIENT, cut.last_taps);
        if (gradients_.filter) select(bucket.last_dw, Form::FILTER_GRADIENT, cut.last_taps);
        if (cut.chunks > 1) {
            if (gradients_.input) select(bucket.whole_dx, Form::INPUT_GRADIENT, cut.chunk_taps);
            if (gradients_.filter) select(bucket.whole_dw, Form::FILTER_GRADIENT, cut.chunk_taps);
        }
        // The first chunk's unfold reduces dBias; the others store the planes' gradient alone.
        if (cut.chunks == 1) {
            bucket.first = bucket.last = unfoldFor(cut.last_taps, gradients_.bias, true);
        } else {
            bucket.first = unfoldFor(cut.chunk_taps, gradients_.bias, false);
            bucket.last = unfoldFor(cut.last_taps, false, false);
            if (cut.chunks > 2) bucket.middle = unfoldFor(cut.chunk_taps, false, false);
        }
        bias_gradient_ = bucket.first->biasGradient();
        takes_derivative_ = bucket.first->takesDerivative();
        sums_elements = std::max<uint64_t>(sums_elements, bucket.first->maxScratchElements());
        planes_bytes = std::max<uint64_t>(planes_bytes, rows * cut.chunk_taps * spec_.output_channels * eb);
        buckets_.push_back(std::move(bucket));
    }
    planes_offset_ = workspace_bytes == 0 ? 0 : nextSegment(workspace_bytes);
    sums_bytes_ = sums_elements * sizeof(float);
    sums_offset_ = nextSegment(planes_offset_ + planes_bytes);
    scratch_bytes_ = sums_offset_ + sums_bytes_;
}

std::vector<RaggedMixConv1dBucket> RaggedMixConv1dBackward::buckets() const {
    std::vector<RaggedMixConv1dBucket> result;
    for (const Bucket& bucket : buckets_) result.push_back(RaggedMixConv1dBucket{bucket.rows, bucket.chunks});
    return result;
}

RaggedMixConv1dBucket RaggedMixConv1dBackward::bucketFor(uint64_t active_values) const {
    const Bucket& bucket = buckets_[selectBucket(bucket_rows_, active_values)];
    return RaggedMixConv1dBucket{bucket.rows, bucket.chunks};
}

std::string RaggedMixConv1dBackward::gemmDescription(uint64_t active_values) const {
    Bucket& bucket = buckets_[selectBucket(bucket_rows_, active_values)];
    std::string out;
    describeGemm(out, "dX whole chunks", bucket.whole_dx, device_num_);
    describeGemm(out, "dX last chunk", bucket.last_dx, device_num_);
    describeGemm(out, "dW whole chunks", bucket.whole_dw, device_num_);
    describeGemm(out, "dW last chunk", bucket.last_dw, device_num_);
    return out;
}

void RaggedMixConv1dBackward::run(const Tensor& derivative_at,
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
                                  Stream& stream) const {
    if (active_values > spec_.capacity) throw std::invalid_argument("Ragged mix conv1d: more active values than the capacity.");
    if (gradients_.input != (dx != nullptr) || gradients_.filter != (dw != nullptr) || bias_gradient_ != (dbias != nullptr))
        throw std::invalid_argument("Ragged mix conv1d: the gradient tensors passed are exactly the ones the backward computes.");
    const Shape s(spec_);
    const std::vector<uint64_t> output_dims = {spec_.capacity, spec_.output_channels};
    const std::vector<uint64_t> filter_dims = {spec_.input_channels, static_cast<uint64_t>(s.n)};
    requireTensor(dy, device_num_, spec_.output_dtype, output_dims, "dy");
    if (takes_derivative_) requireTensor(derivative_at, device_num_, spec_.output_dtype, output_dims, "what the derivative is taken at");
    if (gradients_.filter) requireTensor(x, device_num_, spec_.dtype, {spec_.capacity, spec_.input_channels}, "x");
    if (gradients_.input) {
        requireTensor(filter, device_num_, spec_.dtype, filter_dims, "the filter");
        requireTensor(*dx, device_num_, spec_.dtype, {spec_.capacity, spec_.input_channels}, "dx");
    }
    if (gradients_.filter) requireTensor(*dw, device_num_, spec_.dtype, filter_dims, "dw");
    if (bias_gradient_) requireTensor(*dbias, device_num_, gradients_.bias_dtype, {spec_.output_channels}, "dbias");
    requireScratch(scratch, device_num_, scratch_bytes_);
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Ragged mix conv1d: the stream is on another GPU.");
    if (active_values == 0) {
        // No value: the parameters' gradients are zero.
        if (gradients_.filter) dw->memsetElementsAsync(stream, 0, 0, dw->getTotalNumElements());
        if (bias_gradient_) dbias->memsetElementsAsync(stream, 0, 0, dbias->getTotalNumElements());
        return;
    }

    Bucket& bucket = buckets_[selectBucket(bucket_rows_, active_values)];
    const MixConv1dChunks& cut = bucket.chunks;
    const uint64_t eb = elementBytes(spec_.dtype);
    if (spec_.zero_input_tail && gradients_.filter) zeroTail(x, spec_.input_channels, active_values, bucket.rows, stream);

    const uint64_t filter_elements = spec_.input_channels * static_cast<uint64_t>(s.n);
    const TensorSpan sums = sums_bytes_ > 0 ? TensorSpan(scratch, sums_offset_, sums_bytes_) : TensorSpan();
    Tensor no_dbias;
    for (uint32_t j = 0; j < cut.chunks; ++j) {
        const bool is_last = j + 1 == cut.chunks;
        const uint32_t taps = cut.tapsOf(j), first_tap = cut.firstTapOf(j);
        const uint64_t window_offset = static_cast<uint64_t>(first_tap) * static_cast<uint64_t>(s.m);
        const uint64_t plane_columns = static_cast<uint64_t>(taps) * spec_.output_channels;
        const TensorSpan planes(scratch, planes_offset_, bucket.rows * plane_columns * eb);
        RaggedDirectConv1dUnfold& unfold = j == 0 ? *bucket.first : is_last ? *bucket.last : *bucket.middle;
        unfold.run(derivative_at, dy, offsets, channel_operands, planes, j == 0 && bias_gradient_ ? *dbias : no_dbias, sums, active_values, num_rows,
                   stream, first_tap);
        if (!gradients_.input && !gradients_.filter) break;  // dBias alone is the first chunk's
        // The GEMMs take the bucket's rows: the planes' gradient past the active values is zero.
        if (bucket.rows > active_values) {
            Tensor bytes = scratch;
            bytes.memsetElementsAsync(stream, 0, planes_offset_ + active_values * plane_columns * eb, (bucket.rows - active_values) * plane_columns * eb);
        }
        if (gradients_.input) {
            launchGemm(is_last ? *bucket.last_dx : *bucket.whole_dx, planes, TensorSpan(filter, window_offset, filter_elements - window_offset), *dx,
                       scratch, j == 0 ? &kZero : &kOne, stream);
        }
        if (gradients_.filter) {
            launchGemm(is_last ? *bucket.last_dw : *bucket.whole_dw, x, planes, TensorSpan(*dw, window_offset, filter_elements - window_offset), scratch,
                       &kZero, stream);
        }
    }
}

}  // namespace ThorImplementation

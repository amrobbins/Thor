#include "Utilities/Expression/ReduceMinMaxBackwardKernel.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/DataTypeConversions/ElementConverter.h"

namespace ThorImplementation {
namespace {

struct ReduceMinMaxBackwardMeta {
    uint32_t input_rank = 0;
    uint32_t reduction_rank = 0;
    const uint64_t* input_dims = nullptr;
    const uint64_t* input_strides = nullptr;
    const uint64_t* reduced_axes = nullptr;
    const uint64_t* visible_strides_by_full_axis = nullptr;
    const uint64_t* output_dims_by_full_axis = nullptr;  // 1 on a reduced axis, the input's extent otherwise
};

static std::vector<uint64_t> normalizeAxes(std::vector<uint64_t> axes) {
    std::sort(axes.begin(), axes.end());
    axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
    return axes;
}

template <typename T>
__device__ inline float reduceBwToFloat(T v);

template <>
__device__ inline float reduceBwToFloat<float>(float v) {
    return v;
}

template <>
__device__ inline float reduceBwToFloat<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ inline float reduceBwToFloat<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ inline float reduceBwToFloat<__nv_fp8_e4m3>(__nv_fp8_e4m3 v) {
    return __half2float(__half(v));
}

template <>
__device__ inline float reduceBwToFloat<__nv_fp8_e5m2>(__nv_fp8_e5m2 v) {
    return __half2float(__half(v));
}

static std::vector<uint64_t> computeVisibleOutputDims(const std::vector<uint64_t>& input_dims,
                                                      const std::vector<uint64_t>& reduction_axes,
                                                      const std::vector<uint64_t>& squeeze_axes,
                                                      std::vector<uint32_t>& full_to_visible_axis) {
    std::vector<uint64_t> unsqueezed = input_dims;
    for (uint64_t axis : reduction_axes) {
        if (axis >= unsqueezed.size()) {
            throw std::runtime_error("Reduction axis out of range in computeVisibleOutputDims.");
        }
        unsqueezed[axis] = 1;
    }

    full_to_visible_axis.assign(input_dims.size(), UINT32_MAX);

    if (squeeze_axes.empty()) {
        std::vector<uint64_t> visible = unsqueezed;
        for (uint32_t axis = 0, vis = 0; axis < unsqueezed.size(); ++axis, ++vis) {
            full_to_visible_axis[axis] = vis;
        }
        return visible;
    }

    std::vector<uint64_t> normalized_squeeze = normalizeAxes(squeeze_axes);
    const bool squeeze_all_singletons = normalized_squeeze.size() == 1 && normalized_squeeze[0] == UINT64_MAX;

    std::vector<uint64_t> visible;
    visible.reserve(unsqueezed.size());

    uint32_t vis_axis = 0;
    size_t squeeze_i = 0;
    for (uint32_t axis = 0; axis < unsqueezed.size(); ++axis) {
        const bool should_squeeze = squeeze_all_singletons
                                        ? (unsqueezed[axis] == 1)
                                        : (squeeze_i < normalized_squeeze.size() && normalized_squeeze[squeeze_i] == axis);
        if (should_squeeze) {
            if (unsqueezed[axis] != 1) {
                throw std::runtime_error("Squeezed axis must be singleton in computeVisibleOutputDims.");
            }
            if (!squeeze_all_singletons && squeeze_i < normalized_squeeze.size() && normalized_squeeze[squeeze_i] == axis) {
                ++squeeze_i;
            }
            continue;
        }

        visible.push_back(unsqueezed[axis]);
        full_to_visible_axis[axis] = vis_axis++;
    }

    if (!squeeze_all_singletons && squeeze_i != normalized_squeeze.size()) {
        throw std::runtime_error("Squeeze axis out of range in computeVisibleOutputDims.");
    }

    return visible;
}

template <typename GradT, typename OutT>
__global__ void reduceMinMaxBackwardScatterKernel(
    const GradT* grad_output, const uint32_t* arg_indices, OutT* grad_input, ReduceMinMaxBackwardMeta meta, uint64_t output_numel) {
    // Grid-stride: the launch caps the grid, so one thread may own several outputs.
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < output_numel; idx += stride) {
        uint64_t tmp = idx;
        uint64_t base_input_offset = 0;
        uint64_t grad_output_offset = 0;
        for (uint64_t axis = meta.input_rank; axis-- > 0;) {
            const uint64_t output_dim = meta.output_dims_by_full_axis[axis];
            const uint64_t coord = tmp % output_dim;
            tmp /= output_dim;
            base_input_offset += coord * meta.input_strides[axis];
            grad_output_offset += coord * meta.visible_strides_by_full_axis[axis];
        }

        uint32_t local_index = arg_indices[idx];
        uint64_t winner_offset = base_input_offset;
        for (uint64_t red_i = meta.reduction_rank; red_i-- > 0;) {
            const uint64_t axis = meta.reduced_axes[red_i];
            const uint32_t dim = static_cast<uint32_t>(meta.input_dims[axis]);
            const uint64_t coord = local_index % dim;
            local_index /= dim;
            winner_offset += coord * meta.input_strides[axis];
        }

        const float grad_value = reduceBwToFloat<GradT>(grad_output[grad_output_offset]);
        grad_input[winner_offset] = ThorLowPrecision::castToStorage<OutT>(grad_value);
    }
}

template <typename GradT, typename OutT>
void launchTypedReduceMinMaxBackwardScatter(const void* grad_output,
                                            const uint32_t* arg_indices,
                                            void* grad_input,
                                            const ReduceMinMaxBackwardMeta& meta,
                                            uint64_t output_numel,
                                            cudaStream_t stream) {
    if (output_numel == 0) {
        return;
    }

    constexpr uint32_t threads_per_block = 256;
    constexpr uint64_t max_blocks = 4096;
    const uint64_t required_blocks = (output_numel + threads_per_block - 1) / threads_per_block;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(required_blocks, max_blocks));
    reduceMinMaxBackwardScatterKernel<GradT, OutT><<<blocks, threads_per_block, 0, stream>>>(
        static_cast<const GradT*>(grad_output), arg_indices, static_cast<OutT*>(grad_input), meta, output_numel);
    CUDA_CHECK(cudaGetLastError());
}

// The whole gradient in one pass, for an input that reads [outer, K, inner] with K the reduced run: element
// (o, k, j) is its output's upstream gradient when k is that output's winner and zero otherwise. Each thread writes 16
// bytes of the gradient in one aligned store; a winner and its gradient are loaded once per output the thread touches
// (once per packet when inner is 1 and K spans it). One division pair per thread places it; the rest is carries.
template <typename GradT, typename OutT, typename IndexT>
__global__ void __launch_bounds__(256) reduceMinMaxBackwardFusedKernel(
    const GradT* grad_output, const uint32_t* winners, OutT* grad_input, uint64_t input_numel, IndexT reduction_size, IndexT inner) {
    constexpr int E = 16 / static_cast<int>(sizeof(OutT));
    const uint64_t first = (static_cast<uint64_t>(blockIdx.x) * 256 + threadIdx.x) * E;
    if (first >= input_numel) {
        return;
    }
    const int count = input_numel - first < static_cast<uint64_t>(E) ? static_cast<int>(input_numel - first) : E;

    const IndexT position = static_cast<IndexT>(first);
    const IndexT run = position / inner;
    IndexT j = position - run * inner;
    IndexT k = run % reduction_size;
    IndexT out = (run / reduction_size) * inner + j;

    const OutT zero = ThorLowPrecision::castToStorage<OutT>(0.0f);
    IndexT loaded = ~IndexT{0};
    uint32_t winner = 0;
    OutT gradient = zero;
    alignas(16) OutT packet[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        if (e < count) {
            if (out != loaded) {
                winner = winners[out];
                gradient = ThorLowPrecision::castToStorage<OutT>(reduceBwToFloat<GradT>(grad_output[out]));
                loaded = out;
            }
            packet[e] = winner == static_cast<uint32_t>(k) ? gradient : zero;
            ++j;
            ++out;
            if (j == inner) {
                j = 0;
                ++k;
                if (k == reduction_size) {
                    k = 0;
                } else {
                    out -= inner;
                }
            }
        }
    }

    if (count == E) {
        storeConvertBytes<16>(grad_input + first, packet);
    } else {
        // At most one thread per launch: the elements past the last whole packet.
#pragma unroll 1
        for (int e = 0; e < count; ++e) {
            grad_input[first + e] = packet[e];
        }
    }
}

template <typename GradT, typename OutT>
void launchTypedReduceMinMaxBackwardFused(const void* grad_output,
                                          const uint32_t* arg_indices,
                                          void* grad_input,
                                          const ReduceMinMaxBackwardScatterPlan& plan,
                                          cudaStream_t stream) {
    constexpr uint64_t elements_per_thread = 16 / sizeof(OutT);
    const uint64_t threads = (plan.input_numel + elements_per_thread - 1) / elements_per_thread;
    const uint64_t blocks = (threads + 255) / 256;
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Reduce-min/max backward gradient is too large for one launch.");
    }
    if (plan.input_numel <= std::numeric_limits<uint32_t>::max()) {
        reduceMinMaxBackwardFusedKernel<GradT, OutT, uint32_t><<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
            static_cast<const GradT*>(grad_output),
            arg_indices,
            static_cast<OutT*>(grad_input),
            plan.input_numel,
            static_cast<uint32_t>(plan.reduction_size),
            static_cast<uint32_t>(plan.inner_numel));
    } else {
        reduceMinMaxBackwardFusedKernel<GradT, OutT, uint64_t><<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
            static_cast<const GradT*>(grad_output),
            arg_indices,
            static_cast<OutT*>(grad_input),
            plan.input_numel,
            plan.reduction_size,
            plan.inner_numel);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename GradT>
void dispatchReduceMinMaxBackwardFusedOutput(const void* grad_output,
                                             const uint32_t* arg_indices,
                                             void* grad_input,
                                             const ReduceMinMaxBackwardScatterPlan& plan,
                                             DataType grad_input_dtype,
                                             cudaStream_t stream) {
    switch (grad_input_dtype) {
        case DataType::FP32:
            launchTypedReduceMinMaxBackwardFused<GradT, float>(grad_output, arg_indices, grad_input, plan, stream);
            break;
        case DataType::FP16:
            launchTypedReduceMinMaxBackwardFused<GradT, __half>(grad_output, arg_indices, grad_input, plan, stream);
            break;
        case DataType::BF16:
            launchTypedReduceMinMaxBackwardFused<GradT, __nv_bfloat16>(grad_output, arg_indices, grad_input, plan, stream);
            break;
        case DataType::FP8_E4M3:
            launchTypedReduceMinMaxBackwardFused<GradT, __nv_fp8_e4m3>(grad_output, arg_indices, grad_input, plan, stream);
            break;
        case DataType::FP8_E5M2:
            launchTypedReduceMinMaxBackwardFused<GradT, __nv_fp8_e5m2>(grad_output, arg_indices, grad_input, plan, stream);
            break;
        default:
            throw std::runtime_error("launchReduceMinMaxBackwardFused received unsupported grad-input dtype.");
    }
}

template <typename GradT>
void dispatchReduceMinMaxBackwardScatterOutput(const void* grad_output,
                                               const uint32_t* arg_indices,
                                               void* grad_input,
                                               const ReduceMinMaxBackwardMeta& meta,
                                               uint64_t output_numel,
                                               DataType grad_input_dtype,
                                               cudaStream_t stream) {
    switch (grad_input_dtype) {
        case DataType::FP32:
            launchTypedReduceMinMaxBackwardScatter<GradT, float>(grad_output, arg_indices, grad_input, meta, output_numel, stream);
            break;
        case DataType::FP16:
            launchTypedReduceMinMaxBackwardScatter<GradT, __half>(grad_output, arg_indices, grad_input, meta, output_numel, stream);
            break;
        case DataType::BF16:
            launchTypedReduceMinMaxBackwardScatter<GradT, __nv_bfloat16>(grad_output, arg_indices, grad_input, meta, output_numel, stream);
            break;
        case DataType::FP8_E4M3:
            launchTypedReduceMinMaxBackwardScatter<GradT, __nv_fp8_e4m3>(grad_output, arg_indices, grad_input, meta, output_numel, stream);
            break;
        case DataType::FP8_E5M2:
            launchTypedReduceMinMaxBackwardScatter<GradT, __nv_fp8_e5m2>(grad_output, arg_indices, grad_input, meta, output_numel, stream);
            break;
        default:
            throw std::runtime_error("launchReduceMinMaxBackwardScatter received unsupported grad-input dtype.");
    }
}

template <typename OffsetT, typename StorageT>
__global__ void segmentedReduceMinMaxBackwardActivePrefixZeroKernel(
    const OffsetT* offsets, uint64_t num_segments, StorageT* grad_input, uint64_t grad_input_numel, uint64_t elements_per_value) {
    const uint64_t max_active_values = grad_input_numel / elements_per_value;
    const uint64_t requested_active_values = static_cast<uint64_t>(offsets[num_segments]);
    const uint64_t active_values = requested_active_values < max_active_values ? requested_active_values : max_active_values;
    const uint64_t active_elements = active_values * elements_per_value;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < active_elements; index += stride) {
        grad_input[index] = ThorLowPrecision::castToStorage<StorageT>(0.0f);
    }
}

template <typename OffsetT, typename StorageT>
void launchTypedSegmentedReduceMinMaxBackwardActivePrefixZero(const void* segment_offsets,
                                                              uint64_t num_segments,
                                                              void* grad_input,
                                                              uint64_t grad_input_numel,
                                                              uint64_t elements_per_value,
                                                              cudaStream_t stream) {
    if (grad_input_numel == 0) {
        return;
    }
    constexpr uint32_t threads_per_block = 256;
    constexpr uint64_t max_blocks = 4096;
    const uint64_t required_blocks = (grad_input_numel + threads_per_block - 1) / threads_per_block;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(required_blocks, max_blocks));
    segmentedReduceMinMaxBackwardActivePrefixZeroKernel<OffsetT, StorageT>
        <<<blocks, threads_per_block, 0, stream>>>(static_cast<const OffsetT*>(segment_offsets),
                                                   num_segments,
                                                   static_cast<StorageT*>(grad_input),
                                                   grad_input_numel,
                                                   elements_per_value);
    CUDA_CHECK(cudaGetLastError());
}

template <typename OffsetT>
void dispatchSegmentedReduceMinMaxBackwardActivePrefixZeroStorage(const void* segment_offsets,
                                                                  uint64_t num_segments,
                                                                  void* grad_input,
                                                                  uint64_t grad_input_numel,
                                                                  uint64_t elements_per_value,
                                                                  DataType grad_input_dtype,
                                                                  cudaStream_t stream) {
    switch (grad_input_dtype) {
        case DataType::FP8_E4M3:
            launchTypedSegmentedReduceMinMaxBackwardActivePrefixZero<OffsetT, __nv_fp8_e4m3>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, stream);
            return;
        case DataType::FP8_E5M2:
            launchTypedSegmentedReduceMinMaxBackwardActivePrefixZero<OffsetT, __nv_fp8_e5m2>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, stream);
            return;
        case DataType::FP16:
            launchTypedSegmentedReduceMinMaxBackwardActivePrefixZero<OffsetT, __half>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, stream);
            return;
        case DataType::BF16:
            launchTypedSegmentedReduceMinMaxBackwardActivePrefixZero<OffsetT, __nv_bfloat16>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, stream);
            return;
        case DataType::FP32:
            launchTypedSegmentedReduceMinMaxBackwardActivePrefixZero<OffsetT, float>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, stream);
            return;
        case DataType::FP64:
            launchTypedSegmentedReduceMinMaxBackwardActivePrefixZero<OffsetT, double>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, stream);
            return;
        default:
            throw std::runtime_error("Segmented reduce-min/max backward active-prefix zero received unsupported dtype.");
    }
}

template <typename StorageT, typename IndexT>
__global__ void segmentedReduceMinMaxBackwardScatterKernel(
    const StorageT* grad_output, const IndexT* winner_indices, StorageT* grad_input, uint64_t output_numel, uint64_t grad_input_numel) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t output_index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; output_index < output_numel;
         output_index += stride) {
        const IndexT winner = winner_indices[output_index];
        if (winner == static_cast<IndexT>(~IndexT{0}) || static_cast<uint64_t>(winner) >= grad_input_numel) {
            continue;
        }
        grad_input[static_cast<uint64_t>(winner)] = grad_output[output_index];
    }
}

template <typename StorageT, typename IndexT>
void launchTypedSegmentedReduceMinMaxBackwardScatter(const void* grad_output,
                                                     const void* winner_indices,
                                                     void* grad_input,
                                                     uint64_t output_numel,
                                                     uint64_t grad_input_numel,
                                                     cudaStream_t stream) {
    if (output_numel == 0) {
        return;
    }
    constexpr uint32_t threads_per_block = 256;
    constexpr uint64_t max_blocks = 4096;
    const uint64_t required_blocks = (output_numel + threads_per_block - 1) / threads_per_block;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(required_blocks, max_blocks));
    segmentedReduceMinMaxBackwardScatterKernel<StorageT, IndexT>
        <<<blocks, threads_per_block, 0, stream>>>(static_cast<const StorageT*>(grad_output),
                                                   static_cast<const IndexT*>(winner_indices),
                                                   static_cast<StorageT*>(grad_input),
                                                   output_numel,
                                                   grad_input_numel);
    CUDA_CHECK(cudaGetLastError());
}

template <typename StorageT>
void dispatchSegmentedReduceMinMaxBackwardScatterIndex(const void* grad_output,
                                                       const void* winner_indices,
                                                       DataType winner_index_dtype,
                                                       void* grad_input,
                                                       uint64_t output_numel,
                                                       uint64_t grad_input_numel,
                                                       cudaStream_t stream) {
    switch (winner_index_dtype) {
        case DataType::UINT32:
            launchTypedSegmentedReduceMinMaxBackwardScatter<StorageT, uint32_t>(
                grad_output, winner_indices, grad_input, output_numel, grad_input_numel, stream);
            return;
        case DataType::UINT64:
            launchTypedSegmentedReduceMinMaxBackwardScatter<StorageT, uint64_t>(
                grad_output, winner_indices, grad_input, output_numel, grad_input_numel, stream);
            return;
        default:
            throw std::runtime_error("Segmented reduce-min/max backward winner indices must be UINT32 or UINT64.");
    }
}

// ---- Ragged (offset-segmented) min / max: the forward's values from its winners, and the one-pass gradient ----

// value[i] = the winner's input element, converted as the segmented VALUE reduction stores its FP32 result; a segment
// without rows (the sentinel index) gets the VALUE reduction's empty value (+inf for min, -inf for max, saturated for
// FP8). One output per thread, grid-stride: the reads are one element of the winner's row, which the ARG pass that
// produced the index has just read.
template <typename OutT>
__device__ __forceinline__ void storeSegmentedMinMaxValue(void* output, uint64_t index, float value) {
    static_cast<OutT*>(output)[index] = ThorLowPrecision::castToStorage<OutT>(value);
}

template <typename InT, typename IndexT>
__global__ void __launch_bounds__(256) segmentedMinMaxWinnerValuesKernel(
    const InT* input, const IndexT* winners, void* output, DataType output_dtype, uint64_t count, float empty_value) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const IndexT winner = winners[i];
        const float value = winner == static_cast<IndexT>(~IndexT{0}) ? empty_value : reduceBwToFloat<InT>(input[winner]);
        switch (output_dtype) {
            case DataType::FP8_E4M3:
                storeSegmentedMinMaxValue<__nv_fp8_e4m3>(output, i, value);
                break;
            case DataType::FP8_E5M2:
                storeSegmentedMinMaxValue<__nv_fp8_e5m2>(output, i, value);
                break;
            case DataType::FP16:
                storeSegmentedMinMaxValue<__half>(output, i, value);
                break;
            case DataType::BF16:
                storeSegmentedMinMaxValue<__nv_bfloat16>(output, i, value);
                break;
            default:
                storeSegmentedMinMaxValue<float>(output, i, value);
                break;
        }
    }
}

template <typename InT>
void dispatchSegmentedMinMaxWinnerValuesIndex(const void* input,
                                              const void* winners,
                                              DataType winner_index_dtype,
                                              void* output,
                                              DataType output_dtype,
                                              uint64_t count,
                                              float empty_value,
                                              cudaStream_t stream) {
    constexpr uint64_t threads_per_block = 256;
    constexpr uint64_t max_blocks = 4096;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>((count + threads_per_block - 1) / threads_per_block, max_blocks));
    if (winner_index_dtype == DataType::UINT32) {
        segmentedMinMaxWinnerValuesKernel<InT, uint32_t><<<blocks, threads_per_block, 0, stream>>>(
            static_cast<const InT*>(input), static_cast<const uint32_t*>(winners), output, output_dtype, count, empty_value);
    } else {
        segmentedMinMaxWinnerValuesKernel<InT, uint64_t><<<blocks, threads_per_block, 0, stream>>>(
            static_cast<const InT*>(input), static_cast<const uint64_t*>(winners), output, output_dtype, count, empty_value);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The largest b in [lo, segments) with offsets[b] <= row (offsets[0] = 0 and row < offsets[segments], so it exists and
// segment b holds the row: every segment between that starts at or before the row ends at or before it).
template <typename OffsetT>
__device__ __forceinline__ uint64_t raggedSegmentOfRow(const OffsetT* offsets, uint64_t lo, uint64_t segments, uint64_t row) {
    uint64_t hi = segments;  // offsets[hi] > row
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (static_cast<uint64_t>(offsets[mid]) <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// The whole active prefix [0, offsets[B] x D) of the packed gradient in one pass: element (row, c) of segment b is
// g[b, c] when the segment's winner for component c is this element (packed index row x D + c) and zero otherwise.
// Rows past offsets[B] (reserved capacity) are not written. Each thread writes 16 bytes in one aligned store; it finds
// its first row's segment by a binary search over the offsets (L1 / L2 resident) and steps to the next segment as its
// rows advance, a few segments linearly and then by search, so a run of empty segments costs a search, not a walk.
template <typename StorageT, typename IndexT, typename OffsetT>
__global__ void __launch_bounds__(256) segmentedReduceMinMaxBackwardFusedKernel(const StorageT* grad_output,
                                                                                const IndexT* winners,
                                                                                const OffsetT* offsets,
                                                                                StorageT* grad_input,
                                                                                uint64_t num_segments,
                                                                                uint64_t capacity_rows,
                                                                                uint64_t elements_per_value) {
    constexpr int E = 16 / static_cast<int>(sizeof(StorageT));
    const uint64_t requested_rows = static_cast<uint64_t>(offsets[num_segments]);
    const uint64_t active_rows = requested_rows < capacity_rows ? requested_rows : capacity_rows;
    const uint64_t active = active_rows * elements_per_value;
    const uint64_t first = (static_cast<uint64_t>(blockIdx.x) * 256 + threadIdx.x) * E;
    if (first >= active) {
        return;
    }
    const int count = active - first < static_cast<uint64_t>(E) ? static_cast<int>(active - first) : E;

    uint64_t row = first / elements_per_value;
    uint64_t component = first - row * elements_per_value;
    uint64_t segment = raggedSegmentOfRow(offsets, 0, num_segments, row);
    uint64_t segment_end = static_cast<uint64_t>(offsets[segment + 1]);

    const StorageT zero = ThorLowPrecision::castToStorage<StorageT>(0.0f);
    alignas(16) StorageT packet[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        if (e < count) {
            const uint64_t output_index = segment * elements_per_value + component;
            packet[e] = static_cast<uint64_t>(winners[output_index]) == first + e ? grad_output[output_index] : zero;
            if (++component == elements_per_value) {
                component = 0;
                if (++row == segment_end && row < active_rows) {
                    // The next segment holding `row`: usually the next one; past a few empty ones, search.
                    uint64_t next = segment + 1;
                    int steps = 0;
                    while (static_cast<uint64_t>(offsets[next + 1]) <= row && ++steps < 4) {
                        ++next;
                    }
                    if (static_cast<uint64_t>(offsets[next + 1]) <= row) {
                        next = raggedSegmentOfRow(offsets, next, num_segments, row);
                    }
                    segment = next;
                    segment_end = static_cast<uint64_t>(offsets[segment + 1]);
                }
            }
        }
    }

    if (count == E) {
        storeConvertBytes<16>(grad_input + first, packet);
    } else {
        // The thread holding the active prefix's end: only the active elements.
#pragma unroll 1
        for (int e = 0; e < count; ++e) {
            grad_input[first + e] = packet[e];
        }
    }
}

template <typename StorageT, typename IndexT, typename OffsetT>
void launchTypedSegmentedReduceMinMaxBackwardFused(const void* grad_output,
                                                   const void* winners,
                                                   const void* offsets,
                                                   void* grad_input,
                                                   uint64_t num_segments,
                                                   uint64_t capacity_rows,
                                                   uint64_t elements_per_value,
                                                   cudaStream_t stream) {
    constexpr uint64_t elements_per_thread = 16 / sizeof(StorageT);
    const uint64_t capacity = capacity_rows * elements_per_value;
    if (capacity == 0) {
        return;
    }
    const uint64_t blocks = ((capacity + elements_per_thread - 1) / elements_per_thread + 255) / 256;
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Segmented reduce-min/max backward gradient is too large for one launch.");
    }
    segmentedReduceMinMaxBackwardFusedKernel<StorageT, IndexT, OffsetT><<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
        static_cast<const StorageT*>(grad_output),
        static_cast<const IndexT*>(winners),
        static_cast<const OffsetT*>(offsets),
        static_cast<StorageT*>(grad_input),
        num_segments,
        capacity_rows,
        elements_per_value);
    CUDA_CHECK(cudaGetLastError());
}

template <typename StorageT, typename IndexT>
void dispatchSegmentedReduceMinMaxBackwardFusedOffsets(const void* grad_output,
                                                       const void* winners,
                                                       const void* offsets,
                                                       DataType offset_dtype,
                                                       void* grad_input,
                                                       uint64_t num_segments,
                                                       uint64_t capacity_rows,
                                                       uint64_t elements_per_value,
                                                       cudaStream_t stream) {
    if (offset_dtype == DataType::UINT32) {
        launchTypedSegmentedReduceMinMaxBackwardFused<StorageT, IndexT, uint32_t>(
            grad_output, winners, offsets, grad_input, num_segments, capacity_rows, elements_per_value, stream);
    } else {
        launchTypedSegmentedReduceMinMaxBackwardFused<StorageT, IndexT, uint64_t>(
            grad_output, winners, offsets, grad_input, num_segments, capacity_rows, elements_per_value, stream);
    }
}

template <typename StorageT>
void dispatchSegmentedReduceMinMaxBackwardFusedIndex(const void* grad_output,
                                                     const void* winners,
                                                     DataType winner_index_dtype,
                                                     const void* offsets,
                                                     DataType offset_dtype,
                                                     void* grad_input,
                                                     uint64_t num_segments,
                                                     uint64_t capacity_rows,
                                                     uint64_t elements_per_value,
                                                     cudaStream_t stream) {
    if (winner_index_dtype == DataType::UINT32) {
        dispatchSegmentedReduceMinMaxBackwardFusedOffsets<StorageT, uint32_t>(
            grad_output, winners, offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
    } else {
        dispatchSegmentedReduceMinMaxBackwardFusedOffsets<StorageT, uint64_t>(
            grad_output, winners, offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
    }
}

}  // namespace

ReduceMinMaxBackwardScatterPlan prepareReduceMinMaxBackwardScatter(const std::vector<uint64_t>& input_dims,
                                                                   const std::vector<uint64_t>& reduction_axes,
                                                                   const std::vector<uint64_t>& squeeze_axes,
                                                                   const TensorPlacement& placement,
                                                                   const Stream& stream) {
    if (input_dims.empty()) {
        throw std::runtime_error("Reduce-min/max backward scatter requires a non-empty input rank.");
    }
    if (input_dims.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("Reduce-min/max backward scatter rank exceeds the uint32 axis representation limit.");
    }
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU || placement.getDeviceNum() != stream.getGpuNum()) {
        throw std::runtime_error("Reduce-min/max backward scatter metadata must be stamped on the execution GPU.");
    }

    const std::vector<uint64_t> normalized_reduction_axes = normalizeAxes(reduction_axes);
    if (normalized_reduction_axes.empty()) {
        throw std::runtime_error("Reduce-min/max backward scatter requires at least one reduction axis.");
    }
    if (normalized_reduction_axes.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("Reduce-min/max backward scatter reduction rank exceeds uint32 limits.");
    }

    const uint32_t input_rank = static_cast<uint32_t>(input_dims.size());
    const uint32_t reduction_rank = static_cast<uint32_t>(normalized_reduction_axes.size());
    std::vector<uint64_t> input_strides(input_dims.size(), 1);
    for (uint64_t dim : input_dims) {
        if (dim == 0) {
            throw std::runtime_error("Reduce-min/max backward scatter does not support zero-sized dimensions.");
        }
    }
    for (int64_t axis = static_cast<int64_t>(input_dims.size()) - 2; axis >= 0; --axis) {
        const size_t index = static_cast<size_t>(axis);
        if (input_strides[index + 1] > std::numeric_limits<uint64_t>::max() / input_dims[index + 1]) {
            throw std::runtime_error("Reduce-min/max backward scatter input strides overflow uint64_t.");
        }
        input_strides[index] = input_strides[index + 1] * input_dims[index + 1];
    }

    for (uint64_t axis : normalized_reduction_axes) {
        if (axis >= input_dims.size()) {
            throw std::runtime_error("Reduction axis out of range in prepareReduceMinMaxBackwardScatter.");
        }
    }

    std::vector<uint32_t> full_to_visible_axis;
    const std::vector<uint64_t> visible_dims =
        computeVisibleOutputDims(input_dims, normalized_reduction_axes, squeeze_axes, full_to_visible_axis);
    std::vector<uint64_t> visible_strides(visible_dims.size(), 1);
    for (int64_t axis = static_cast<int64_t>(visible_dims.size()) - 2; axis >= 0; --axis) {
        const size_t index = static_cast<size_t>(axis);
        if (visible_strides[index + 1] > std::numeric_limits<uint64_t>::max() / visible_dims[index + 1]) {
            throw std::runtime_error("Reduce-min/max backward scatter visible strides overflow uint64_t.");
        }
        visible_strides[index] = visible_strides[index + 1] * visible_dims[index + 1];
    }

    std::vector<uint64_t> visible_strides_by_full_axis(input_dims.size(), 0);
    for (size_t axis = 0; axis < input_dims.size(); ++axis) {
        const uint32_t visible_axis = full_to_visible_axis[axis];
        visible_strides_by_full_axis[axis] = visible_axis == UINT32_MAX ? 0 : visible_strides[visible_axis];
    }

    std::vector<uint64_t> output_dims_by_full_axis(input_dims);
    for (uint64_t axis : normalized_reduction_axes) {
        output_dims_by_full_axis[axis] = 1;
    }
    uint64_t output_numel = 1;
    for (const uint64_t factor : output_dims_by_full_axis) {
        if (output_numel > std::numeric_limits<uint64_t>::max() / factor) {
            throw std::runtime_error("Reduce-min/max backward scatter output size overflows uint64_t.");
        }
        output_numel *= factor;
    }

    // The input read as [outer, K, inner]: possible when the reduced axes are one run (axes of extent 1 aside).
    bool single_reduced_run = true;
    uint64_t input_numel = 1;
    uint64_t reduction_size = 1;
    uint64_t inner_numel = 1;
    int phase = 0;  // 0: before the reduced run, 1: in it, 2: after it
    for (size_t axis = 0; axis < input_dims.size(); ++axis) {
        const uint64_t dim = input_dims[axis];
        if (input_numel > std::numeric_limits<uint64_t>::max() / dim) {
            throw std::runtime_error("Reduce-min/max backward scatter input size overflows uint64_t.");
        }
        input_numel *= dim;
        if (dim == 1) {
            continue;
        }
        if (output_dims_by_full_axis[axis] == 1) {
            if (phase == 2) {
                single_reduced_run = false;
            }
            phase = 1;
            reduction_size *= dim;
        } else if (phase != 0) {
            phase = 2;
            inner_numel *= dim;
        }
    }
    if (!single_reduced_run) {
        reduction_size = input_numel / output_numel;
        inner_numel = 0;
    }

    std::vector<uint64_t> packed;
    packed.reserve(4 * input_dims.size() + normalized_reduction_axes.size());
    packed.insert(packed.end(), input_dims.begin(), input_dims.end());
    packed.insert(packed.end(), input_strides.begin(), input_strides.end());
    packed.insert(packed.end(), normalized_reduction_axes.begin(), normalized_reduction_axes.end());
    packed.insert(packed.end(), visible_strides_by_full_axis.begin(), visible_strides_by_full_axis.end());
    packed.insert(packed.end(), output_dims_by_full_axis.begin(), output_dims_by_full_axis.end());

    Tensor host_metadata(TensorPlacement(TensorPlacement::MemDevices::CPU),
                         TensorDescriptor(DataType::UINT64, {static_cast<uint64_t>(packed.size())}));
    std::memcpy(host_metadata.getMemPtr<uint64_t>(), packed.data(), packed.size() * sizeof(uint64_t));
    Tensor device_metadata(placement, TensorDescriptor(DataType::UINT64, {static_cast<uint64_t>(packed.size())}));
    device_metadata.copyFromAsync(host_metadata, stream);
    stream.synchronize();

    return ReduceMinMaxBackwardScatterPlan{
        .metadata = device_metadata,
        .input_rank = input_rank,
        .reduction_rank = reduction_rank,
        .output_numel = output_numel,
        .input_numel = input_numel,
        .reduction_size = reduction_size,
        .inner_numel = inner_numel,
        .single_reduced_run = single_reduced_run,
    };
}

bool reduceMinMaxBackwardCanFuse(const ReduceMinMaxBackwardScatterPlan& plan, const void* grad_input) {
    return plan.single_reduced_run && plan.reduction_size <= std::numeric_limits<uint32_t>::max() &&
           reinterpret_cast<uintptr_t>(grad_input) % 16 == 0;
}

void launchReduceMinMaxBackwardFused(const void* grad_output,
                                     const uint32_t* arg_indices,
                                     void* grad_input,
                                     const ReduceMinMaxBackwardScatterPlan& plan,
                                     DataType grad_output_dtype,
                                     DataType grad_input_dtype,
                                     cudaStream_t stream) {
    if (!reduceMinMaxBackwardCanFuse(plan, grad_input)) {
        throw std::runtime_error(
            "Reduce-min/max backward fused pass needs one run of reduced axes and a gradient on a 16-byte boundary.");
    }
    switch (grad_output_dtype) {
        case DataType::FP32:
            dispatchReduceMinMaxBackwardFusedOutput<float>(grad_output, arg_indices, grad_input, plan, grad_input_dtype, stream);
            break;
        case DataType::FP16:
            dispatchReduceMinMaxBackwardFusedOutput<__half>(grad_output, arg_indices, grad_input, plan, grad_input_dtype, stream);
            break;
        case DataType::BF16:
            dispatchReduceMinMaxBackwardFusedOutput<__nv_bfloat16>(grad_output, arg_indices, grad_input, plan, grad_input_dtype, stream);
            break;
        case DataType::FP8_E4M3:
            dispatchReduceMinMaxBackwardFusedOutput<__nv_fp8_e4m3>(grad_output, arg_indices, grad_input, plan, grad_input_dtype, stream);
            break;
        case DataType::FP8_E5M2:
            dispatchReduceMinMaxBackwardFusedOutput<__nv_fp8_e5m2>(grad_output, arg_indices, grad_input, plan, grad_input_dtype, stream);
            break;
        default:
            throw std::runtime_error("launchReduceMinMaxBackwardFused received unsupported grad-output dtype.");
    }
}

void launchReduceMinMaxBackwardScatter(const void* grad_output,
                                       const uint32_t* arg_indices,
                                       void* grad_input,
                                       const ReduceMinMaxBackwardScatterPlan& plan,
                                       DataType grad_output_dtype,
                                       DataType grad_input_dtype,
                                       cudaStream_t stream) {
    if (!plan.metadata.isInitialized() || plan.metadata.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
        plan.metadata.getDataType() != DataType::UINT64) {
        throw std::runtime_error("Reduce-min/max backward scatter received invalid stamped metadata.");
    }
    const uint64_t* base = plan.metadata.getMemPtr<uint64_t>();
    const ReduceMinMaxBackwardMeta meta{
        .input_rank = plan.input_rank,
        .reduction_rank = plan.reduction_rank,
        .input_dims = base,
        .input_strides = base + plan.input_rank,
        .reduced_axes = base + 2ULL * plan.input_rank,
        .visible_strides_by_full_axis = base + 2ULL * plan.input_rank + plan.reduction_rank,
        .output_dims_by_full_axis = base + 3ULL * plan.input_rank + plan.reduction_rank,
    };

    switch (grad_output_dtype) {
        case DataType::FP32:
            dispatchReduceMinMaxBackwardScatterOutput<float>(
                grad_output, arg_indices, grad_input, meta, plan.output_numel, grad_input_dtype, stream);
            break;
        case DataType::FP16:
            dispatchReduceMinMaxBackwardScatterOutput<__half>(
                grad_output, arg_indices, grad_input, meta, plan.output_numel, grad_input_dtype, stream);
            break;
        case DataType::BF16:
            dispatchReduceMinMaxBackwardScatterOutput<__nv_bfloat16>(
                grad_output, arg_indices, grad_input, meta, plan.output_numel, grad_input_dtype, stream);
            break;
        case DataType::FP8_E4M3:
            dispatchReduceMinMaxBackwardScatterOutput<__nv_fp8_e4m3>(
                grad_output, arg_indices, grad_input, meta, plan.output_numel, grad_input_dtype, stream);
            break;
        case DataType::FP8_E5M2:
            dispatchReduceMinMaxBackwardScatterOutput<__nv_fp8_e5m2>(
                grad_output, arg_indices, grad_input, meta, plan.output_numel, grad_input_dtype, stream);
            break;
        default:
            throw std::runtime_error("launchReduceMinMaxBackwardScatter received unsupported grad-output dtype.");
    }
}

void launchSegmentedReduceMinMaxBackwardActivePrefixZero(const void* segment_offsets,
                                                         DataType offset_dtype,
                                                         uint64_t num_segments,
                                                         void* grad_input,
                                                         uint64_t grad_input_numel,
                                                         uint64_t elements_per_value,
                                                         DataType grad_input_dtype,
                                                         cudaStream_t stream) {
    if (segment_offsets == nullptr || grad_input == nullptr) {
        throw std::runtime_error("Segmented reduce-min/max backward active-prefix zero received a null tensor pointer.");
    }
    if (elements_per_value == 0) {
        throw std::runtime_error("Segmented reduce-min/max backward active-prefix zero requires elements_per_value > 0.");
    }
    switch (offset_dtype) {
        case DataType::UINT32:
            dispatchSegmentedReduceMinMaxBackwardActivePrefixZeroStorage<uint32_t>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, grad_input_dtype, stream);
            return;
        case DataType::UINT64:
            dispatchSegmentedReduceMinMaxBackwardActivePrefixZeroStorage<uint64_t>(
                segment_offsets, num_segments, grad_input, grad_input_numel, elements_per_value, grad_input_dtype, stream);
            return;
        default:
            throw std::runtime_error("Segmented reduce-min/max backward offsets must be UINT32 or UINT64.");
    }
}

void launchSegmentedReduceMinMaxBackwardScatter(const void* grad_output,
                                                const void* winner_indices,
                                                DataType winner_index_dtype,
                                                void* grad_input,
                                                uint64_t output_numel,
                                                uint64_t grad_input_numel,
                                                DataType grad_output_dtype,
                                                DataType grad_input_dtype,
                                                cudaStream_t stream) {
    if (grad_output == nullptr || winner_indices == nullptr || grad_input == nullptr) {
        throw std::runtime_error("Segmented reduce-min/max backward scatter received a null tensor pointer.");
    }
    if (grad_output_dtype != grad_input_dtype) {
        throw std::runtime_error("Segmented reduce-min/max backward scatter requires matching gradient dtypes.");
    }
    switch (grad_output_dtype) {
        case DataType::FP8_E4M3:
            dispatchSegmentedReduceMinMaxBackwardScatterIndex<__nv_fp8_e4m3>(
                grad_output, winner_indices, winner_index_dtype, grad_input, output_numel, grad_input_numel, stream);
            return;
        case DataType::FP8_E5M2:
            dispatchSegmentedReduceMinMaxBackwardScatterIndex<__nv_fp8_e5m2>(
                grad_output, winner_indices, winner_index_dtype, grad_input, output_numel, grad_input_numel, stream);
            return;
        case DataType::FP16:
            dispatchSegmentedReduceMinMaxBackwardScatterIndex<__half>(
                grad_output, winner_indices, winner_index_dtype, grad_input, output_numel, grad_input_numel, stream);
            return;
        case DataType::BF16:
            dispatchSegmentedReduceMinMaxBackwardScatterIndex<__nv_bfloat16>(
                grad_output, winner_indices, winner_index_dtype, grad_input, output_numel, grad_input_numel, stream);
            return;
        case DataType::FP32:
            dispatchSegmentedReduceMinMaxBackwardScatterIndex<float>(
                grad_output, winner_indices, winner_index_dtype, grad_input, output_numel, grad_input_numel, stream);
            return;
        case DataType::FP64:
            dispatchSegmentedReduceMinMaxBackwardScatterIndex<double>(
                grad_output, winner_indices, winner_index_dtype, grad_input, output_numel, grad_input_numel, stream);
            return;
        default:
            throw std::runtime_error("Segmented reduce-min/max backward scatter received unsupported gradient dtype.");
    }
}


bool segmentedMinMaxWinnerValuesSupported(DataType input_dtype, DataType output_dtype) {
    const auto storage = [](DataType dtype) {
        return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2 || dtype == DataType::FP16 || dtype == DataType::BF16 ||
               dtype == DataType::FP32;
    };
    return storage(input_dtype) && storage(output_dtype);
}

void launchSegmentedMinMaxWinnerValues(const void* input,
                                       DataType input_dtype,
                                       const void* winner_indices,
                                       DataType winner_index_dtype,
                                       void* value_output,
                                       DataType value_output_dtype,
                                       uint64_t output_numel,
                                       bool minimum,
                                       cudaStream_t stream) {
    if (input == nullptr || winner_indices == nullptr || value_output == nullptr) {
        throw std::runtime_error("Segmented min/max winner values received a null tensor pointer.");
    }
    if (!segmentedMinMaxWinnerValuesSupported(input_dtype, value_output_dtype)) {
        throw std::runtime_error("Segmented min/max winner values support FP8, FP16, BF16 and FP32 inputs and outputs.");
    }
    if (winner_index_dtype != DataType::UINT32 && winner_index_dtype != DataType::UINT64) {
        throw std::runtime_error("Segmented min/max winner indices must be UINT32 or UINT64.");
    }
    if (output_numel == 0) {
        return;
    }
    const float empty_value = minimum ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
    switch (input_dtype) {
        case DataType::FP8_E4M3:
            dispatchSegmentedMinMaxWinnerValuesIndex<__nv_fp8_e4m3>(
                input, winner_indices, winner_index_dtype, value_output, value_output_dtype, output_numel, empty_value, stream);
            return;
        case DataType::FP8_E5M2:
            dispatchSegmentedMinMaxWinnerValuesIndex<__nv_fp8_e5m2>(
                input, winner_indices, winner_index_dtype, value_output, value_output_dtype, output_numel, empty_value, stream);
            return;
        case DataType::FP16:
            dispatchSegmentedMinMaxWinnerValuesIndex<__half>(
                input, winner_indices, winner_index_dtype, value_output, value_output_dtype, output_numel, empty_value, stream);
            return;
        case DataType::BF16:
            dispatchSegmentedMinMaxWinnerValuesIndex<__nv_bfloat16>(
                input, winner_indices, winner_index_dtype, value_output, value_output_dtype, output_numel, empty_value, stream);
            return;
        default:
            dispatchSegmentedMinMaxWinnerValuesIndex<float>(
                input, winner_indices, winner_index_dtype, value_output, value_output_dtype, output_numel, empty_value, stream);
            return;
    }
}

bool segmentedReduceMinMaxBackwardCanFuse(const void* grad_input, DataType grad_dtype) {
    switch (grad_dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
        case DataType::FP64:
            return reinterpret_cast<uintptr_t>(grad_input) % 16 == 0;
        default:
            return false;
    }
}

void launchSegmentedReduceMinMaxBackwardFused(const void* grad_output,
                                              const void* winner_indices,
                                              DataType winner_index_dtype,
                                              const void* segment_offsets,
                                              DataType offset_dtype,
                                              uint64_t num_segments,
                                              void* grad_input,
                                              uint64_t capacity_rows,
                                              uint64_t elements_per_value,
                                              DataType grad_dtype,
                                              cudaStream_t stream) {
    if (grad_output == nullptr || winner_indices == nullptr || segment_offsets == nullptr || grad_input == nullptr) {
        throw std::runtime_error("Segmented reduce-min/max backward fused pass received a null tensor pointer.");
    }
    if (!segmentedReduceMinMaxBackwardCanFuse(grad_input, grad_dtype)) {
        throw std::runtime_error("Segmented reduce-min/max backward fused pass needs a gradient on a 16-byte boundary.");
    }
    if (winner_index_dtype != DataType::UINT32 && winner_index_dtype != DataType::UINT64) {
        throw std::runtime_error("Segmented reduce-min/max backward winner indices must be UINT32 or UINT64.");
    }
    if (offset_dtype != DataType::UINT32 && offset_dtype != DataType::UINT64) {
        throw std::runtime_error("Segmented reduce-min/max backward offsets must be UINT32 or UINT64.");
    }
    if (num_segments == 0 || elements_per_value == 0) {
        throw std::runtime_error("Segmented reduce-min/max backward fused pass needs segments and elements per value.");
    }
    switch (grad_dtype) {
        case DataType::FP8_E4M3:
            dispatchSegmentedReduceMinMaxBackwardFusedIndex<__nv_fp8_e4m3>(grad_output, winner_indices, winner_index_dtype,
                segment_offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
            return;
        case DataType::FP8_E5M2:
            dispatchSegmentedReduceMinMaxBackwardFusedIndex<__nv_fp8_e5m2>(grad_output, winner_indices, winner_index_dtype,
                segment_offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
            return;
        case DataType::FP16:
            dispatchSegmentedReduceMinMaxBackwardFusedIndex<__half>(grad_output, winner_indices, winner_index_dtype,
                segment_offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
            return;
        case DataType::BF16:
            dispatchSegmentedReduceMinMaxBackwardFusedIndex<__nv_bfloat16>(grad_output, winner_indices, winner_index_dtype,
                segment_offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
            return;
        case DataType::FP32:
            dispatchSegmentedReduceMinMaxBackwardFusedIndex<float>(grad_output, winner_indices, winner_index_dtype,
                segment_offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
            return;
        default:
            dispatchSegmentedReduceMinMaxBackwardFusedIndex<double>(grad_output, winner_indices, winner_index_dtype,
                segment_offsets, offset_dtype, grad_input, num_segments, capacity_rows, elements_per_value, stream);
            return;
    }
}

}  // namespace ThorImplementation

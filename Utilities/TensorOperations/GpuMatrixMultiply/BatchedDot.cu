#include "Utilities/TensorOperations/GpuMatrixMultiply/BatchedDot.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "Utilities/Common/Rounding.h"
#include "Utilities/Expression/CudaHelpers.h"

namespace ThorImplementation {
namespace {

// A block is kThreads threads: threads_per_row threads to a dot, kThreads / threads_per_row dots side by side. Blocks
// walk the dots grid-stride, every thread of a block the same number of steps (the reduction of a dot wider than a warp
// synchronizes the block). A thread accumulates its share of K in FP32: vectors (or elements) lane, lane +
// threads_per_row, ... in order. The threads of a dot then add their sums as a tree: shuffles within a warp, shared
// memory past one. So the order of every addition is fixed by the plan.
constexpr uint32_t kThreads = BatchedDotPlan::kThreads;

struct BatchedDotArgs {
    const void* lhs;
    const void* rhs;
    void* output;
    uint64_t rows;
    uint64_t k;
    uint64_t vectors;  // K / vector_elements (the vector path)
    uint32_t batch_rank;
    uint64_t extents[BatchedDotPlan::kMaxBatchRank];
    uint64_t lhs_strides[BatchedDotPlan::kMaxBatchRank];
    uint64_t rhs_strides[BatchedDotPlan::kMaxBatchRank];
    uint64_t lhs_k_stride;
    uint64_t rhs_k_stride;
    uint32_t threads_per_row;
    uint32_t threads_per_row_log2;
    float alpha;
};

template <typename T>
__device__ __forceinline__ float toFloat(T value);
template <>
__device__ __forceinline__ float toFloat<float>(float value) {
    return value;
}
template <>
__device__ __forceinline__ float toFloat<__half>(__half value) {
    return __half2float(value);
}
template <>
__device__ __forceinline__ float toFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T fromFloat(float value);
template <>
__device__ __forceinline__ float fromFloat<float>(float value) {
    return value;
}
template <>
__device__ __forceinline__ __half fromFloat<__half>(float value) {
    return thor::rounding::toFp16(value);
}
template <>
__device__ __forceinline__ __nv_bfloat16 fromFloat<__nv_bfloat16>(float value) {
    return thor::rounding::toBf16(value);
}

template <uint32_t kBytes>
struct VectorWord;
template <>
struct VectorWord<16> {
    using type = uint4;
};
template <>
struct VectorWord<8> {
    using type = uint2;
};
template <>
struct VectorWord<4> {
    using type = uint32_t;
};
template <>
struct VectorWord<2> {
    using type = uint16_t;
};

// acc + a . b over one vector of kElements values, in element order.
template <typename T, uint32_t kElements, typename W>
__device__ __forceinline__ float accumulateVector(const W& a, const W& b, float acc) {
    const T* av = reinterpret_cast<const T*>(&a);
    const T* bv = reinterpret_cast<const T*>(&b);
#pragma unroll
    for (uint32_t e = 0; e < kElements; ++e) {
        acc = fmaf(toFloat<T>(av[e]), toFloat<T>(bv[e]), acc);
    }
    return acc;
}

__device__ __forceinline__ void batchOffsets(const BatchedDotArgs& args, uint64_t row, uint64_t& lhs, uint64_t& rhs) {
    if (args.batch_rank == 1) {
        lhs = row * args.lhs_strides[0];
        rhs = row * args.rhs_strides[0];
        return;
    }
    lhs = 0;
    rhs = 0;
    uint64_t index = row;
    for (int32_t axis = static_cast<int32_t>(args.batch_rank) - 1; axis >= 0; --axis) {
        const uint64_t extent = args.extents[axis];
        const uint64_t coordinate = index % extent;
        index /= extent;
        lhs += coordinate * args.lhs_strides[axis];
        rhs += coordinate * args.rhs_strides[axis];
    }
}

// kVector: elements a load moves (1: single elements, at the K strides).
template <typename TIn, typename TOut, uint32_t kVector>
__global__ void __launch_bounds__(kThreads) batchedDotKernel(const BatchedDotArgs args) {
    __shared__ float partial[kThreads];
    const TIn* lhs = static_cast<const TIn*>(args.lhs);
    const TIn* rhs = static_cast<const TIn*>(args.rhs);
    TOut* output = static_cast<TOut*>(args.output);

    const uint32_t threads_per_row = args.threads_per_row;
    const uint32_t lane = threadIdx.x & (threads_per_row - 1);
    const uint32_t slot = threadIdx.x >> args.threads_per_row_log2;
    const uint64_t rows_per_block = kThreads >> args.threads_per_row_log2;
    const uint64_t step = static_cast<uint64_t>(gridDim.x) * rows_per_block;

    for (uint64_t first = static_cast<uint64_t>(blockIdx.x) * rows_per_block; first < args.rows; first += step) {
        const uint64_t row = first + slot;
        float acc = 0.0f;
        if (row < args.rows) {
            uint64_t lhs_offset = 0;
            uint64_t rhs_offset = 0;
            batchOffsets(args, row, lhs_offset, rhs_offset);
            if constexpr (kVector > 1) {
                using W = typename VectorWord<kVector * sizeof(TIn)>::type;
                const W* a = reinterpret_cast<const W*>(lhs + lhs_offset);
                const W* b = reinterpret_cast<const W*>(rhs + rhs_offset);
#pragma unroll 4
                for (uint64_t v = lane; v < args.vectors; v += threads_per_row) {
                    acc = accumulateVector<TIn, kVector>(a[v], b[v], acc);
                }
            } else {
                const TIn* a = lhs + lhs_offset;
                const TIn* b = rhs + rhs_offset;
#pragma unroll 4
                for (uint64_t i = lane; i < args.k; i += threads_per_row) {
                    acc = fmaf(toFloat<TIn>(a[i * args.lhs_k_stride]), toFloat<TIn>(b[i * args.rhs_k_stride]), acc);
                }
            }
        }

        if (threads_per_row <= 32) {
            // Each step adds the partner thread's sum: the same pair of values in both threads, so every thread of
            // the dot ends with the same, fixed-order total.
            for (uint32_t offset = threads_per_row >> 1; offset > 0; offset >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, offset);
            }
        } else {
            partial[threadIdx.x] = acc;
            __syncthreads();
            for (uint32_t offset = threads_per_row >> 1; offset > 0; offset >>= 1) {
                if (lane < offset) {
                    partial[threadIdx.x] += partial[threadIdx.x + offset];
                }
                __syncthreads();
            }
            acc = partial[threadIdx.x];
            __syncthreads();  // the next step's stores wait for every read of this one
        }

        if (lane == 0 && row < args.rows) {
            output[row] = fromFloat<TOut>(acc * args.alpha);
        }
    }
}

uint32_t log2Exact(uint32_t value) {
    uint32_t log = 0;
    while ((1u << log) < value) ++log;
    return log;
}

uint64_t nextPowerOfTwo(uint64_t value) {
    uint64_t power = 1;
    while (power < value) power <<= 1;
    return power;
}

bool supportedDtype(DataType dtype) {
    return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16;
}

uint64_t elementBytes(DataType dtype) { return dtype == DataType::FP32 ? 4 : 2; }

template <typename TIn, typename TOut>
void launchFor(const BatchedDotPlan& plan, const BatchedDotArgs& args, cudaStream_t stream) {
    const dim3 grid(plan.blocks);
    const dim3 block(kThreads);
    if (plan.vector_elements == 1) {
        batchedDotKernel<TIn, TOut, 1><<<grid, block, 0, stream>>>(args);
    } else if (plan.vector_elements == 2) {
        batchedDotKernel<TIn, TOut, 2><<<grid, block, 0, stream>>>(args);
    } else if (plan.vector_elements == 4) {
        batchedDotKernel<TIn, TOut, 4><<<grid, block, 0, stream>>>(args);
    } else if (sizeof(TIn) == 2 && plan.vector_elements == 8) {
        if constexpr (sizeof(TIn) == 2) {
            batchedDotKernel<TIn, TOut, 8><<<grid, block, 0, stream>>>(args);
        }
    } else {
        throw std::invalid_argument("BatchedDot: unsupported vector width " + std::to_string(plan.vector_elements));
    }
}

template <typename TIn>
void launchForInput(const BatchedDotPlan& plan, const BatchedDotArgs& args, cudaStream_t stream) {
    switch (plan.output_dtype) {
        case DataType::FP32:
            launchFor<TIn, float>(plan, args, stream);
            break;
        case DataType::FP16:
            launchFor<TIn, __half>(plan, args, stream);
            break;
        case DataType::BF16:
            launchFor<TIn, __nv_bfloat16>(plan, args, stream);
            break;
        default:
            throw std::invalid_argument("BatchedDot: unsupported output dtype.");
    }
}

}  // namespace

std::optional<BatchedDotPlan> planBatchedDot(const BatchedMatmulLayoutPlan& layout,
                                             const StridedSpan& lhs,
                                             const StridedSpan& rhs,
                                             const Tensor& output,
                                             double alpha) {
    if (layout.shape.m != 1 || layout.shape.n != 1 || layout.shape.k == 0) return std::nullopt;
    if (layout.shape.batch_count < BatchedDotPlan::kMinRows) return std::nullopt;
    if (!lhs.isInitialized() || !rhs.isInitialized() || !output.isInitialized()) return std::nullopt;
    if (lhs.getDataType() != rhs.getDataType() || !supportedDtype(lhs.getDataType()) ||
        !supportedDtype(output.getDataType())) {
        return std::nullopt;
    }
    if (output.getTotalNumElements() != layout.shape.batch_count) return std::nullopt;
    if (lhs.getPlacement() != output.getPlacement() || rhs.getPlacement() != output.getPlacement() ||
        output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        return std::nullopt;
    }

    BatchedDotPlan plan;
    plan.input_dtype = lhs.getDataType();
    plan.output_dtype = output.getDataType();
    plan.rows = layout.shape.batch_count;
    plan.k = layout.shape.k;
    plan.alpha = static_cast<float>(alpha);

    // K's stride: the lhs is a [1, K] row (stored [K, 1] when transposed), the rhs a [K, 1] column (stored [1, K] when
    // transposed). With K = 1 the stride is never used.
    plan.lhs_k_stride =
        plan.k == 1 ? 1 : (layout.shape.transpose_lhs ? layout.lhs_matrix.visible_row_stride : layout.lhs_matrix.visible_col_stride);
    plan.rhs_k_stride =
        plan.k == 1 ? 1 : (layout.shape.transpose_rhs ? layout.rhs_matrix.visible_col_stride : layout.rhs_matrix.visible_row_stride);

    // Batch axes: drop extent one, merge an axis into the one inside it when both operands' strides allow. The output
    // is dense in the same row-major batch order, so a dot's output index is its row.
    std::vector<uint64_t> extents, lhs_strides, rhs_strides;
    for (const MatmulBatchAxisPlan& axis : layout.batch_axes) {
        if (axis.extent <= 1) continue;
        if (!extents.empty() && lhs_strides.back() == axis.extent * axis.lhs_stride_elements &&
            rhs_strides.back() == axis.extent * axis.rhs_stride_elements) {
            extents.back() *= axis.extent;
            lhs_strides.back() = axis.lhs_stride_elements;
            rhs_strides.back() = axis.rhs_stride_elements;
            continue;
        }
        extents.push_back(axis.extent);
        lhs_strides.push_back(axis.lhs_stride_elements);
        rhs_strides.push_back(axis.rhs_stride_elements);
    }
    if (extents.empty() || extents.size() > BatchedDotPlan::kMaxBatchRank) return std::nullopt;
    plan.batch_rank = static_cast<uint32_t>(extents.size());
    for (size_t axis = 0; axis < extents.size(); ++axis) {
        plan.extents[axis] = extents[axis];
        plan.lhs_strides[axis] = lhs_strides[axis];
        plan.rhs_strides[axis] = rhs_strides[axis];
    }

    // The widest load, up to 16 bytes, that K, every batch stride and both first addresses allow, when K is
    // contiguous in both operands.
    const uint64_t element_bytes = elementBytes(plan.input_dtype);
    plan.vector_elements = 1;
    if (plan.lhs_k_stride == 1 && plan.rhs_k_stride == 1) {
        for (uint64_t bytes = 16; bytes > element_bytes; bytes /= 2) {
            const uint64_t elements = bytes / element_bytes;
            bool fits = plan.k % elements == 0 && lhs.alignmentBytes(bytes) >= bytes && rhs.alignmentBytes(bytes) >= bytes;
            for (uint32_t axis = 0; fits && axis < plan.batch_rank; ++axis) {
                fits = plan.lhs_strides[axis] % elements == 0 && plan.rhs_strides[axis] % elements == 0;
            }
            if (fits) {
                plan.vector_elements = static_cast<uint32_t>(elements);
                break;
            }
        }
    }

    // Threads per dot: two loads of each operand a thread, more threads (up to a block) while the dots are too few to
    // give every SM about 1024 threads.
    int gpu = output.getPlacement().getDeviceNum();
    int multiprocessors = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, gpu));
    const uint64_t loads = plan.vector_elements > 1 ? plan.k / plan.vector_elements : plan.k;
    uint64_t threads = std::clamp<uint64_t>(nextPowerOfTwo((loads + 1) / 2), 1, kThreads);
    const uint64_t target_threads = static_cast<uint64_t>(std::max(multiprocessors, 1)) * 1024;
    while (threads < kThreads && threads * 2 <= loads && plan.rows * threads < target_threads) threads *= 2;
    plan.threads_per_row = static_cast<uint32_t>(threads);

    const uint64_t rows_per_block = kThreads / threads;
    const uint64_t needed = (plan.rows + rows_per_block - 1) / rows_per_block;
    plan.blocks = static_cast<uint32_t>(std::min<uint64_t>(needed, static_cast<uint64_t>(std::max(multiprocessors, 1)) * 32));
    return plan;
}

void launchBatchedDot(const BatchedDotPlan& plan,
                      const StridedSpan& lhs,
                      const StridedSpan& rhs,
                      const Tensor& output,
                      Stream stream) {
    if (lhs.getDataType() != plan.input_dtype || rhs.getDataType() != plan.input_dtype ||
        output.getDataType() != plan.output_dtype || output.getTotalNumElements() != plan.rows) {
        throw std::invalid_argument("BatchedDot: operands differ from the plan's dtypes or dot count.");
    }
    const uint64_t vector_bytes = plan.vector_elements * elementBytes(plan.input_dtype);
    if (plan.vector_elements > 1 && (lhs.alignmentBytes(vector_bytes) < vector_bytes || rhs.alignmentBytes(vector_bytes) < vector_bytes)) {
        throw std::invalid_argument("BatchedDot: an operand is not aligned to the plan's vector.");
    }

    Tensor destination = output;  // a handle: the kernel writes the output's storage
    BatchedDotArgs args{};
    args.lhs = lhs.getMemPtr<void>();
    args.rhs = rhs.getMemPtr<void>();
    args.output = destination.getMemPtr<void>();
    args.rows = plan.rows;
    args.k = plan.k;
    args.vectors = plan.vector_elements > 1 ? plan.k / plan.vector_elements : plan.k;
    args.batch_rank = plan.batch_rank;
    for (uint32_t axis = 0; axis < BatchedDotPlan::kMaxBatchRank; ++axis) {
        args.extents[axis] = plan.extents[axis];
        args.lhs_strides[axis] = plan.lhs_strides[axis];
        args.rhs_strides[axis] = plan.rhs_strides[axis];
    }
    args.lhs_k_stride = plan.lhs_k_stride;
    args.rhs_k_stride = plan.rhs_k_stride;
    args.threads_per_row = plan.threads_per_row;
    args.threads_per_row_log2 = log2Exact(plan.threads_per_row);
    args.alpha = plan.alpha;

    switch (plan.input_dtype) {
        case DataType::FP32:
            launchForInput<float>(plan, args, stream.getStream());
            break;
        case DataType::FP16:
            launchForInput<__half>(plan, args, stream.getStream());
            break;
        case DataType::BF16:
            launchForInput<__nv_bfloat16>(plan, args, stream.getStream());
            break;
        default:
            throw std::invalid_argument("BatchedDot: unsupported input dtype.");
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ThorImplementation

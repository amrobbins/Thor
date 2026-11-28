#include "Utilities/Expression/SegmentedBroadcastKernel.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Expression/CudaHelpers.h"

namespace ThorImplementation {
namespace {

template <typename T>
__device__ inline float toFloat(T value);

template <>
__device__ inline float toFloat<float>(float value) {
    return value;
}

template <>
__device__ inline float toFloat<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ inline float toFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <>
__device__ inline float toFloat<__nv_fp8_e4m3>(__nv_fp8_e4m3 value) {
    return __half2float(__half(value));
}

template <>
__device__ inline float toFloat<__nv_fp8_e5m2>(__nv_fp8_e5m2 value) {
    return __half2float(__half(value));
}

template <typename T>
__device__ inline T fromFloat(float value);

template <>
__device__ inline float fromFloat<float>(float value) {
    return value;
}

template <>
__device__ inline __half fromFloat<__half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ inline __nv_bfloat16 fromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <>
__device__ inline __nv_fp8_e4m3 fromFloat<__nv_fp8_e4m3>(float value) {
    return ThorLowPrecision::toFp8E4M3Satfinite(value);
}

template <>
__device__ inline __nv_fp8_e5m2 fromFloat<__nv_fp8_e5m2>(float value) {
    return ThorLowPrecision::toFp8E5M2Satfinite(value);
}

template <typename T>
__device__ inline T normalizeByLength(T value, uint64_t row_length) {
    return fromFloat<T>(toFloat(value) / static_cast<float>(row_length));
}

template <>
__device__ inline double normalizeByLength<double>(double value, uint64_t row_length) {
    return value / static_cast<double>(row_length);
}

// Segmented broadcast: output row r (packed, offsets[s] <= r < offsets[s + 1]) is a copy of per-segment row s,
// divided by the segment length when normalizing. Rows outside [offsets[0], offsets[B]) are not written (the packed
// tail is undefined by contract), nor rows past the output's capacity.
//
// Memory-bound copy. A row is moved as packets of kBytes (16 when the row bytes and both base addresses allow it,
// else the largest power of two that does), so the copy is dtype-blind except for the normalization. A block is
// kThreads threads as blockDim.x packets of a row x blockDim.y rows (blockDim.x the row's packets rounded up to a
// power of two, at most kThreads), and covers a chunk of rows_per_chunk output rows: grid.x walks the chunks of the
// output capacity, grid.y strips of blockDim.x packets of a row. A block finds the segment of its first row by
// binary search over the offsets once; each thread then walks its rows forward, loading (and normalizing) its packet
// of the per-segment row only when the segment changes. So nothing is divided per element, the normalized value is
// computed once per segment and packet (the same float division as before, bitwise the same results), and few long
// segments still fill the GPU.

constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxRowsPerThread = 16;

enum class ElementKind : uint32_t { FP8_E4M3, FP8_E5M2, FP16, BF16, FP32, FP64 };

template <uint32_t kBytes>
struct Packet;
template <>
struct Packet<16> {
    using type = uint4;
};
template <>
struct Packet<8> {
    using type = uint2;
};
template <>
struct Packet<4> {
    using type = uint32_t;
};
template <>
struct Packet<2> {
    using type = uint16_t;
};
template <>
struct Packet<1> {
    using type = uint8_t;
};

template <typename OffsetT>
struct BroadcastArgs {
    const uint8_t* values;   // [segments, row_bytes]
    const OffsetT* offsets;  // [segments + 1], non-decreasing
    uint8_t* output;         // [capacity rows, row_bytes]
    uint64_t segments;
    uint64_t capacity_rows;
    uint64_t row_bytes;
    uint64_t row_packets;     // row_bytes / kBytes
    uint64_t rows_per_chunk;  // blockDim.y x rows a thread
    uint64_t chunks;          // ceil(capacity rows / rows_per_chunk)
    ElementKind kind;
    bool normalize;
};

template <typename T, uint32_t kBytes, typename P>
__device__ __forceinline__ void normalizePacket(P& packet, uint64_t length) {
    if constexpr (kBytes >= sizeof(T)) {
        T* elements = reinterpret_cast<T*>(&packet);
#pragma unroll
        for (uint32_t e = 0; e < kBytes / sizeof(T); ++e) {
            elements[e] = normalizeByLength<T>(elements[e], length);
        }
    }
}

template <uint32_t kBytes, typename OffsetT>
__device__ __forceinline__ typename Packet<kBytes>::type loadSegmentPacket(const BroadcastArgs<OffsetT>& a,
                                                                           uint64_t segment,
                                                                           uint64_t packet,
                                                                           uint64_t length) {
    using P = typename Packet<kBytes>::type;
    P value = __ldg(reinterpret_cast<const P*>(a.values + segment * a.row_bytes) + packet);
    if (a.normalize) {
        switch (a.kind) {
            case ElementKind::FP8_E4M3:
                normalizePacket<__nv_fp8_e4m3, kBytes>(value, length);
                break;
            case ElementKind::FP8_E5M2:
                normalizePacket<__nv_fp8_e5m2, kBytes>(value, length);
                break;
            case ElementKind::FP16:
                normalizePacket<__half, kBytes>(value, length);
                break;
            case ElementKind::BF16:
                normalizePacket<__nv_bfloat16, kBytes>(value, length);
                break;
            case ElementKind::FP32:
                normalizePacket<float, kBytes>(value, length);
                break;
            case ElementKind::FP64:
                normalizePacket<double, kBytes>(value, length);
                break;
        }
    }
    return value;
}

template <uint32_t kBytes, typename OffsetT>
__global__ void __launch_bounds__(kThreads) segmentedBroadcastKernel(const BroadcastArgs<OffsetT> a) {
    using P = typename Packet<kBytes>::type;
    const uint64_t first_row = static_cast<uint64_t>(a.offsets[0]);
    const uint64_t end_row = static_cast<uint64_t>(a.offsets[a.segments]);
    for (uint64_t chunk = blockIdx.x; chunk < a.chunks; chunk += gridDim.x) {
        const uint64_t chunk_start = chunk * a.rows_per_chunk;
        const uint64_t begin = chunk_start > first_row ? chunk_start : first_row;
        uint64_t end = chunk_start + a.rows_per_chunk;
        end = end < end_row ? end : end_row;
        end = end < a.capacity_rows ? end : a.capacity_rows;
        if (begin >= end) {
            continue;
        }

        // The segment holding row `begin`: offsets[lo] <= begin < offsets[lo + 1] (it exists, since
        // offsets[0] <= begin < offsets[segments]). Empty segments are never chosen.
        uint64_t lo = 0;
        uint64_t hi = a.segments;
        while (hi - lo > 1) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (static_cast<uint64_t>(a.offsets[mid]) <= begin) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const uint64_t lo_begin = static_cast<uint64_t>(a.offsets[lo]);
        const uint64_t lo_end = static_cast<uint64_t>(a.offsets[lo + 1]);

        const uint64_t first_thread_row = begin + threadIdx.y;
        if (first_thread_row >= end) {
            continue;
        }
        for (uint64_t packet = static_cast<uint64_t>(blockIdx.y) * blockDim.x + threadIdx.x; packet < a.row_packets;
             packet += static_cast<uint64_t>(gridDim.y) * blockDim.x) {
            uint64_t segment = lo;
            uint64_t segment_begin = lo_begin;
            uint64_t segment_end = lo_end;
            uint64_t row = first_thread_row;
            while (row >= segment_end) {
                ++segment;
                segment_begin = segment_end;
                segment_end = static_cast<uint64_t>(a.offsets[segment + 1]);
            }
            P value = loadSegmentPacket<kBytes>(a, segment, packet, segment_end - segment_begin);
            P* out = reinterpret_cast<P*>(a.output + row * a.row_bytes) + packet;
            *out = value;
            for (row += blockDim.y; row < end; row += blockDim.y) {
                if (row >= segment_end) {
                    do {
                        ++segment;
                        segment_begin = segment_end;
                        segment_end = static_cast<uint64_t>(a.offsets[segment + 1]);
                    } while (row >= segment_end);
                    value = loadSegmentPacket<kBytes>(a, segment, packet, segment_end - segment_begin);
                }
                out = reinterpret_cast<P*>(a.output + row * a.row_bytes) + packet;
                *out = value;
            }
        }
    }
}

uint64_t ceilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

template <typename OffsetT>
void launchWithOffsets(const Tensor& per_segment_values,
                       const Tensor& segment_offsets,
                       Tensor& output,
                       uint64_t row_bytes,
                       ElementKind kind,
                       bool normalize_by_segment_length,
                       Stream& stream) {
    BroadcastArgs<OffsetT> a;
    a.values = static_cast<const uint8_t*>(per_segment_values.getMemPtr());
    a.offsets = segment_offsets.getMemPtr<OffsetT>();
    a.output = static_cast<uint8_t*>(output.getMemPtr());
    a.segments = per_segment_values.getDimensions()[0];
    a.row_bytes = row_bytes;
    a.kind = kind;
    a.normalize = normalize_by_segment_length;

    // Packet size: the largest power of two up to 16 dividing the row bytes and both base addresses.
    const uint64_t alignment =
        row_bytes | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a.values)) | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a.output));
    uint32_t packet_bytes = 16;
    while (packet_bytes > 1 && alignment % packet_bytes != 0) {
        packet_bytes >>= 1;
    }
    a.row_packets = row_bytes / packet_bytes;

    uint32_t threads_x = 1;
    while (threads_x < kThreads && threads_x < a.row_packets) {
        threads_x <<= 1;
    }
    const uint32_t threads_y = kThreads / threads_x;
    const uint64_t strips = std::min<uint64_t>(ceilDiv(a.row_packets, threads_x), 65535);

    // Rows a thread: up to 16, fewer while that leaves fewer than four blocks an SM over the capacity.
    int multiprocessors = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, stream.getGpuNum()));
    const uint64_t capacity_rows = output.getDimensions()[0];
    a.capacity_rows = capacity_rows;
    const uint64_t target_blocks = 4ULL * static_cast<uint64_t>(std::max(multiprocessors, 1));
    uint64_t rows_per_thread = kMaxRowsPerThread;
    while (rows_per_thread > 1 && ceilDiv(capacity_rows, threads_y * rows_per_thread) * strips < target_blocks) {
        rows_per_thread >>= 1;
    }
    a.rows_per_chunk = threads_y * rows_per_thread;
    a.chunks = ceilDiv(capacity_rows, a.rows_per_chunk);

    const dim3 block(threads_x, threads_y);
    const dim3 grid(static_cast<uint32_t>(std::min<uint64_t>(a.chunks, std::numeric_limits<int32_t>::max())),
                    static_cast<uint32_t>(strips));
    cudaStream_t s = stream.getStream();
    switch (packet_bytes) {
        case 16:
            segmentedBroadcastKernel<16, OffsetT><<<grid, block, 0, s>>>(a);
            break;
        case 8:
            segmentedBroadcastKernel<8, OffsetT><<<grid, block, 0, s>>>(a);
            break;
        case 4:
            segmentedBroadcastKernel<4, OffsetT><<<grid, block, 0, s>>>(a);
            break;
        case 2:
            segmentedBroadcastKernel<2, OffsetT><<<grid, block, 0, s>>>(a);
            break;
        default:
            segmentedBroadcastKernel<1, OffsetT><<<grid, block, 0, s>>>(a);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launchSegmentedBroadcast(const Tensor& per_segment_values,
                              const Tensor& segment_offsets,
                              Tensor& output,
                              bool normalize_by_segment_length,
                              Stream& stream) {
    if (per_segment_values.getPlacement() != segment_offsets.getPlacement() ||
        per_segment_values.getPlacement() != output.getPlacement()) {
        throw std::runtime_error("Segmented broadcast tensors must share one placement.");
    }
    if (per_segment_values.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
        per_segment_values.getPlacement().getDeviceNum() != stream.getGpuNum()) {
        throw std::runtime_error("Segmented broadcast requires tensors on the execution GPU.");
    }
    if (per_segment_values.getDimensions().empty() || segment_offsets.getDimensions().size() != 1 || output.getDimensions().empty()) {
        throw std::runtime_error("Segmented broadcast requires per-segment values [B,D...], offsets [B+1], and output [N,D...].");
    }
    const uint64_t batch_size = per_segment_values.getDimensions()[0];
    if (batch_size == 0) {
        throw std::runtime_error("Segmented broadcast requires at least one segment.");
    }
    if (segment_offsets.getDimensions()[0] != batch_size + 1) {
        throw std::runtime_error("Segmented broadcast offsets must have shape [batch_size + 1].");
    }
    if (per_segment_values.getDataType() != output.getDataType()) {
        throw std::runtime_error("Segmented broadcast input and output dtypes must match.");
    }

    // Internal expression aliases may reshape the trailing dimensions while preserving
    // the dense row-major per-value storage extent (for example [B, 4] <-> [B, 2, 2],
    // or [B, 1] <-> [B]). The broadcast kernel is intentionally flat over those
    // trailing elements, so elements-per-value is the execution invariant. Logical
    // output shape preservation is validated by the compiler/stamping layer.
    const uint64_t elements_per_value = per_segment_values.getTotalNumElements() / batch_size;
    if (elements_per_value == 0 || output.getDimensions()[0] == 0 ||
        output.getTotalNumElements() % output.getDimensions()[0] != 0 ||
        output.getTotalNumElements() / output.getDimensions()[0] != elements_per_value) {
        throw std::runtime_error("Segmented broadcast trailing dimensions produce an invalid elements-per-value extent.");
    }

    ElementKind kind;
    uint64_t element_bytes;
    switch (per_segment_values.getDataType()) {
        case DataType::FP8_E4M3:
            kind = ElementKind::FP8_E4M3;
            element_bytes = 1;
            break;
        case DataType::FP8_E5M2:
            kind = ElementKind::FP8_E5M2;
            element_bytes = 1;
            break;
        case DataType::FP16:
            kind = ElementKind::FP16;
            element_bytes = 2;
            break;
        case DataType::BF16:
            kind = ElementKind::BF16;
            element_bytes = 2;
            break;
        case DataType::FP32:
            kind = ElementKind::FP32;
            element_bytes = 4;
            break;
        case DataType::FP64:
            kind = ElementKind::FP64;
            element_bytes = 8;
            break;
        default:
            throw std::runtime_error("Segmented broadcast requires a floating-point expression dtype.");
    }
    const uint64_t row_bytes = elements_per_value * element_bytes;

    switch (segment_offsets.getDataType()) {
        case DataType::UINT32:
            launchWithOffsets<uint32_t>(per_segment_values, segment_offsets, output, row_bytes, kind, normalize_by_segment_length, stream);
            break;
        case DataType::UINT64:
            launchWithOffsets<uint64_t>(per_segment_values, segment_offsets, output, row_bytes, kind, normalize_by_segment_length, stream);
            break;
        default:
            throw std::runtime_error("Segmented broadcast offsets must use UINT32 or UINT64.");
    }
}

}  // namespace ThorImplementation

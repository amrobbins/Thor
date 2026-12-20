#include "Utilities/Expression/InPlaceRopeKernel.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "Utilities/Common/LowPrecisionFloat.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "Utilities/Expression/CudaHelpers.h"

namespace ThorImplementation {
namespace {

template <typename T>
__device__ float ropeLoad(const T* ptr, uint64_t idx) {
    return static_cast<float>(ptr[idx]);
}

template <>
__device__ float ropeLoad<half>(const half* ptr, uint64_t idx) {
    return __half2float(ptr[idx]);
}

template <>
__device__ float ropeLoad<__nv_bfloat16>(const __nv_bfloat16* ptr, uint64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <typename T>
struct RopePairsPerThread {
    // Each thread handles 16 bytes worth of input elements and writes 16 bytes worth of output elements.
    // RoPE works on element pairs, so the count is always even for the supported dtypes.
    static constexpr uint32_t value = 16U / (2U * static_cast<uint32_t>(sizeof(T)));
};

static_assert(RopePairsPerThread<half>::value == 4U);
static_assert(RopePairsPerThread<__nv_bfloat16>::value == 4U);
static_assert(RopePairsPerThread<float>::value == 2U);

// One tensor's rotation: its pointer, geometry and turns table (RopeFrequencies.h, one {hi, lo} per pair).
struct InPlaceRopeTensorArgs {
    void* ptr = nullptr;
    const float2* turns = nullptr;
    uint32_t pair_count = 0;
    uint32_t sequence_length = 0;
    uint32_t num_heads = 0;
    uint32_t head_dim = 0;
};

struct InPlaceRopeSharedArgs {
    uint32_t rotary_dim = 0;
    float position_offset = 0.0f;
    float attention_factor = 1.0f;
    bool interleaved = false;
    bool inverse = false;
};

// The angle is computed exactly as the emitted RoPE computes it (emitRopeSinCos): in turns from the pair's {hi, lo}
// turns per position, with the rounding error of the product recovered by an FMA and the integer part removed
// exactly, then sincospif. So the in-place and out-of-place paths rotate by the same angles, accurate at any position.
template <typename T>
__device__ void rotateOneTensorPair(const InPlaceRopeTensorArgs& tensor, const InPlaceRopeSharedArgs& shared, uint32_t pair_linear) {
    T* ptr = static_cast<T*>(tensor.ptr);
    const uint32_t half_dim = shared.rotary_dim >> 1U;
    const uint32_t pair_index = pair_linear % half_dim;
    uint32_t tmp = pair_linear / half_dim;
    const uint32_t head = tmp % tensor.num_heads;
    tmp /= tensor.num_heads;
    const uint32_t seq = tmp % tensor.sequence_length;
    const uint32_t batch = tmp / tensor.sequence_length;

    // 64-bit: the pair count fits 32 bits, but the element offset (pairs * head_dim / half_dim) need not.
    const uint64_t base = ((static_cast<uint64_t>(batch) * tensor.sequence_length + seq) * tensor.num_heads + head) * tensor.head_dim;
    const uint64_t lane0 = shared.interleaved ? (base + 2U * pair_index) : (base + pair_index);
    const uint64_t lane1 = shared.interleaved ? (lane0 + 1U) : (base + pair_index + half_dim);

    const float position = static_cast<float>(seq) + shared.position_offset;
    const float2 turns = tensor.turns[pair_index];
    // __fmul_rn: t_hi must stay the rounded product, or t_lo (its exact rounding error) would be counted twice.
    const float t_hi = __fmul_rn(position, turns.x);
    const float t_lo = fmaf(position, turns.y, fmaf(position, turns.x, -t_hi));
    const float r = (t_hi - rintf(t_hi)) + t_lo;
    float s;
    float c;
    sincospif(2.0f * r, &s, &c);
    s *= shared.attention_factor;
    c *= shared.attention_factor;
    if (shared.inverse) {
        s = -s;
    }

    const float x0 = ropeLoad(ptr, lane0);
    const float x1 = ropeLoad(ptr, lane1);
    const float y0 = x0 * c - x1 * s;
    const float y1 = x1 * c + x0 * s;
    ptr[lane0] = ThorLowPrecision::castToStorage<T>(y0);
    ptr[lane1] = ThorLowPrecision::castToStorage<T>(y1);
}

template <typename T>
__device__ void rotateTensorChunk(const InPlaceRopeTensorArgs& tensor, const InPlaceRopeSharedArgs& shared, uint32_t pair_begin) {
    for (uint32_t i = 0; i < RopePairsPerThread<T>::value; ++i) {
        // Compared before narrowing: pair_begin + i may pass 2^32 - 1 in the last chunk.
        if (static_cast<uint64_t>(pair_begin) + i < tensor.pair_count) {
            rotateOneTensorPair<T>(tensor, shared, pair_begin + i);
        }
    }
}

template <typename T>
__global__ void groupedInPlaceRopeKernel(InPlaceRopeTensorArgs q, InPlaceRopeTensorArgs k, InPlaceRopeSharedArgs shared) {
    // 64-bit: the last block's threads past the pair count may number past 2^32 pairs (pairs reach 2^32 - 1).
    const uint64_t chunk = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * RopePairsPerThread<T>::value;
    if (chunk < q.pair_count) {
        rotateTensorChunk<T>(q, shared, static_cast<uint32_t>(chunk));
    }
    if (k.ptr != nullptr && chunk < k.pair_count) {
        rotateTensorChunk<T>(k, shared, static_cast<uint32_t>(chunk));
    }
}

struct RopeTensorLaunchDims {
    uint32_t batch = 0;
    uint32_t sequence = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    uint32_t rotary_dim = 0;
    uint32_t pair_count = 0;
};

uint32_t checkedU32(uint64_t value, const char* name) {
    if (value > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(std::string("In-place RoPE ") + name + " exceeds uint32_t range.");
    }
    return static_cast<uint32_t>(value);
}

int32_t checkedI32(int64_t value, const char* name) {
    if (value < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        value > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error(std::string("In-place RoPE ") + name + " exceeds int32_t range.");
    }
    return static_cast<int32_t>(value);
}

uint32_t checkedMulU32(uint32_t a, uint32_t b, const char* name) {
    const uint64_t product = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    if (product > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(std::string("In-place RoPE ") + name + " exceeds uint32_t range.");
    }
    return static_cast<uint32_t>(product);
}

RopeTensorLaunchDims validateTensorForInPlaceRope(const Tensor& tensor, const RopeAttributes& rope) {
    if (!tensor.isInitialized()) {
        throw std::runtime_error("In-place RoPE tensor is not initialized.");
    }
    if (tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::runtime_error("In-place RoPE tensor must be on GPU.");
    }
    const std::vector<uint64_t>& dims = tensor.getDimensions();
    if (dims.size() != 4 || rope.sequence_axis != 1 || rope.head_dim_axis != 3) {
        throw std::runtime_error("In-place RoPE currently supports dense BSHD tensors only.");
    }
    RopeTensorLaunchDims out;
    out.batch = checkedU32(dims[0], "batch dimension");
    out.sequence = checkedU32(dims[1], "sequence dimension");
    out.heads = checkedU32(dims[2], "head dimension count");
    out.head_dim = checkedU32(dims[3], "head-dim dimension");
    out.rotary_dim = rope.rotary_dim == 0 ? out.head_dim : checkedU32(rope.rotary_dim, "rotary_dim");
    if (out.rotary_dim == 0 || (out.rotary_dim & 1U) != 0U || out.rotary_dim > out.head_dim) {
        throw std::runtime_error("In-place RoPE rotary_dim must be even, non-zero, and <= head_dim.");
    }
    const uint32_t half_dim = out.rotary_dim >> 1U;
    const uint32_t batch_sequence = checkedMulU32(out.batch, out.sequence, "batch*sequence");
    const uint32_t tokens_heads = checkedMulU32(batch_sequence, out.heads, "batch*sequence*heads");
    out.pair_count = checkedMulU32(tokens_heads, half_dim, "pair count");
    return out;
}

void validateTurnsTable(const Tensor& turns, const Tensor& tensor, uint32_t rotary_dim) {
    if (!turns.isInitialized() || turns.getPlacement() != tensor.getPlacement()) {
        throw std::runtime_error("In-place RoPE turns table must be on the rotated tensor's GPU.");
    }
    if (turns.getDataType() != DataType::FP32 || turns.getDimensions() != std::vector<uint64_t>{rotary_dim / 2U, 2U}) {
        throw std::runtime_error("In-place RoPE turns table must be FP32 [rotary_dim / 2, 2].");
    }
}

template <typename T>
void launchGroupedInPlaceRope(std::vector<Tensor>& tensors,
                              const RopeAttributes& rope,
                              const std::vector<Tensor>& turns_tables,
                              const Stream& stream) {
    if (tensors.empty() || tensors.size() > 2 || tensors.size() != turns_tables.size()) {
        throw std::runtime_error("Grouped in-place RoPE currently supports one or two tensors, each with its turns table.");
    }

    auto tensorArgs = [&](size_t i) {
        const RopeTensorLaunchDims dims = validateTensorForInPlaceRope(tensors[i], rope);
        validateTurnsTable(turns_tables[i], tensors[i], dims.rotary_dim);
        return std::make_pair(dims,
                              InPlaceRopeTensorArgs{.ptr = tensors[i].getMemPtr(),
                                                    .turns = static_cast<const float2*>(turns_tables[i].getMemPtr()),
                                                    .pair_count = dims.pair_count,
                                                    .sequence_length = dims.sequence,
                                                    .num_heads = dims.heads,
                                                    .head_dim = dims.head_dim});
    };
    const auto [q_dims, q] = tensorArgs(0);
    InPlaceRopeTensorArgs k{};
    if (tensors.size() == 2) {
        const auto [k_dims, k_args] = tensorArgs(1);
        if (k_dims.rotary_dim != q_dims.rotary_dim) {
            throw std::runtime_error("Grouped in-place RoPE tensors must rotate the same rotary_dim.");
        }
        k = k_args;
    }
    const uint32_t launch_pairs = std::max(q.pair_count, k.pair_count);
    if (launch_pairs == 0) {
        return;
    }
    const InPlaceRopeSharedArgs shared{.rotary_dim = q_dims.rotary_dim,
                                       .position_offset = static_cast<float>(checkedI32(rope.position_offset, "position_offset")),
                                       .attention_factor = static_cast<float>(rope.attention_factor),
                                       .interleaved = rope.interleaved,
                                       .inverse = rope.inverse};

    // 64-bit: near 2^32 pairs the rounding up would wrap in 32 bits (and launch almost nothing).
    const uint64_t launch_chunks = (static_cast<uint64_t>(launch_pairs) + RopePairsPerThread<T>::value - 1U) / RopePairsPerThread<T>::value;
    constexpr uint32_t block = 256;
    const uint32_t grid = static_cast<uint32_t>((launch_chunks + block - 1U) / block);
    groupedInPlaceRopeKernel<T><<<grid, block, 0, stream.getStream()>>>(q, k, shared);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void runGroupedInPlaceRotaryPositionEmbedding(std::vector<Tensor>& tensors,
                                              const RopeAttributes& rope,
                                              const std::vector<Tensor>& turns_tables,
                                              const Stream& stream) {
    if (tensors.empty() || tensors.size() > 2 || tensors.size() != turns_tables.size()) {
        throw std::runtime_error("Grouped in-place RoPE currently supports one or two tensors, each with its turns table.");
    }
    const DataType dtype = tensors[0].getDataType();
    for (const Tensor& tensor : tensors) {
        if (tensor.getDataType() != dtype) {
            throw std::runtime_error("Grouped in-place RoPE tensors must have identical dtypes.");
        }
        if (tensor.getPlacement().getDeviceNum() != tensors[0].getPlacement().getDeviceNum()) {
            throw std::runtime_error("Grouped in-place RoPE tensors must be on the same GPU.");
        }
    }

    switch (dtype) {
        case DataType::FP16:
            launchGroupedInPlaceRope<half>(tensors, rope, turns_tables, stream);
            break;
        case DataType::BF16:
            launchGroupedInPlaceRope<__nv_bfloat16>(tensors, rope, turns_tables, stream);
            break;
        case DataType::FP32:
            launchGroupedInPlaceRope<float>(tensors, rope, turns_tables, stream);
            break;
        default:
            throw std::runtime_error("Grouped in-place RoPE supports FP16, BF16, and FP32 tensors.");
    }
}

}  // namespace ThorImplementation

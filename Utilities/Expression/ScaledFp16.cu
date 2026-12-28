#include "Utilities/Expression/ScaledFp16.h"

#include "Utilities/Common/Rounding.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/TurnedConvolutionFilter.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ThorImplementation {

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kSlicePackets = 32;  // at most: a block's part of a row, 256 bytes
constexpr uint32_t kBlocks = 680;       // four a multiprocessor of an RTX 5090, each a thread several rows in flight
constexpr uint32_t kLeastSteps = 8;     // rows a thread of a block that is not the last one

// How the passes over the rows are cut: a block takes `slice` packets of `row_block`'s rows, a thread one packet of every lanes-th
// row, four of them in flight.
struct Cut {
    uint64_t rows = 0, block_rows = 0;
    uint32_t packets = 0, slice = 0, slices = 0, lanes = 0, row_blocks = 0;
};

Cut cutOf(const ScaledOperand& operand, uint32_t vec) {
    Cut cut;
    cut.rows = operand.rows;
    cut.packets = operand.channels / vec;
    cut.slice = std::min(cut.packets, kSlicePackets);
    cut.slices = (cut.packets - 1) / cut.slice + 1;
    cut.lanes = kThreads / cut.slice;
    const uint64_t wanted = (kBlocks - 1) / cut.slices + 1, least_rows = uint64_t{cut.lanes} * kLeastSteps;
    cut.block_rows = std::max((operand.rows - 1) / wanted + 1, least_rows);
    cut.row_blocks = static_cast<uint32_t>((operand.rows - 1) / cut.block_rows + 1);
    return cut;
}

// Packets of four values where a row is a whole number of them, at 8 bytes, else single values.
bool inPackets(const ScaledOperand& operand) { return operand.channels % 4 == 0; }

uint64_t up256(uint64_t bytes) { return (bytes + 255) / 256 * 256; }

// A packet of values as stored, by their bits (CUDA has no vector of four halves), and of their sums and powers.
template <typename Stored>
struct Sums;
template <>
struct Sums<ushort> {
    using Of = float;
};
template <>
struct Sums<ushort4> {
    using Of = float4;
};
template <typename Stored>
using SumsOf = typename Sums<Stored>::Of;

__device__ __forceinline__ float added(float a, float b) { return a + b; }
__device__ __forceinline__ float4 added(const float4& a, const float4& b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float withSquare(float sum, ushort stored) {
    const float x = __half2float(__ushort_as_half(stored));
    return fmaf(x, x, sum);
}
__device__ __forceinline__ float4 withSquare(const float4& sum, const ushort4& x) {
    return make_float4(withSquare(sum.x, x.x), withSquare(sum.y, x.y), withSquare(sum.z, x.z), withSquare(sum.w, x.w));
}
__device__ __forceinline__ void setZero(float& sum) { sum = 0.0F; }
__device__ __forceinline__ void setZero(float4& sum) { sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }

// What a thread of a pass takes.
struct Part {
    uint64_t first_row;
    uint32_t rows, row_block, packet, lane;
    bool works;
};
__device__ __forceinline__ Part partOf(const Cut& cut) {
    Part part;
    const uint32_t slice = blockIdx.x % cut.slices, column = threadIdx.x % cut.slice;
    part.row_block = blockIdx.x / cut.slices;
    part.lane = threadIdx.x / cut.slice;
    part.packet = slice * cut.slice + column;
    part.first_row = part.row_block * cut.block_rows;
    part.rows = static_cast<uint32_t>(min(cut.block_rows, cut.rows - part.first_row));
    part.works = part.lane < cut.lanes && part.packet < cut.packets;
    return part;
}

// partials[row block][channel] = the sum of the channel's squares in the block's rows, added in a fixed order.
template <typename Packet>
__global__ void sumSquaresKernel(const Packet* __restrict__ values, SumsOf<Packet>* __restrict__ partials, Cut cut) {
    __shared__ SumsOf<Packet> sums[kThreads];
    const Part part = partOf(cut);
    SumsOf<Packet> s0;
    setZero(s0);
    SumsOf<Packet> s1 = s0, s2 = s0, s3 = s0;
    if (part.works) {
        const Packet* const at = values + part.first_row * cut.packets + part.packet;
        const uint64_t step = uint64_t{cut.lanes} * cut.packets;
        uint32_t row = part.lane;
        for (; row + 3 * cut.lanes < part.rows; row += 4 * cut.lanes) {
            const Packet* const here = at + uint64_t{row} * cut.packets;
            const Packet x0 = here[0], x1 = here[step], x2 = here[2 * step], x3 = here[3 * step];
            s0 = withSquare(s0, x0), s1 = withSquare(s1, x1), s2 = withSquare(s2, x2), s3 = withSquare(s3, x3);
        }
        for (; row < part.rows; row += cut.lanes) s0 = withSquare(s0, at[uint64_t{row} * cut.packets]);
    }
    s0 = added(added(s0, s1), added(s2, s3));
    sums[threadIdx.x] = s0;
    __syncthreads();
    if (!part.works || part.lane != 0) return;
    for (uint32_t lane = 1; lane < cut.lanes; ++lane) s0 = added(s0, sums[lane * cut.slice + threadIdx.x]);
    partials[uint64_t{part.row_block} * cut.packets + part.packet] = s0;
}

// A warp a channel.
__global__ void exponentsKernel(const float* __restrict__ partials, int32_t* __restrict__ exponents, uint32_t channels, uint32_t row_blocks) {
    const uint32_t channel = blockIdx.x * (kThreads / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (channel >= channels) return;
    float sum = 0.0F;
    for (uint32_t row_block = lane; row_block < row_blocks; row_block += 32) sum += partials[uint64_t{row_block} * channels + channel];
    for (uint32_t offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    if (lane == 0) exponents[channel] = scaledFp16Exponent(sum);
}

__device__ __forceinline__ ushort scaledValue(ushort x, float power) {
    return __half_as_ushort(thor::rounding::toFp16(__half2float(__ushort_as_half(x)) * power));
}
__device__ __forceinline__ ushort4 scaledValue(const ushort4& x, const float4& power) {
    return make_ushort4(scaledValue(x.x, power.x), scaledValue(x.y, power.y), scaledValue(x.z, power.z), scaledValue(x.w, power.w));
}
// The powers of a packet's channels, an FP32 value each.
__device__ __forceinline__ void loadPowers(const int32_t* exponents, uint32_t packet, float& power) { power = ldexpf(1.0F, exponents[packet]); }
__device__ __forceinline__ void loadPowers(const int32_t* exponents, uint32_t packet, float4& power) {
    const int4 of = reinterpret_cast<const int4*>(exponents)[packet];
    power = make_float4(ldexpf(1.0F, of.x), ldexpf(1.0F, of.y), ldexpf(1.0F, of.z), ldexpf(1.0F, of.w));
}

template <typename Packet>
__global__ void scaleKernel(const Packet* __restrict__ values, const int32_t* __restrict__ exponents, Packet* __restrict__ scaled, Cut cut) {
    const Part part = partOf(cut);
    if (!part.works) return;
    SumsOf<Packet> power;
    loadPowers(exponents, part.packet, power);
    const uint64_t first = part.first_row * cut.packets + part.packet, step = uint64_t{cut.lanes} * cut.packets;
    uint32_t row = part.lane;
    for (; row + 3 * cut.lanes < part.rows; row += 4 * cut.lanes) {
        const uint64_t here = first + uint64_t{row} * cut.packets;
        const Packet x0 = values[here], x1 = values[here + step], x2 = values[here + 2 * step], x3 = values[here + 3 * step];
        scaled[here] = scaledValue(x0, power);
        scaled[here + step] = scaledValue(x1, power);
        scaled[here + 2 * step] = scaledValue(x2, power);
        scaled[here + 3 * step] = scaledValue(x3, power);
    }
    for (; row < part.rows; row += cut.lanes) {
        const uint64_t here = first + uint64_t{row} * cut.packets;
        scaled[here] = scaledValue(values[here], power);
    }
}

__global__ void unscaleFilterKernel(const __half* __restrict__ plan, const int32_t* __restrict__ input_exponents, const int32_t* __restrict__ output_exponents,
                                    float* __restrict__ filter, uint32_t elements, uint32_t group_outputs, uint32_t taps, uint32_t group_inputs, bool turned) {
    const uint32_t e = blockIdx.x * kThreads + threadIdx.x;
    if (e >= elements) return;
    const uint32_t output = e / (taps * group_inputs), input = output / group_outputs * group_inputs + e % group_inputs;
    // The layer's from the turned one's is the turn of that one: of [inputs, taps, group_outputs], group_inputs of them a group.
    const uint32_t from = turned ? turnedFilterSource(e, group_inputs, taps, group_outputs) : e;
    filter[e] = ldexpf(__half2float(plan[from]), -(input_exponents[input] + output_exponents[output]));
}

template <typename Packet>
void launchScaled(const ScaledOperand& operand, const Cut& cut, const void* values, void* plan, const Stream& stream) {
    auto* const bytes = static_cast<uint8_t*>(plan);
    auto* const exponents = reinterpret_cast<int32_t*>(bytes + operand.exponentsAt());
    auto* const partials = reinterpret_cast<SumsOf<Packet>*>(bytes + operand.exponentsAt() + up256(uint64_t{operand.channels} * sizeof(int32_t)));
    const auto* const from = static_cast<const Packet*>(values);
    const uint32_t blocks = cut.row_blocks * cut.slices;
    sumSquaresKernel<Packet><<<blocks, kThreads, 0, stream.getStream()>>>(from, partials, cut);
    exponentsKernel<<<(operand.channels - 1) / (kThreads / 32) + 1, kThreads, 0, stream.getStream()>>>(
        reinterpret_cast<const float*>(partials), exponents, operand.channels, cut.row_blocks);
    scaleKernel<Packet><<<blocks, kThreads, 0, stream.getStream()>>>(from, exponents, static_cast<Packet*>(plan), cut);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

uint64_t ScaledOperand::exponentsAt() const { return up256(elements() * sizeof(__half)); }

uint64_t ScaledOperand::bytes() const {
    // The partial sums of whichever cut its address allows.
    uint64_t row_blocks = cutOf(*this, 1).row_blocks;
    if (inPackets(*this)) row_blocks = std::max<uint64_t>(row_blocks, cutOf(*this, 4).row_blocks);
    return exponentsAt() + up256(uint64_t{channels} * sizeof(int32_t)) + up256(row_blocks * channels * sizeof(float));
}

void launchScaledOperand(const ScaledOperand& operand, const void* values, void* plan, const Stream& stream) {
    const auto at = reinterpret_cast<uintptr_t>(values);
    if (operand.rows == 0 || operand.channels == 0 || at % sizeof(__half) != 0 || reinterpret_cast<uintptr_t>(plan) % 256 != 0) {
        throw std::invalid_argument("launchScaledOperand: rows and channels, FP16 values, and a plan's tensor at a multiple of 256 bytes.");
    }
    if (inPackets(operand) && at % sizeof(ushort4) == 0) return launchScaled<ushort4>(operand, cutOf(operand, 4), values, plan, stream);
    launchScaled<ushort>(operand, cutOf(operand, 1), values, plan, stream);
}

void launchUnscaledFilter(const UnscaledFilter& unscaled, const void* plan, const int32_t* input_exponents, const int32_t* output_exponents, void* filter,
                          const Stream& stream) {
    if (unscaled.groups == 0 || unscaled.outputs % unscaled.groups != 0 || unscaled.elements() == 0 ||
        unscaled.elements() > std::numeric_limits<uint32_t>::max() - kThreads) {
        throw std::invalid_argument("launchUnscaledFilter: a filter [outputs, taps, group_inputs] of 1 to 2^32 elements, outputs a multiple of its groups.");
    }
    const auto elements = static_cast<uint32_t>(unscaled.elements());
    unscaleFilterKernel<<<(elements - 1) / kThreads + 1, kThreads, 0, stream.getStream()>>>(
        static_cast<const __half*>(plan), input_exponents, output_exponents, static_cast<float*>(filter), elements,
        static_cast<uint32_t>(unscaled.outputs / unscaled.groups), static_cast<uint32_t>(unscaled.taps), static_cast<uint32_t>(unscaled.group_inputs),
        unscaled.turned);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ThorImplementation

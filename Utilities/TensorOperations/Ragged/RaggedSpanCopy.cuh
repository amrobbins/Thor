#pragma once

// Copies of one contiguous run of packed values per span (a batch row), with an optional fill around a copied window:
// the copy kernels of the sequence-axis slice (RaggedSequenceSlice.cu) and the dense <-> ragged adapters
// (RaggedDenseAdapters.cu). For CUDA translation units only.
//
// Span i writes destination values [destinationValue, destinationValue + spanValues). Of those, the window
// [windowBegin, windowBegin + windowValues) comes from source values [sourceValue, sourceValue + windowValues); the
// rest is the launch's fill pattern. A Spans type says where each span is (`__device__ Span span(uint64_t i) const`,
// from device offsets, so nothing is read on the host) and whether it ever fills (`static constexpr bool kFills`;
// when false every window is its whole span and the fill code is not compiled).
//
// The grid is over spans, the sequence concatenate's (RaggedSequenceConcatenate.cu): span i is given 1 <<
// lanesPerSpanLog2 consecutive threads (part of a block, or several whole blocks), which take its packets lanes x
// PacketsPerLane at a time, consecutive lanes consecutive packets; a thread issues its loads of a pass before it stores
// any. A value is packetsPerValue packets of PacketT, the largest power of two up to 16 bytes that divides the value's
// bytes and both base addresses, so every run is whole aligned packets. A large launch whose packets would be 1 or 2
// bytes moves 16-byte packets of the destination instead, its source words shifted (copyRowBytes, the concatenate's
// bytes path), the fill as 16-byte stores with byte stores at a run's edges.
//
// The fill pattern is 16 bytes that repeat with the element size from a 16-byte boundary (an element's bits, repeated).
// Every destination run starts on an element boundary and every packet is at least an element, so a packet's fill is
// the pattern's first bytes and a byte's fill is the pattern's byte at its address modulo 16.

#include "DeepLearning/Implementation/Data/Residency/DeviceResidentPacketGrid.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ThorImplementation {
namespace RaggedSpanCopy {

struct Span {
    uint64_t sourceValue;
    uint64_t destinationValue;
    uint64_t spanValues;
    uint64_t windowBegin;  // within the span
    uint64_t windowValues;
};

template <typename Spans>
struct Launch {
    Spans spans;
    const void* source;
    void* destination;
    uint64_t spanCount;
    uint64_t packetsPerValue;  // the value's bytes on the way in; packets of the kernel's PacketT (bytes for the bytes kernels)
    uint4 fill;
    uint32_t lanesPerSpanLog2;
};

// The most packets a lane takes in a pass: aligned packets, and shifted ones (two 16-byte words each until the store).
constexpr uint32_t kMaxPacketsPerLane = 4;
constexpr uint32_t kMaxShiftedPacketsPerLane = 2;

__device__ __forceinline__ uint64_t loadOffset(const void* offsets, bool offsets64, uint64_t i) {
    return offsets64 ? static_cast<const uint64_t*>(offsets)[i] : static_cast<uint64_t>(static_cast<const uint32_t*>(offsets)[i]);
}

template <typename PacketT>
__device__ __forceinline__ PacketT fillPacket(const uint4& fill) {
    PacketT packet;
    memcpy(&packet, &fill, sizeof(PacketT));
    return packet;
}

template <typename Spans, typename PacketT, typename LengthT, uint32_t PacketsPerLane>
__global__ void __launch_bounds__(DeviceResidentPacketGrid::kThreadsPerBlock) spanPacketsKernel(const __grid_constant__ Launch<Spans> launch) {
    constexpr uint32_t kThreads = DeviceResidentPacketGrid::kThreadsPerBlock;
    const uint32_t thread = blockIdx.x * kThreads + threadIdx.x;
    const uint32_t lanesPerSpan = 1U << launch.lanesPerSpanLog2;
    const LengthT lane = static_cast<LengthT>(thread & (lanesPerSpan - 1U));
    const LengthT packetsPerPass = static_cast<LengthT>(lanesPerSpan) * PacketsPerLane;
    const uint64_t spanStride = (static_cast<uint64_t>(gridDim.x) * kThreads) >> launch.lanesPerSpanLog2;
    const PacketT* const sourceValues = static_cast<const PacketT*>(launch.source);
    PacketT* const destinationValues = static_cast<PacketT*>(launch.destination);
    for (uint64_t i = thread >> launch.lanesPerSpanLog2; i < launch.spanCount; i += spanStride) {
        const Span span = launch.spans.span(i);
        const PacketT* const source = sourceValues + span.sourceValue * launch.packetsPerValue;
        PacketT* const destination = destinationValues + span.destinationValue * launch.packetsPerValue;
        const LengthT spanPackets = static_cast<LengthT>(span.spanValues * launch.packetsPerValue);
        if (spanPackets == 0) continue;
        // A span that never fills is all window: [0, spanPackets).
        const LengthT windowBegin = Spans::kFills ? static_cast<LengthT>(span.windowBegin * launch.packetsPerValue) : 0;
        const LengthT windowEnd = Spans::kFills ? windowBegin + static_cast<LengthT>(span.windowValues * launch.packetsPerValue) : spanPackets;
        LengthT pass = 0;
        while (true) {
            LengthT packet[PacketsPerLane];
            bool inSpan[PacketsPerLane];
            PacketT value[PacketsPerLane];
#pragma unroll
            for (uint32_t k = 0; k < PacketsPerLane; ++k) {
                packet[k] = pass + static_cast<LengthT>(k * lanesPerSpan) + lane;
                inSpan[k] = packet[k] < spanPackets;
                bool inWindow;
                if constexpr (Spans::kFills) {
                    inWindow = inSpan[k] && packet[k] >= windowBegin && packet[k] < windowEnd;
                    value[k] = fillPacket<PacketT>(launch.fill);
                } else {
                    inWindow = inSpan[k] && packet[k] < windowEnd;
                    value[k] = PacketT{};
                }
                if (inWindow) value[k] = source[packet[k] - windowBegin];
            }
#pragma unroll
            for (uint32_t k = 0; k < PacketsPerLane; ++k) {
                if (inSpan[k]) destination[packet[k]] = value[k];
            }
            // Break before the increment so a 32-bit packet count cannot wrap on the last pass.
            if (spanPackets - pass <= packetsPerPass) break;
            pass += packetsPerPass;
        }
    }
}

// Fill the bytes [firstByte, endByte) of a destination that starts on a 16-byte boundary: 16-byte stores between its
// first and last boundaries, byte stores before and after them (at most 15 each); lane `lane` of lanes.
template <typename LengthT>
__device__ __forceinline__ void fillRowBytes(
    uint4* __restrict__ destination, LengthT firstByte, LengthT endByte, const uint4& fill, uint32_t lane, uint32_t lanes) {
    constexpr LengthT kPacketBytes = static_cast<LengthT>(sizeof(uint4));
    uint8_t* const bytes = reinterpret_cast<uint8_t*>(destination);
    const uint8_t* const pattern = reinterpret_cast<const uint8_t*>(&fill);
    const LengthT firstBoundary = (firstByte + (kPacketBytes - 1)) & ~(kPacketBytes - 1);
    const LengthT lastBoundary = endByte & ~(kPacketBytes - 1);
    if (firstBoundary > lastBoundary) {
        for (LengthT b = firstByte + lane; b < endByte; b += lanes) bytes[b] = pattern[b & (kPacketBytes - 1)];
        return;
    }
    for (LengthT b = firstByte + lane; b < firstBoundary; b += lanes) bytes[b] = pattern[b & (kPacketBytes - 1)];
    for (LengthT b = lastBoundary + lane; b < endByte; b += lanes) bytes[b] = pattern[b & (kPacketBytes - 1)];
    for (LengthT p = firstBoundary / kPacketBytes + lane; p < lastBoundary / kPacketBytes; p += lanes) destination[p] = fill;
}

// The same runs in 16-byte packets of the destination whatever byte they start and end at (launch.packetsPerValue is
// the value's bytes). Each side is addressed from the 16-byte boundary at or before its first byte; a word that holds
// a run's first or last bytes may begin up to 15 bytes before the array or end up to 15 bytes past it, inside the
// 16-byte boundaries an allocation starts and ends on or the padding every tensor is allocated with.
template <typename Spans, typename LengthT, uint32_t PacketsPerLane>
__global__ void __launch_bounds__(DeviceResidentPacketGrid::kThreadsPerBlock) spanBytesKernel(const __grid_constant__ Launch<Spans> launch) {
    constexpr uint32_t kThreads = DeviceResidentPacketGrid::kThreadsPerBlock;
    constexpr uintptr_t kWordMask = sizeof(uint4) - 1;
    const uint32_t thread = blockIdx.x * kThreads + threadIdx.x;
    const uint32_t lanesPerSpan = 1U << launch.lanesPerSpanLog2;
    const uint32_t lane = thread & (lanesPerSpan - 1U);
    const uint64_t spanStride = (static_cast<uint64_t>(gridDim.x) * kThreads) >> launch.lanesPerSpanLog2;
    const uint64_t valueBytes = launch.packetsPerValue;
    for (uint64_t i = thread >> launch.lanesPerSpanLog2; i < launch.spanCount; i += spanStride) {
        const Span span = launch.spans.span(i);
        const uintptr_t source = reinterpret_cast<uintptr_t>(launch.source) + span.sourceValue * valueBytes;
        const uintptr_t destination = reinterpret_cast<uintptr_t>(launch.destination) + span.destinationValue * valueBytes;
        uint4* const destinationWords = reinterpret_cast<uint4*>(destination & ~kWordMask);
        const LengthT firstByte = static_cast<LengthT>(destination & kWordMask);
        const LengthT windowBegin = firstByte + static_cast<LengthT>((Spans::kFills ? span.windowBegin : 0) * valueBytes);
        const LengthT windowEnd = windowBegin + static_cast<LengthT>(span.windowValues * valueBytes);
        if constexpr (Spans::kFills) {
            const LengthT endByte = firstByte + static_cast<LengthT>(span.spanValues * valueBytes);
            if (windowBegin > firstByte) fillRowBytes<LengthT>(destinationWords, firstByte, windowBegin, launch.fill, lane, lanesPerSpan);
            if (endByte > windowEnd) fillRowBytes<LengthT>(destinationWords, windowEnd, endByte, launch.fill, lane, lanesPerSpan);
        }
        if (windowEnd == windowBegin) continue;
        DeviceResidentPacketGrid::copyRowBytes<LengthT, PacketsPerLane>(reinterpret_cast<const uint4*>(source & ~kWordMask),
                                                                        destinationWords,
                                                                        windowBegin,
                                                                        windowEnd,
                                                                        source & kWordMask,
                                                                        lane,
                                                                        lanesPerSpan);
    }
}

template <typename Spans, typename PacketT, typename LengthT, uint32_t PacketsPerLane>
void launchPackets(Launch<Spans> launch, uint32_t lanesPerSpanLog2, cudaStream_t stream) {
    launch.lanesPerSpanLog2 = lanesPerSpanLog2;
    spanPacketsKernel<Spans, PacketT, LengthT, PacketsPerLane>
        <<<DeviceResidentPacketGrid::blocksForSpans(launch.spanCount, lanesPerSpanLog2), DeviceResidentPacketGrid::kThreadsPerBlock, 0, stream>>>(
            launch);
    CUDA_CHECK(cudaGetLastError());
}

template <typename Spans, typename LengthT, uint32_t PacketsPerLane>
void launchBytes(Launch<Spans> launch, uint32_t lanesPerSpanLog2, cudaStream_t stream) {
    launch.lanesPerSpanLog2 = lanesPerSpanLog2;
    spanBytesKernel<Spans, LengthT, PacketsPerLane>
        <<<DeviceResidentPacketGrid::blocksForSpans(launch.spanCount, lanesPerSpanLog2), DeviceResidentPacketGrid::kThreadsPerBlock, 0, stream>>>(
            launch);
    CUDA_CHECK(cudaGetLastError());
}

// A lane takes 1 packet, or kMaxPacketsPerLane where that brings a launch past kSpreadMaxBlocks blocks down (fewer
// lanes a span, so fewer blocks), as in the concatenate. A span's packets are counted in 32 bits when the capacity's
// fit with room for a pass; a larger capacity takes 64-bit counts, one packet a lane: out of the ordinary range.
template <typename Spans, typename PacketT>
void launchWithPacket(Launch<Spans> launch, uint64_t capacityValues, cudaStream_t stream) {
    using namespace DeviceResidentPacketGrid;
    launch.packetsPerValue /= sizeof(PacketT);
    const uint64_t capacityPackets = capacityValues * launch.packetsPerValue;
    const uint64_t meanSpanPackets = std::max<uint64_t>(1, (capacityPackets + launch.spanCount - 1) / launch.spanCount);
    if (capacityPackets > std::numeric_limits<uint32_t>::max() - (static_cast<uint64_t>(kMaxPacketsPerLane) << kMaxLanesPerSpanLog2)) {
        if constexpr (sizeof(PacketT) >= sizeof(uint32_t)) {
            launchPackets<Spans, PacketT, uint64_t, 1>(launch, lanesPerSpanLog2For(meanSpanPackets, 1), stream);
            return;
        } else {
            THOR_UNREACHABLE();  // launchSpanCopy takes the bytes path for so large a table of 1- or 2-byte packets
        }
    }
    const uint32_t oneLog2 = lanesPerSpanLog2For(meanSpanPackets, 1);
    if (oneLog2 != 0 && blocksForSpans(launch.spanCount, oneLog2) > kSpreadMaxBlocks) {
        launchPackets<Spans, PacketT, uint32_t, kMaxPacketsPerLane>(launch, lanesPerSpanLog2For(meanSpanPackets, kMaxPacketsPerLane), stream);
    } else {
        launchPackets<Spans, PacketT, uint32_t, 1>(launch, oneLog2, stream);
    }
}

// Runs at any byte (spanBytesKernel), sized as the concatenate sizes them: a pass holds the mean span's 16-byte
// packets, with no fewer lanes than its head and tail pieces; two packets a lane where that brings a launch past
// kSpreadMaxBlocks blocks down. Byte counts in 32 bits when the capacity's fit, else 64 bits, one packet a lane.
template <typename Spans>
void launchWithBytes(Launch<Spans> launch, uint64_t capacityValues, cudaStream_t stream) {
    using namespace DeviceResidentPacketGrid;
    const uint64_t capacityBytes = capacityValues * launch.packetsPerValue;
    const uint64_t meanSpanBytes = std::max<uint64_t>(1, (capacityBytes + launch.spanCount - 1) / launch.spanCount);
    const uint64_t meanSpanPackets = meanSpanBytes / sizeof(uint4);
    const uint64_t meanSpanPieces = std::min<uint64_t>(meanSpanBytes, 4);
    const auto lanesLog2At = [&](uint32_t packetsPerLane) {
        return std::max(lanesPerSpanLog2For(meanSpanPackets, packetsPerLane), lanesPerSpanLog2For(meanSpanPieces, 1));
    };
    if (capacityBytes > std::numeric_limits<uint32_t>::max() - 2 * sizeof(uint4)) {
        launchBytes<Spans, uint64_t, 1>(launch, lanesLog2At(1), stream);
        return;
    }
    if (blocksForSpans(launch.spanCount, lanesLog2At(1)) <= kSpreadMaxBlocks || lanesLog2At(kMaxShiftedPacketsPerLane) == lanesLog2At(1)) {
        launchBytes<Spans, uint32_t, 1>(launch, lanesLog2At(1), stream);
    } else {
        launchBytes<Spans, uint32_t, kMaxShiftedPacketsPerLane>(launch, lanesLog2At(kMaxShiftedPacketsPerLane), stream);
    }
}

// The copy: launch.packetsPerValue holds the value's bytes; capacityValues bounds the spans' total (it sizes the lanes
// to the mean span and picks 32- or 64-bit counts). The packet is the largest power of two up to 16 that divides the
// value's bytes and both base addresses. Packets of 1 and 2 bytes serve a launch that kMaxPacketsPerLane of them a lane
// keep within kSpreadMaxBlocks blocks; a larger one is bound by its instructions and takes the bytes path (the
// concatenate's rule).
template <typename Spans>
void launchSpanCopy(Launch<Spans> launch, uint64_t capacityValues, cudaStream_t stream) {
    using namespace DeviceResidentPacketGrid;
    if (launch.packetsPerValue == 0 || capacityValues == 0 || launch.spanCount == 0) return;
    const uint64_t alignment = launch.packetsPerValue | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(launch.source)) |
                               static_cast<uint64_t>(reinterpret_cast<uintptr_t>(launch.destination));
    uint64_t packetBytes = 16;
    while (packetBytes > 1 && alignment % packetBytes != 0) packetBytes >>= 1;
    if (packetBytes < sizeof(uint32_t)) {
        const uint64_t capacityPackets = capacityValues * (launch.packetsPerValue / packetBytes);
        const uint64_t meanSpanPackets = std::max<uint64_t>(1, (capacityPackets + launch.spanCount - 1) / launch.spanCount);
        if (capacityPackets > std::numeric_limits<uint32_t>::max() - (static_cast<uint64_t>(kMaxPacketsPerLane) << kMaxLanesPerSpanLog2) ||
            blocksForSpans(launch.spanCount, lanesPerSpanLog2For(meanSpanPackets, kMaxPacketsPerLane)) > kSpreadMaxBlocks) {
            launchWithBytes<Spans>(launch, capacityValues, stream);
            return;
        }
    }
    switch (packetBytes) {
        case 16:
            launchWithPacket<Spans, uint4>(launch, capacityValues, stream);
            return;
        case 8:
            launchWithPacket<Spans, uint2>(launch, capacityValues, stream);
            return;
        case 4:
            launchWithPacket<Spans, uint32_t>(launch, capacityValues, stream);
            return;
        case 2:
            launchWithPacket<Spans, uint16_t>(launch, capacityValues, stream);
            return;
        default:
            launchWithPacket<Spans, uint8_t>(launch, capacityValues, stream);
            return;
    }
}

// The 16-byte fill pattern of an element whose bits are `bits` (its low elementBytes bytes, elementBytes a power of
// two up to 8).
inline uint4 fillPatternOf(uint64_t bits, uint64_t elementBytes) {
    THOR_THROW_IF_FALSE(elementBytes >= 1 && elementBytes <= 8 && (elementBytes & (elementBytes - 1)) == 0);
    unsigned char pattern[16];
    for (uint64_t i = 0; i < 16; ++i) pattern[i] = static_cast<unsigned char>(bits >> (8 * (i % elementBytes)));
    uint4 fill;
    std::memcpy(&fill, pattern, sizeof(fill));
    return fill;
}

}  // namespace RaggedSpanCopy
}  // namespace ThorImplementation

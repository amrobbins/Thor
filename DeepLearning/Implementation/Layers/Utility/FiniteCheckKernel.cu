#include "DeepLearning/Implementation/Layers/Utility/FiniteCheckKernel.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ThorImplementation {
namespace {

// Both kernels read 16-byte packets and test every element on its bits, several elements per 32-bit word (one 64-bit
// word for FP64): a value is non-finite when its magnitude bits are at or above the format's infinity, and NaN when
// above. Adding (lane sign bit - limit) to each lane's magnitude carries into the lane's sign bit exactly when the
// magnitude reaches the limit, without crossing into the next lane, so one add and an AND give a bit per element.
// E4M3 has no infinity; its NaN is magnitude 0x7F.
//
// The check (every call) only counts. Counts stay in registers; a block that saw a non-finite element reduces them in
// shared memory and adds them to the result, and a block that saw none just leaves. A clean tensor costs one read and
// no atomics.
//
// The samples (finishFiniteCheck, only when the check found something) are the lowest flat indices, in order, as the
// CPU check reports them. A second kernel's blocks take chunks of the tensor in ascending order from a counter, rank
// each chunk's non-finite elements with a shared-memory scan, and keep their own lowest K (a block's chunks ascend, so
// its first K are its lowest). They stop taking chunks once the finished chunks hold K: every chunk not yet taken lies
// above every taken one, so the K lowest are already among the taken chunks. The host merges the blocks' lists.

constexpr uint32_t kThreads = 256;
constexpr uint32_t kPacketsPerThread = 4;
constexpr uint64_t kPacketsPerIteration = static_cast<uint64_t>(kThreads) * kPacketsPerThread;  // also a sample chunk
constexpr uint32_t kMaxBlocks = 1024;
constexpr uint32_t kMaxSampleBlocks = 128;  // a search for K = 32 needs little parallelism, and each block's list is copied back
constexpr uint32_t kPacketBytes = 16;
constexpr uint32_t K_MAX = FINITE_CHECK_MAX_REPORTED_INDICES;
static_assert(kThreads > 32, "threads 0 and 32 take the head and tail");

struct BlockSamples {
    uint64_t count;
    uint64_t keys[K_MAX];  // the block's lowest keys, (flat index << 2 | kind), in order
};

struct FiniteCheckWorkspace {
    unsigned long long nextChunk;  // zeroed before each sampling
    unsigned long long found;      // non-finite elements in finished chunks (and the head); zeroed before each sampling
    uint64_t blocks;               // the sampler's grid
    BlockSamples lists[kMaxSampleBlocks];  // the sampler's blocks, each list contiguous
};

template <typename Word>
struct Format {
    Word signBits;  // the top bit of every lane
    Word nonFiniteAdd;
    Word nanAdd;
    uint32_t laneBits;
};

struct FiniteCheckLaunch {
    const uint8_t* data;
    uint64_t numElements;          // dense; for ragged, the capacity
    const void* activeValueCount;  // ragged only
    uint64_t maxTotalValues;       // ragged only
    uint64_t elementsPerValue;     // ragged only
    uint32_t headElements;         // elements before the first 16-byte boundary (at most numElements)
    uint32_t elementBytes;
    bool ragged;
    bool activeCount64;
    FiniteCheckResult* result;
};

struct SampleLaunch {
    const uint8_t* data;
    uint64_t numElements;
    uint64_t headElements;
    uint64_t bodyPackets;
    uint64_t chunks;  // body chunks; chunk `chunks` is the tail, when there is one
    uint32_t elementBytes;
    uint32_t maxReportedIndices;
    bool hasTail;
    FiniteCheckWorkspace* workspace;
};

struct Counts {
    uint32_t nan = 0;
    uint32_t positiveInfinity = 0;
    uint32_t negativeInfinity = 0;
};

__device__ __forceinline__ uint32_t popcount(uint32_t x) { return __popc(x); }
__device__ __forceinline__ uint32_t popcount(unsigned long long x) { return __popcll(x); }

template <typename Word>
struct Masks {
    Word nonFinite;
    Word nan;
    Word negativeInfinity;
};

template <typename Word>
__device__ __forceinline__ Masks<Word> masksOf(Word word, const Format<Word>& format) {
    const Word magnitude = word & ~format.signBits;
    Masks<Word> m;
    m.nonFinite = (magnitude + format.nonFiniteAdd) & format.signBits;
    m.nan = (magnitude + format.nanAdd) & format.signBits;
    m.negativeInfinity = m.nonFinite & ~m.nan & word;
    return m;
}

template <typename Word>
__device__ __forceinline__ void countPacket(uint4 packet, const Format<Word>& format, Counts& counts) {
    constexpr uint32_t kWords = kPacketBytes / sizeof(Word);
    Word words[kWords];
    memcpy(words, &packet, sizeof(packet));
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w) {
        const Masks<Word> m = masksOf(words[w], format);
        if (m.nonFinite != 0) {
            const uint32_t nan = popcount(m.nan);
            const uint32_t negative = popcount(m.negativeInfinity);
            counts.nan += nan;
            counts.negativeInfinity += negative;
            counts.positiveInfinity += popcount(m.nonFinite) - nan - negative;
        }
    }
}

template <typename Word>
__device__ __forceinline__ uint32_t nonFiniteInPacket(uint4 packet, const Format<Word>& format) {
    constexpr uint32_t kWords = kPacketBytes / sizeof(Word);
    Word words[kWords];
    memcpy(words, &packet, sizeof(packet));
    uint32_t n = 0;
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w) {
        n += popcount(masksOf(words[w], format).nonFinite);
    }
    return n;
}

// Fewer bytes than a packet, read one at a time into a zeroed packet (zero is finite in every format). Unrolled, so
// the packet stays in registers.
__device__ __forceinline__ uint4 loadPartialPacket(const uint8_t* bytes, uint32_t byteCount) {
    uint32_t words[4] = {0, 0, 0, 0};
#pragma unroll
    for (uint32_t i = 0; i < kPacketBytes; ++i) {
        if (i < byteCount) {
            words[i / 4] |= static_cast<uint32_t>(bytes[i]) << (8 * (i % 4));
        }
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
}

template <typename Word>
__global__ void __launch_bounds__(kThreads) finiteCheckKernel(const __grid_constant__ FiniteCheckLaunch launch, const Format<Word> format) {
    __shared__ uint32_t blockCounts[3];
    if (threadIdx.x < 3) {
        blockCounts[threadIdx.x] = 0;
    }
    uint64_t numElements = launch.numElements;
    if (launch.ragged) {
        const uint64_t rawActive = launch.activeCount64 ? *static_cast<const uint64_t*>(launch.activeValueCount)
                                                        : *static_cast<const uint32_t*>(launch.activeValueCount);
        numElements = (rawActive < launch.maxTotalValues ? rawActive : launch.maxTotalValues) * launch.elementsPerValue;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        launch.result->checkedElements = numElements;
    }
    const uint32_t elementBytes = launch.elementBytes;
    const uint64_t packetElements = kPacketBytes / elementBytes;
    const uint64_t headElements = launch.headElements < numElements ? launch.headElements : numElements;
    const uint64_t bodyPackets = (numElements - headElements) / packetElements;
    const uint64_t tailFirst = headElements + bodyPackets * packetElements;
    const uint4* body = reinterpret_cast<const uint4*>(launch.data + headElements * elementBytes);

    // A pass covers gridDim x 1024 packets; a thread's 4 packets in it are a grid's width (gridDim x 256) apart, so a
    // tensor too small to give every thread 4 packets spreads over more blocks (one packet a thread) rather than piling
    // onto a few.
    Counts counts;
    const uint64_t gridThreads = static_cast<uint64_t>(gridDim.x) * kThreads;
    for (uint64_t first = static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x; first < bodyPackets; first += gridThreads * kPacketsPerThread) {
        uint4 packets[kPacketsPerThread];
#pragma unroll
        for (uint32_t i = 0; i < kPacketsPerThread; ++i) {
            const uint64_t packet = first + i * gridThreads;
            if (packet < bodyPackets) {
                packets[i] = body[packet];
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < kPacketsPerThread; ++i) {
            if (first + i * gridThreads < bodyPackets) {
                countPacket(packets[i], format, counts);
            }
        }
    }
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0 && headElements != 0) {
            countPacket(loadPartialPacket(launch.data, static_cast<uint32_t>(headElements * elementBytes)), format, counts);
        } else if (threadIdx.x == 32 && tailFirst < numElements) {
            countPacket(loadPartialPacket(launch.data + tailFirst * elementBytes, static_cast<uint32_t>((numElements - tailFirst) * elementBytes)), format,
                        counts);
        }
    }

    if (!__syncthreads_or((counts.nan | counts.positiveInfinity | counts.negativeInfinity) != 0)) {
        return;
    }
    if (counts.nan != 0) atomicAdd(&blockCounts[0], counts.nan);
    if (counts.positiveInfinity != 0) atomicAdd(&blockCounts[1], counts.positiveInfinity);
    if (counts.negativeInfinity != 0) atomicAdd(&blockCounts[2], counts.negativeInfinity);
    __syncthreads();
    if (threadIdx.x == 0) {
        FiniteCheckResult* const result = launch.result;
        const unsigned long long nan = blockCounts[0], positive = blockCounts[1], negative = blockCounts[2];
        atomicAdd(reinterpret_cast<unsigned long long*>(&result->totalNonFinite), nan + positive + negative);
        if (nan != 0) atomicAdd(reinterpret_cast<unsigned long long*>(&result->nanCount), nan);
        if (positive != 0) atomicAdd(reinterpret_cast<unsigned long long*>(&result->positiveInfinityCount), positive);
        if (negative != 0) atomicAdd(reinterpret_cast<unsigned long long*>(&result->negativeInfinityCount), negative);
    }
}

__device__ __forceinline__ uint64_t sampleKey(uint64_t index, FiniteCheckSampleKind kind) {
    return (index << 2) | static_cast<uint64_t>(kind);
}

// Writes the packet's non-finite elements' keys, in index order, at ranks from `rank` while they are below k.
template <typename Word>
__device__ void emitPacketSamples(
    uint4 packet, const Format<Word>& format, uint64_t firstIndex, uint32_t& rank, uint32_t k, unsigned long long* blockSamples) {
    constexpr uint32_t kWords = kPacketBytes / sizeof(Word);
    Word words[kWords];
    memcpy(words, &packet, sizeof(packet));
    const uint64_t lanesPerWord = sizeof(Word) * 8 / format.laneBits;
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w) {
        const Masks<Word> m = masksOf(words[w], format);
        Word remaining = m.nonFinite;
        while (remaining != 0 && rank < k) {
            uint32_t bit;
            if constexpr (sizeof(Word) == 8) {
                bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(remaining))) - 1;
            } else {
                bit = static_cast<uint32_t>(__ffs(static_cast<int>(remaining))) - 1;
            }
            const Word laneBit = static_cast<Word>(1) << bit;
            remaining &= ~laneBit;
            const FiniteCheckSampleKind kind = (m.nan & laneBit) != 0                ? FiniteCheckSampleKind::NAN_VALUE
                                               : (m.negativeInfinity & laneBit) != 0 ? FiniteCheckSampleKind::NEGATIVE_INFINITY
                                                                                     : FiniteCheckSampleKind::POSITIVE_INFINITY;
            blockSamples[rank++] = sampleKey(firstIndex + w * lanesPerWord + bit / format.laneBits, kind);
        }
    }
}

template <typename Word>
__global__ void __launch_bounds__(kThreads) finiteSampleKernel(const __grid_constant__ SampleLaunch launch, const Format<Word> format) {
    __shared__ uint64_t chunk;
    __shared__ uint32_t taken;
    __shared__ uint32_t scan[2][kThreads];
    __shared__ unsigned long long blockSamples[K_MAX];
    FiniteCheckWorkspace* const workspace = launch.workspace;
    const uint32_t tid = threadIdx.x;
    const uint32_t k = launch.maxReportedIndices;
    const uint64_t endChunk = launch.chunks + (launch.hasTail ? 1 : 0);
    const uint4* body = reinterpret_cast<const uint4*>(launch.data + launch.headElements * launch.elementBytes);
    if (tid == 0) {
        taken = 0;
        if (blockIdx.x == 0) {
            workspace->blocks = gridDim.x;
            if (launch.headElements != 0) {  // the head: the lowest indices of all
                uint32_t rank = 0;
                emitPacketSamples(loadPartialPacket(launch.data, static_cast<uint32_t>(launch.headElements * launch.elementBytes)), format, 0, rank, k,
                                  blockSamples);
                taken = rank;
                atomicAdd(&workspace->found, static_cast<unsigned long long>(rank));
            }
        }
    }
    for (;;) {
        if (tid == 0) {
            const bool done = taken >= k || *static_cast<volatile unsigned long long*>(&workspace->found) >= k;
            chunk = done ? ~0ULL : atomicAdd(&workspace->nextChunk, 1ULL);
        }
        __syncthreads();
        const uint64_t c = chunk;
        if (c >= endChunk) {  // also ~0: done
            break;
        }
        const uint32_t before = taken;
        uint32_t total;
        if (c == launch.chunks) {  // the tail: the highest indices of all, one thread
            if (tid == 0) {
                const uint64_t tailFirst = launch.headElements + launch.bodyPackets * (kPacketBytes / launch.elementBytes);
                uint32_t rank = before;
                emitPacketSamples(loadPartialPacket(launch.data + tailFirst * launch.elementBytes,
                                                    static_cast<uint32_t>((launch.numElements - tailFirst) * launch.elementBytes)),
                                  format, tailFirst, rank, k, blockSamples);
                scan[0][0] = rank - before;
            }
            __syncthreads();
            total = scan[0][0];
        } else {
            // Thread t takes the chunk's packets 4t to 4t + 3, so the element order is the thread order.
            const uint64_t firstPacket = c * kPacketsPerIteration + static_cast<uint64_t>(tid) * kPacketsPerThread;
            uint4 packets[kPacketsPerThread];
            uint32_t n = 0;
#pragma unroll
            for (uint32_t j = 0; j < kPacketsPerThread; ++j) {
                packets[j] = firstPacket + j < launch.bodyPackets ? body[firstPacket + j] : make_uint4(0, 0, 0, 0);
                n += nonFiniteInPacket(packets[j], format);
            }
            if (!__syncthreads_or(n != 0)) {
                continue;  // nothing in this chunk: no scan, nothing to count (`taken` and `found` unchanged)
            }
            // Inclusive scan of n over the block (Hillis-Steele, double buffered).
            uint32_t buffer = 0;
            scan[0][tid] = n;
            __syncthreads();
            for (uint32_t offset = 1; offset < kThreads; offset <<= 1) {
                const uint32_t sum = scan[buffer][tid] + (tid >= offset ? scan[buffer][tid - offset] : 0);
                buffer ^= 1;
                scan[buffer][tid] = sum;
                __syncthreads();
            }
            total = scan[buffer][kThreads - 1];
            uint32_t rank = before + scan[buffer][tid] - n;
            if (n != 0 && rank < k) {
                const uint64_t packetElements = kPacketBytes / launch.elementBytes;
#pragma unroll
                for (uint32_t j = 0; j < kPacketsPerThread; ++j) {
                    emitPacketSamples(packets[j], format, launch.headElements + (firstPacket + j) * packetElements, rank, k, blockSamples);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            taken = min(k, before + total);
            if (total != 0) {
                atomicAdd(&workspace->found, static_cast<unsigned long long>(total));
            }
        }
    }
    if (tid < taken) {
        workspace->lists[blockIdx.x].keys[tid] = blockSamples[tid];
    }
    if (tid == 0) {
        workspace->lists[blockIdx.x].count = taken;
    }
}

template <typename Word>
Format<Word> formatOf(uint32_t laneBits, uint64_t infinityMagnitude) {
    // Each lane: sign bit - limit, for the limit infinityMagnitude (non-finite) and infinityMagnitude + 1 (NaN).
    Format<Word> format;
    format.laneBits = laneBits;
    format.signBits = 0;
    format.nonFiniteAdd = 0;
    format.nanAdd = 0;
    const uint64_t laneSign = 1ULL << (laneBits - 1);
    for (uint32_t lane = 0; lane < sizeof(Word) * 8 / laneBits; ++lane) {
        const uint32_t shift = lane * laneBits;
        format.signBits |= static_cast<Word>(laneSign) << shift;
        format.nonFiniteAdd |= static_cast<Word>(laneSign - infinityMagnitude) << shift;
        format.nanAdd |= static_cast<Word>(laneSign - infinityMagnitude - 1) << shift;
    }
    return format;
}

uint32_t elementBytesOf(DataType dataType) {
    switch (dataType) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
            return 1;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
            return 4;
        case DataType::FP64:
            return 8;
        default:
            throw std::invalid_argument("FiniteCheck GPU kernel only accepts floating-point tensor storage types.");
    }
}

Format<uint32_t> narrowFormatOf(DataType dataType) {
    switch (dataType) {
        case DataType::FP8_E4M3: {
            // No infinity: magnitude 0x7F is its NaN, so the non-finite limit and the NaN limit are both 0x7F.
            Format<uint32_t> format = formatOf<uint32_t>(8, 0x7F);
            format.nanAdd = format.nonFiniteAdd;
            return format;
        }
        case DataType::FP8_E5M2:
            return formatOf<uint32_t>(8, 0x7C);
        case DataType::FP16:
            return formatOf<uint32_t>(16, 0x7C00);
        case DataType::BF16:
            return formatOf<uint32_t>(16, 0x7F80);
        default:
            return formatOf<uint32_t>(32, 0x7F800000ULL);
    }
}

Format<unsigned long long> fp64Format() { return formatOf<unsigned long long>(64, 0x7FF0000000000000ULL); }

uint32_t headElementsOf(const void* data, uint32_t elementBytes, uint64_t numElements) {
    const uint64_t misalignment = reinterpret_cast<uintptr_t>(data) % kPacketBytes;
    THOR_THROW_IF_FALSE(misalignment % elementBytes == 0);
    return static_cast<uint32_t>(std::min<uint64_t>(numElements, misalignment == 0 ? 0 : (kPacketBytes - misalignment) / elementBytes));
}

void launchCheck(FiniteCheckLaunch launch, DataType dataType, uint64_t capacityElements, Stream stream) {
    const uint32_t elementBytes = elementBytesOf(dataType);
    launch.elementBytes = elementBytes;
    launch.headElements = headElementsOf(launch.data, elementBytes, capacityElements);
    const uint64_t packets = capacityElements / (kPacketBytes / elementBytes) + 1;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(kMaxBlocks, (packets + kThreads - 1) / kThreads));
    cudaStream_t s = stream.getStream();
    if (dataType == DataType::FP64) {
        finiteCheckKernel<unsigned long long><<<blocks, kThreads, 0, s>>>(launch, fp64Format());
    } else {
        finiteCheckKernel<uint32_t><<<blocks, kThreads, 0, s>>>(launch, narrowFormatOf(dataType));
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

uint64_t finiteCheckWorkspaceBytes() { return sizeof(FiniteCheckWorkspace); }

void launchFiniteCheck(const void *data,
                       DataType dataType,
                       uint64_t numElements,
                       uint32_t maxReportedIndices,
                       FiniteCheckResult *result,
                       Stream stream) {
    THOR_THROW_IF_FALSE(data != nullptr);
    THOR_THROW_IF_FALSE(result != nullptr);
    THOR_THROW_IF_FALSE(numElements > 0);
    THOR_THROW_IF_FALSE(maxReportedIndices <= FINITE_CHECK_MAX_REPORTED_INDICES);
    THOR_THROW_IF_FALSE(numElements < (1ULL << 62));

    FiniteCheckLaunch launch{};
    launch.data = static_cast<const uint8_t *>(data);
    launch.numElements = numElements;
    launch.ragged = false;
    launch.result = result;
    launchCheck(launch, dataType, numElements, stream);
}

void launchRaggedFiniteCheck(const void *data,
                             DataType dataType,
                             const void *activeValueCount,
                             DataType activeCountDataType,
                             uint64_t maxTotalValues,
                             uint64_t elementsPerValue,
                             uint32_t maxReportedIndices,
                             FiniteCheckResult *result,
                             Stream stream) {
    THOR_THROW_IF_FALSE(data != nullptr);
    THOR_THROW_IF_FALSE(activeValueCount != nullptr);
    THOR_THROW_IF_FALSE(result != nullptr);
    THOR_THROW_IF_FALSE(maxTotalValues > 0);
    THOR_THROW_IF_FALSE(elementsPerValue > 0);
    THOR_THROW_IF_FALSE(maxReportedIndices <= FINITE_CHECK_MAX_REPORTED_INDICES);
    THOR_THROW_IF_FALSE(maxTotalValues <= std::numeric_limits<uint64_t>::max() / elementsPerValue);
    THOR_THROW_IF_FALSE(maxTotalValues * elementsPerValue < (1ULL << 62));
    if (activeCountDataType != DataType::UINT32 && activeCountDataType != DataType::UINT64) {
        throw std::invalid_argument("Ragged FiniteCheck active count must use UINT32 or UINT64 storage.");
    }

    FiniteCheckLaunch launch{};
    launch.data = static_cast<const uint8_t *>(data);
    launch.numElements = maxTotalValues * elementsPerValue;
    launch.activeValueCount = activeValueCount;
    launch.maxTotalValues = maxTotalValues;
    launch.elementsPerValue = elementsPerValue;
    launch.ragged = true;
    launch.activeCount64 = activeCountDataType == DataType::UINT64;
    launch.result = result;
    launchCheck(launch, dataType, launch.numElements, stream);
}

void finishFiniteCheck(FiniteCheckResult &result,
                       const void *data,
                       DataType dataType,
                       void *workspace,
                       uint32_t maxReportedIndices,
                       Stream stream) {
    if (result.totalNonFinite == 0 || maxReportedIndices == 0 || result.checkedElements == 0) {
        return;
    }
    THOR_THROW_IF_FALSE(maxReportedIndices <= FINITE_CHECK_MAX_REPORTED_INDICES);
    THOR_THROW_IF_FALSE(data != nullptr && workspace != nullptr);

    SampleLaunch launch{};
    launch.data = static_cast<const uint8_t *>(data);
    launch.numElements = result.checkedElements;
    launch.elementBytes = elementBytesOf(dataType);
    launch.headElements = headElementsOf(data, launch.elementBytes, launch.numElements);
    launch.bodyPackets = (launch.numElements - launch.headElements) / (kPacketBytes / launch.elementBytes);
    launch.chunks = (launch.bodyPackets + kPacketsPerIteration - 1) / kPacketsPerIteration;
    launch.hasTail = launch.headElements + launch.bodyPackets * (kPacketBytes / launch.elementBytes) < launch.numElements;
    launch.maxReportedIndices = maxReportedIndices;
    launch.workspace = static_cast<FiniteCheckWorkspace *>(workspace);
    const uint32_t blocks =
        static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(kMaxSampleBlocks, launch.chunks + (launch.hasTail ? 1 : 0))));

    cudaStream_t s = stream.getStream();
    CUDA_CHECK(cudaMemsetAsync(workspace, 0, 2 * sizeof(unsigned long long), s));  // nextChunk, found
    if (dataType == DataType::FP64) {
        finiteSampleKernel<unsigned long long><<<blocks, kThreads, 0, s>>>(launch, fp64Format());
    } else {
        finiteSampleKernel<uint32_t><<<blocks, kThreads, 0, s>>>(launch, narrowFormatOf(dataType));
    }
    CUDA_CHECK(cudaGetLastError());

    // The grid's lists only.
    const uint64_t listBytes = offsetof(FiniteCheckWorkspace, lists) + blocks * sizeof(BlockSamples);
    std::vector<uint8_t> bytes(sizeof(FiniteCheckWorkspace));
    CUDA_CHECK(cudaMemcpyAsync(bytes.data(), workspace, listBytes, cudaMemcpyDeviceToHost, s));
    stream.synchronize();
    const FiniteCheckWorkspace *host = reinterpret_cast<const FiniteCheckWorkspace *>(bytes.data());
    THOR_THROW_IF_FALSE(host->blocks == blocks);
    std::vector<uint64_t> keys;
    for (uint64_t b = 0; b < blocks; ++b) {
        const BlockSamples &list = host->lists[b];
        THOR_THROW_IF_FALSE(list.count <= maxReportedIndices);
        keys.insert(keys.end(), list.keys, list.keys + list.count);
    }
    const uint64_t reported = std::min<uint64_t>(keys.size(), maxReportedIndices);
    std::partial_sort(keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(reported), keys.end());
    for (uint64_t i = 0; i < reported; ++i) {
        result.flatIndices[i] = keys[i] >> 2;
        result.kinds[i] = static_cast<uint32_t>(keys[i] & 3);
    }
}

}  // namespace ThorImplementation

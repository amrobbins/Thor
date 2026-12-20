#include "Utilities/TensorOperations/Ragged/RaggedGather.h"

#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ThorImplementation {
namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxPortableBlocks = 65535;

uint32_t blocksForRows(uint64_t rows) {
    if (rows == 0) return 1;
    return static_cast<uint32_t>(std::min<uint64_t>(rows, kMaxPortableBlocks));
}

void requireGpu(const Tensor& tensor, const char* name) {
    if (tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument(std::string("RaggedGather ") + name + " must use GPU placement.");
    }
}

void requireSamePlacement(const Tensor& lhs, const Tensor& rhs, const char* names) {
    if (lhs.getPlacement() != rhs.getPlacement()) {
        throw std::invalid_argument(std::string("RaggedGather ") + names + " must share one placement.");
    }
}

void validateOffsets(const Tensor& offsets, uint64_t batchSize, const char* name) {
    requireGpu(offsets, name);
    if (!isCanonicalRowPartitionOffsetDataType(offsets.getDataType())) {
        throw std::invalid_argument(std::string("RaggedGather ") + name + " must use UINT32 or UINT64 offsets.");
    }
    if (offsets.getDimensions() != std::vector<uint64_t>{batchSize + 1}) {
        throw std::invalid_argument(std::string("RaggedGather ") + name + " must have shape [batch_size + 1].");
    }
}

uint64_t elementsPerValue(const Tensor& values) {
    const std::vector<uint64_t> dimensions = values.getDimensions();
    if (dimensions.empty()) throw std::invalid_argument("RaggedGather values must have a packed leading dimension.");
    uint64_t elements = 1;
    for (uint64_t d = 1; d < dimensions.size(); ++d) {
        if (elements > std::numeric_limits<uint64_t>::max() / dimensions[d]) {
            throw std::overflow_error("RaggedGather trailing value element count overflow.");
        }
        elements *= dimensions[d];
    }
    return elements;
}

void validateForward(const Tensor& sourceValues,
                     const Tensor& sourceOffsets,
                     const Tensor& indicesValues,
                     const Tensor& indicesOffsets,
                     const Tensor& outputValues,
                     uint64_t batchSize) {
    validateOffsets(sourceOffsets, batchSize, "source offsets");
    validateOffsets(indicesOffsets, batchSize, "indices offsets");
    requireGpu(sourceValues, "source values");
    requireGpu(indicesValues, "indices values");
    requireGpu(outputValues, "output values");
    requireSamePlacement(sourceValues, sourceOffsets, "source values/offsets");
    requireSamePlacement(sourceValues, indicesValues, "source/indices values");
    requireSamePlacement(sourceValues, indicesOffsets, "source values/indices offsets");
    requireSamePlacement(sourceValues, outputValues, "source/output values");

    if (indicesValues.getDataType() != DataType::UINT32 && indicesValues.getDataType() != DataType::UINT64) {
        throw std::invalid_argument("RaggedGather indices values must use UINT32 or UINT64 dtype.");
    }
    const std::vector<uint64_t> sourceDimensions = sourceValues.getDimensions();
    const std::vector<uint64_t> outputDimensions = outputValues.getDimensions();
    if (sourceValues.getDataType() != outputValues.getDataType() || sourceDimensions.size() != outputDimensions.size() ||
        sourceDimensions.empty()) {
        throw std::invalid_argument("RaggedGather source/output values must share dtype and trailing rank.");
    }
    if (!std::equal(sourceDimensions.begin() + 1, sourceDimensions.end(), outputDimensions.begin() + 1)) {
        throw std::invalid_argument("RaggedGather source/output values must share identical trailing dimensions.");
    }
    if (indicesValues.getNumDimensions() != 1 || indicesValues.getTotalNumElements() != outputDimensions[0]) {
        throw std::invalid_argument("RaggedGather indices must be scalar packed values with the same capacity as output values.");
    }
}

void validateBackward(const Tensor& sourceOffsets,
                      const Tensor& indicesValues,
                      const Tensor& indicesOffsets,
                      const Tensor& outputGradient,
                      const Tensor& sourceGradient,
                      uint64_t batchSize) {
    validateOffsets(sourceOffsets, batchSize, "source offsets");
    validateOffsets(indicesOffsets, batchSize, "indices offsets");
    requireGpu(indicesValues, "indices values");
    requireGpu(outputGradient, "output gradient");
    requireGpu(sourceGradient, "source gradient");
    requireSamePlacement(sourceGradient, sourceOffsets, "source gradient/offsets");
    requireSamePlacement(sourceGradient, indicesValues, "source gradient/indices values");
    requireSamePlacement(sourceGradient, indicesOffsets, "source gradient/indices offsets");
    requireSamePlacement(sourceGradient, outputGradient, "source/output gradients");
    if (indicesValues.getDataType() != DataType::UINT32 && indicesValues.getDataType() != DataType::UINT64) {
        throw std::invalid_argument("RaggedGather backward indices values must use UINT32 or UINT64 dtype.");
    }
    const std::vector<uint64_t> sourceDimensions = sourceGradient.getDimensions();
    const std::vector<uint64_t> outputDimensions = outputGradient.getDimensions();
    if (sourceGradient.getDataType() != outputGradient.getDataType() || sourceDimensions.size() != outputDimensions.size() ||
        sourceDimensions.empty() ||
        !std::equal(sourceDimensions.begin() + 1, sourceDimensions.end(), outputDimensions.begin() + 1)) {
        throw std::invalid_argument("RaggedGather backward gradients must share dtype and trailing dimensions.");
    }
    if (indicesValues.getNumDimensions() != 1 || indicesValues.getTotalNumElements() != outputDimensions[0]) {
        throw std::invalid_argument("RaggedGather backward indices/output gradient packed capacities must match.");
    }
}


uint32_t laneShiftForItems(uint64_t items) {
    if (items <= 1) return 0;
    if (items <= 2) return 1;
    if (items <= 4) return 2;
    if (items <= 8) return 3;
    if (items <= 16) return 4;
    return 5;
}

uint32_t widestAlignedCopyWidth(const Tensor& sourceValues, const Tensor& outputValues, uint64_t valueBytes) {
    const uintptr_t sourceAddress = reinterpret_cast<uintptr_t>(sourceValues.getMemPtr());
    const uintptr_t outputAddress = reinterpret_cast<uintptr_t>(outputValues.getMemPtr());
    for (uint32_t width : {16U, 8U, 4U, 2U}) {
        if (valueBytes % width == 0 && sourceAddress % width == 0 && outputAddress % width == 0) return width;
    }
    return 1;
}

uint32_t validateForcedLanesPerToken(uint32_t forcedLanesPerToken) {
    if (forcedLanesPerToken == 0) return 0;
    if (forcedLanesPerToken > 32 || (forcedLanesPerToken & (forcedLanesPerToken - 1U)) != 0) {
        throw std::invalid_argument(
            "RaggedGather benchmark forced lanes-per-token must be 0 or a power of two in [1,32].");
    }
    return forcedLanesPerToken;
}

uint32_t laneShiftForSelection(uint64_t items, uint32_t forcedLanesPerToken) {
    forcedLanesPerToken = validateForcedLanesPerToken(forcedLanesPerToken);
    if (forcedLanesPerToken == 0) return laneShiftForItems(items);
    uint32_t shift = 0;
    while ((1U << shift) < forcedLanesPerToken) ++shift;
    return shift;
}

// FP16 / BF16 backward: the FP32 accumulator, in floats, a CTA holds of a row with several indices (dynamic shared
// memory). Every 16-bit launch reserves it, whatever paths its rows take, and the reservation itself costs the direct
// path: measured on an RTX 5090 (8192 single-index rows of 32 x 256 B, an L2-resident shape), 3072 floats ran 1.2x the
// time of 1024 or fewer, 2048 up to 1.07x, while rows with 8 indices ran the same at 1024, 2048 and 3072. So 1024
// (4 KiB; 6 KiB a CTA with the long-row index cache). A row with more scalars takes the touched-values path or chunks.
// The benchmark may force [1, kMaxBackwardAccumulatorFloats] (48 KiB: no opt-in attribute needed).
constexpr uint32_t kDefaultBackwardAccumulatorFloats = 1024;
constexpr uint32_t kMaxBackwardAccumulatorFloats = 12288;
// A long 16-bit row (more scalars than the accumulator) with at most this many indices accumulates only its touched
// values (accumulateSparseRowInFloat), with its indices and their leaders cached in shared memory (2 KiB).
constexpr uint32_t kSparseRowIndices = 256;
constexpr uint32_t kInvalidRowIndex = 0xFFFFFFFFU;

size_t backwardSharedBytes(uint32_t accumulatorFloats) {
    if (accumulatorFloats == 0) return 0;
    return static_cast<size_t>((accumulatorFloats + 3U) / 4U) * 16U + 2U * kSparseRowIndices * sizeof(uint32_t);
}

uint32_t backwardAccumulatorFloatsForSelection(DataType valueDataType,
                                               uint64_t sourceGradientScalars,
                                               uint32_t forcedAccumulatorFloats) {
    if (valueDataType == DataType::FP32) return 0;
    if (forcedAccumulatorFloats != 0) {
        if (forcedAccumulatorFloats > kMaxBackwardAccumulatorFloats) {
            throw std::invalid_argument("RaggedGather benchmark forced accumulator floats must be 0 or in [1, 12288].");
        }
        return forcedAccumulatorFloats;
    }
    // No row holds more scalars than the whole source-gradient capacity.
    return static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>(kDefaultBackwardAccumulatorFloats, sourceGradientScalars)));
}

uint32_t copyWidthForSelection(const Tensor& sourceValues,
                               const Tensor& outputValues,
                               uint64_t valueBytes,
                               uint32_t forcedCopyWidth) {
    if (forcedCopyWidth == 0) return widestAlignedCopyWidth(sourceValues, outputValues, valueBytes);
    if (!(forcedCopyWidth == 1 || forcedCopyWidth == 2 || forcedCopyWidth == 4 ||
          forcedCopyWidth == 8 || forcedCopyWidth == 16)) {
        throw std::invalid_argument(
            "RaggedGather benchmark forced copy width must be 0, 1, 2, 4, 8, or 16 bytes.");
    }
    const uintptr_t sourceAddress = reinterpret_cast<uintptr_t>(sourceValues.getMemPtr());
    const uintptr_t outputAddress = reinterpret_cast<uintptr_t>(outputValues.getMemPtr());
    if (valueBytes % forcedCopyWidth != 0 || sourceAddress % forcedCopyWidth != 0 ||
        outputAddress % forcedCopyWidth != 0) {
        throw std::invalid_argument(
            "RaggedGather benchmark forced copy width is incompatible with value bytes or tensor alignment.");
    }
    return forcedCopyWidth;
}

template <typename SourceOffsetT,
          typename IndexOffsetT,
          typename IndexT,
          typename CopyT,
          typename PackedIndexT,
          typename RowT,
          typename CopyIndexT>
__device__ __forceinline__ void gatherForwardRow(RowT row,
                                                 const CopyT* sourceValues,
                                                 const SourceOffsetT* sourceOffsets,
                                                 const IndexT* indicesValues,
                                                 const IndexOffsetT* indicesOffsets,
                                                 CopyT* outputValues,
                                                 CopyIndexT copyItemsPerValue,
                                                 uint32_t lanesPerToken,
                                                 uint32_t tokensPerBlock,
                                                 uint32_t tokenSlot,
                                                 uint32_t lane) {
    const SourceOffsetT sourceBegin = sourceOffsets[row];
    const SourceOffsetT sourceEnd = sourceOffsets[row + 1];
    const SourceOffsetT sourceLength = sourceEnd - sourceBegin;
    const IndexOffsetT indicesBegin = indicesOffsets[row];
    const IndexOffsetT indicesEnd = indicesOffsets[row + 1];
    const IndexOffsetT indexCount = indicesEnd - indicesBegin;
    if (static_cast<IndexOffsetT>(tokenSlot) >= indexCount) return;

    IndexOffsetT outputToken = indicesBegin + static_cast<IndexOffsetT>(tokenSlot);
    while (outputToken < indicesEnd) {
        const IndexT localIndex = indicesValues[outputToken];
        using CompareT = std::conditional_t<(sizeof(IndexT) > sizeof(SourceOffsetT)), IndexT, SourceOffsetT>;
        const bool valid = static_cast<CompareT>(localIndex) < static_cast<CompareT>(sourceLength);
        const PackedIndexT outputItemBegin =
            static_cast<PackedIndexT>(outputToken) * static_cast<PackedIndexT>(copyItemsPerValue);
        CopyT* destination = outputValues + outputItemBegin;

        if (valid) {
            const SourceOffsetT sourceToken = sourceBegin + static_cast<SourceOffsetT>(localIndex);
            const PackedIndexT sourceItemBegin =
                static_cast<PackedIndexT>(sourceToken) * static_cast<PackedIndexT>(copyItemsPerValue);
            const CopyT* source = sourceValues + sourceItemBegin;
            CopyIndexT item = static_cast<CopyIndexT>(lane);
            while (item < copyItemsPerValue) {
                destination[item] = source[item];
                const CopyIndexT remainingItems = copyItemsPerValue - item;
                if (static_cast<CopyIndexT>(lanesPerToken) >= remainingItems) break;
                item += static_cast<CopyIndexT>(lanesPerToken);
            }
        } else {
            const CopyT zero{};
            CopyIndexT item = static_cast<CopyIndexT>(lane);
            while (item < copyItemsPerValue) {
                destination[item] = zero;
                const CopyIndexT remainingItems = copyItemsPerValue - item;
                if (static_cast<CopyIndexT>(lanesPerToken) >= remainingItems) break;
                item += static_cast<CopyIndexT>(lanesPerToken);
            }
        }

        const IndexOffsetT remainingTokens = indicesEnd - outputToken;
        if (static_cast<IndexOffsetT>(tokensPerBlock) >= remainingTokens) break;
        outputToken += static_cast<IndexOffsetT>(tokensPerBlock);
    }
}

template <typename SourceOffsetT,
          typename IndexOffsetT,
          typename IndexT,
          typename CopyT,
          typename PackedIndexT,
          typename RowT,
          typename CopyIndexT>
__device__ __forceinline__ void gatherForwardRows(const CopyT* sourceValues,
                                                  const SourceOffsetT* sourceOffsets,
                                                  const IndexT* indicesValues,
                                                  const IndexOffsetT* indicesOffsets,
                                                  CopyT* outputValues,
                                                  CopyIndexT copyItemsPerValue,
                                                  uint32_t lanesPerToken,
                                                  uint32_t tokensPerBlock,
                                                  uint32_t tokenSlot,
                                                  uint32_t lane,
                                                  RowT batchSize) {
    RowT row = static_cast<RowT>(blockIdx.x);
    const RowT rowStride = static_cast<RowT>(gridDim.x);
    while (row < batchSize) {
        gatherForwardRow<SourceOffsetT, IndexOffsetT, IndexT, CopyT, PackedIndexT, RowT, CopyIndexT>(row,
                                                                                      sourceValues,
                                                                                      sourceOffsets,
                                                                                      indicesValues,
                                                                                      indicesOffsets,
                                                                                      outputValues,
                                                                                      copyItemsPerValue,
                                                                                      lanesPerToken,
                                                                                      tokensPerBlock,
                                                                                      tokenSlot,
                                                                                      lane);
        const RowT remainingRows = batchSize - row;
        if (rowStride >= remainingRows) break;
        row += rowStride;
    }
}

template <typename SourceOffsetT,
          typename IndexOffsetT,
          typename IndexT,
          typename CopyT,
          typename PackedIndexT,
          typename CopyIndexT,
          typename RowT>
__global__ void gatherKernel(const CopyT* sourceValues,
                             const SourceOffsetT* sourceOffsets,
                             const IndexT* indicesValues,
                             const IndexOffsetT* indicesOffsets,
                             CopyT* outputValues,
                             CopyIndexT copyItemsPerValue,
                             uint32_t laneShift,
                             RowT batchSize) {
    const uint32_t lanesPerToken = 1U << laneShift;
    const uint32_t tokensPerBlock = kThreads >> laneShift;
    const uint32_t tokenSlot = threadIdx.x >> laneShift;
    const uint32_t lane = threadIdx.x & (lanesPerToken - 1U);

    gatherForwardRows<SourceOffsetT, IndexOffsetT, IndexT, CopyT, PackedIndexT, RowT, CopyIndexT>(sourceValues,
                                                                                                 sourceOffsets,
                                                                                                 indicesValues,
                                                                                                 indicesOffsets,
                                                                                                 outputValues,
                                                                                                 copyItemsPerValue,
                                                                                                 lanesPerToken,
                                                                                                 tokensPerBlock,
                                                                                                 tokenSlot,
                                                                                                 lane,
                                                                                                 batchSize);
}

// FP16 / BF16 rows with more than one index accumulate in FP32 in shared memory and are rounded once, to nearest, when
// written. Native 16-bit atomics would round once per add, so a source value gathered many times would lose the small
// terms of its gradient. FP32 gradients and single-index rows have nothing to accumulate and take the direct path.
template <typename ValueT>
__device__ __forceinline__ float gradientToFloat(ValueT value);
template <>
__device__ __forceinline__ float gradientToFloat<__half>(__half value) {
    return __half2float(value);
}
template <>
__device__ __forceinline__ float gradientToFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename ValueT>
__device__ __forceinline__ ValueT gradientFromFloat(float value);
template <>
__device__ __forceinline__ __half gradientFromFloat<__half>(float value) {
    return __float2half_rn(value);
}
template <>
__device__ __forceinline__ __nv_bfloat16 gradientFromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

template <typename ValueT>
__device__ __forceinline__ uint32_t gradientBits(ValueT value);
template <>
__device__ __forceinline__ uint32_t gradientBits<__half>(__half value) {
    return __half_as_ushort(value);
}
template <>
__device__ __forceinline__ uint32_t gradientBits<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat16_as_ushort(value);
}

// Stores count consecutive scalars from destination, cooperatively across the CTA: a scalar head up to the first
// 16-byte boundary, then 16 bytes a thread a store, then a scalar tail. Scalar i comes from scalarAt(i) or, inside a
// 16-byte group starting at i, from vectorAt(i); each i is produced exactly once, by one thread.
template <typename ValueT, typename IndexT, typename ScalarFn, typename VectorFn>
__device__ __forceinline__ void storeScalarsVectorized(ValueT* destination, IndexT count, ScalarFn&& scalarAt, VectorFn&& vectorAt) {
    constexpr uint32_t kPerVector = 16U / sizeof(ValueT);
    const uint32_t misalignedValues = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(destination) & 15U) / sizeof(ValueT));
    const IndexT headWanted = static_cast<IndexT>(misalignedValues == 0U ? 0U : kPerVector - misalignedValues);
    const IndexT head = headWanted < count ? headWanted : count;
    if (static_cast<IndexT>(threadIdx.x) < head) destination[threadIdx.x] = scalarAt(static_cast<IndexT>(threadIdx.x));

    const IndexT vectorCount = (count - head) / static_cast<IndexT>(kPerVector);
    uint4* vectors = reinterpret_cast<uint4*>(destination + head);
    IndexT vector = static_cast<IndexT>(threadIdx.x);
    while (vector < vectorCount) {
        vectors[vector] = vectorAt(head + vector * static_cast<IndexT>(kPerVector));
        const IndexT remainingVectors = vectorCount - vector;
        if (static_cast<IndexT>(blockDim.x) >= remainingVectors) break;
        vector += static_cast<IndexT>(blockDim.x);
    }

    const IndexT tailBegin = head + vectorCount * static_cast<IndexT>(kPerVector);
    if (static_cast<IndexT>(threadIdx.x) < count - tailBegin)
        destination[tailBegin + threadIdx.x] = scalarAt(tailBegin + static_cast<IndexT>(threadIdx.x));
}

template <typename ValueT, typename IndexT>
__device__ __forceinline__ void zeroScalarsVectorized(ValueT* destination, IndexT count) {
    storeScalarsVectorized<ValueT, IndexT>(
        destination, count, [](IndexT) { return ValueT{}; }, [](IndexT) { return uint4{0U, 0U, 0U, 0U}; });
}

// Threads of the CTA that take part in copyScalarsVectorized for count scalars: [0, copyScalarsThreads). A bound that
// needs neither address, so a caller can keep the other threads from loading what only the copy needs.
template <typename ValueT, typename IndexT>
__device__ __forceinline__ IndexT copyScalarsThreads(IndexT count) {
    constexpr IndexT kPerVector = static_cast<IndexT>(16U / sizeof(ValueT));
    return count / kPerVector + kPerVector;
}

// Copies count consecutive scalars, cooperatively across the CTA, each scalar by exactly one thread. Where source and
// destination have the same offset from a 16-byte boundary (always, when both tensors are 16-byte aligned and a value
// is a whole number of 16-byte groups), a thread copies 16 bytes a step: one load and one store, with a scalar head
// and tail around the aligned groups. Otherwise no 16-byte load is aligned, and a thread copies a group of 16 bytes'
// worth of scalars a step, one scalar at a time.
template <typename ValueT, typename IndexT>
__device__ __forceinline__ void copyScalarsVectorized(ValueT* destination, const ValueT* source, IndexT count) {
    constexpr IndexT kPerVector = static_cast<IndexT>(16U / sizeof(ValueT));
    if (((reinterpret_cast<uintptr_t>(destination) ^ reinterpret_cast<uintptr_t>(source)) & 15U) == 0U) {
        storeScalarsVectorized<ValueT, IndexT>(
            destination,
            count,
            [&](IndexT i) { return source[i]; },
            [&](IndexT i) { return *reinterpret_cast<const uint4*>(source + i); });
        return;
    }
    const IndexT groupCount = count / kPerVector + (count % kPerVector != 0 ? 1 : 0);
    IndexT group = static_cast<IndexT>(threadIdx.x);
    while (group < groupCount) {
        const IndexT begin = group * kPerVector;
        const IndexT remainingScalars = count - begin;
        const IndexT groupScalars = remainingScalars < kPerVector ? remainingScalars : kPerVector;
        for (IndexT j = 0; j < groupScalars; ++j) destination[begin + j] = source[begin + j];
        const IndexT remainingGroups = groupCount - group;
        if (static_cast<IndexT>(blockDim.x) >= remainingGroups) break;
        group += static_cast<IndexT>(blockDim.x);
    }
}

// The row's source gradient, sourceLength x elementsPerValue scalars, in chunks of at most accumulatorFloats. The
// accumulator is all zero on entry (the kernel zeroes it once) and is left all zero. Per chunk: add every active output
// gradient element whose destination lies in the chunk (shared-memory FP32 atomics); barrier; store the chunk, rounded
// once, 16 bytes a thread where aligned, zeroing each accumulator slot as it is read; barrier (the next chunk's adds
// must not reach a slot before it is read and zeroed). Every scalar of the row is stored exactly once, so the row needs
// no zeroing pass of its own. A row that fits one chunk reads each index once; each further chunk reads the row's
// indices again but only the output-gradient elements that land in it.
template <typename IndexOffsetT, typename IndexT, typename ValueT, typename PackedIndexT, typename FeatureIndexT, typename SourceOffsetT>
__device__ __forceinline__ void accumulateRowInFloat(SourceOffsetT sourceBegin,
                                                     SourceOffsetT sourceLength,
                                                     IndexOffsetT indicesBegin,
                                                     IndexOffsetT indicesEnd,
                                                     const IndexT* indicesValues,
                                                     const ValueT* outputGradient,
                                                     ValueT* sourceGradient,
                                                     FeatureIndexT elementsPerValue,
                                                     float* accumulator,
                                                     uint32_t accumulatorFloats,
                                                     uint32_t lanesPerToken,
                                                     uint32_t tokensPerBlock,
                                                     uint32_t tokenSlot,
                                                     uint32_t lane) {
    const PackedIndexT width = static_cast<PackedIndexT>(elementsPerValue);
    const PackedIndexT rowScalarBegin = static_cast<PackedIndexT>(sourceBegin) * width;
    const PackedIndexT rowScalarCount = static_cast<PackedIndexT>(sourceLength) * width;
    if (rowScalarCount == 0) return;

    PackedIndexT chunkBegin = 0;
    while (true) {
        const PackedIndexT remainingScalars = rowScalarCount - chunkBegin;
        const uint32_t chunkLength = remainingScalars < static_cast<PackedIndexT>(accumulatorFloats)
                                         ? static_cast<uint32_t>(remainingScalars)
                                         : accumulatorFloats;
        const PackedIndexT chunkEnd = chunkBegin + static_cast<PackedIndexT>(chunkLength);

        IndexOffsetT outputToken = indicesBegin + static_cast<IndexOffsetT>(tokenSlot);
        while (outputToken < indicesEnd) {
            const IndexT localIndex = indicesValues[outputToken];
            using CompareT = std::conditional_t<(sizeof(IndexT) > sizeof(SourceOffsetT)), IndexT, SourceOffsetT>;
            if (static_cast<CompareT>(localIndex) < static_cast<CompareT>(sourceLength)) {
                // Row-relative scalar span of this token's destination. localIndex < sourceLength, so it fits.
                const PackedIndexT tokenBegin = static_cast<PackedIndexT>(localIndex) * width;
                const PackedIndexT tokenEnd = tokenBegin + width;
                if (tokenBegin < chunkEnd && tokenEnd > chunkBegin) {
                    const PackedIndexT spanBegin = tokenBegin > chunkBegin ? tokenBegin : chunkBegin;
                    const PackedIndexT spanEnd = tokenEnd < chunkEnd ? tokenEnd : chunkEnd;
                    const FeatureIndexT featureEnd = static_cast<FeatureIndexT>(spanEnd - tokenBegin);
                    const PackedIndexT outputScalarBegin = static_cast<PackedIndexT>(outputToken) * width;
                    FeatureIndexT feature = static_cast<FeatureIndexT>(spanBegin - tokenBegin) + static_cast<FeatureIndexT>(lane);
                    while (feature < featureEnd) {
                        const uint32_t slot =
                            static_cast<uint32_t>(tokenBegin + static_cast<PackedIndexT>(feature) - chunkBegin);
                        atomicAdd(&accumulator[slot],
                                  gradientToFloat(outputGradient[outputScalarBegin + static_cast<PackedIndexT>(feature)]));
                        const FeatureIndexT remainingFeatures = featureEnd - feature;
                        if (static_cast<FeatureIndexT>(lanesPerToken) >= remainingFeatures) break;
                        feature += static_cast<FeatureIndexT>(lanesPerToken);
                    }
                }
            }
            const IndexOffsetT remainingTokens = indicesEnd - outputToken;
            if (static_cast<IndexOffsetT>(tokensPerBlock) >= remainingTokens) break;
            outputToken += static_cast<IndexOffsetT>(tokensPerBlock);
        }
        __syncthreads();

        static_assert(sizeof(ValueT) == 2, "the accumulator path packs 8 16-bit values into a 16-byte store");
        storeScalarsVectorized<ValueT, uint32_t>(
            sourceGradient + rowScalarBegin + chunkBegin,
            chunkLength,
            [&](uint32_t slot) {
                const float value = accumulator[slot];
                accumulator[slot] = 0.0f;
                return gradientFromFloat<ValueT>(value);
            },
            [&](uint32_t slot) {
                float values[8];
                if ((slot & 3U) == 0U) {
                    float4* slots = reinterpret_cast<float4*>(accumulator + slot);
                    const float4 low = slots[0];
                    const float4 high = slots[1];
                    slots[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    slots[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    values[0] = low.x, values[1] = low.y, values[2] = low.z, values[3] = low.w;
                    values[4] = high.x, values[5] = high.y, values[6] = high.z, values[7] = high.w;
                } else {
                    for (uint32_t j = 0; j < 8U; ++j) {
                        values[j] = accumulator[slot + j];
                        accumulator[slot + j] = 0.0f;
                    }
                }
                uint32_t words[4];
                for (uint32_t k = 0; k < 4U; ++k) {
                    words[k] = gradientBits(gradientFromFloat<ValueT>(values[2U * k])) |
                               (gradientBits(gradientFromFloat<ValueT>(values[2U * k + 1U])) << 16U);
                }
                return uint4{words[0], words[1], words[2], words[3]};
            });
        __syncthreads();

        if (remainingScalars <= static_cast<PackedIndexT>(accumulatorFloats)) break;
        chunkBegin = chunkEnd;
    }
}

// A long row (more scalars than the accumulator holds) with at most kSparseRowIndices indices. Its work follows the
// touched values, not the row's length: the row is zeroed with 16-byte stores while its indices are cached in shared
// memory, then each index's leader (the first index of the row with the same value) is found there, by pairs spread
// over the whole CTA. Index k adds into its leader's accumulator slots, featuresPerPass of its features a pass
// (indices x featuresPerPass <= the accumulator), and each leader stores its slots, rounded once, zeroing them as it
// reads (the accumulator stays all zero between rows). The add and store loops share their token / lane mapping, and a
// barrier separates every phase.
template <typename IndexOffsetT, typename IndexT, typename ValueT, typename PackedIndexT, typename FeatureIndexT, typename SourceOffsetT>
__device__ __forceinline__ void accumulateSparseRowInFloat(SourceOffsetT sourceBegin,
                                                           SourceOffsetT sourceLength,
                                                           IndexOffsetT indicesBegin,
                                                           uint32_t indexCount,
                                                           const IndexT* indicesValues,
                                                           const ValueT* outputGradient,
                                                           ValueT* sourceGradient,
                                                           FeatureIndexT elementsPerValue,
                                                           float* accumulator,
                                                           uint32_t accumulatorFloats,
                                                           uint32_t* rowIndices,
                                                           uint32_t* leaders,
                                                           uint32_t lanesPerToken,
                                                           uint32_t tokensPerBlock,
                                                           uint32_t tokenSlot,
                                                           uint32_t lane) {
    const PackedIndexT width = static_cast<PackedIndexT>(elementsPerValue);
    zeroScalarsVectorized<ValueT, PackedIndexT>(sourceGradient + static_cast<PackedIndexT>(sourceBegin) * width,
                                                static_cast<PackedIndexT>(sourceLength) * width);
    for (uint32_t k = threadIdx.x; k < indexCount; k += blockDim.x) {
        const IndexT localIndex = indicesValues[indicesBegin + static_cast<IndexOffsetT>(k)];
        using CompareT = std::conditional_t<(sizeof(IndexT) > sizeof(SourceOffsetT)), IndexT, SourceOffsetT>;
        // The caller guarantees sourceLength < kInvalidRowIndex, so a valid index fits and never equals it.
        const bool valid = static_cast<CompareT>(localIndex) < static_cast<CompareT>(sourceLength);
        rowIndices[k] = valid ? static_cast<uint32_t>(localIndex) : kInvalidRowIndex;
        // An index leads itself until an earlier index with the same value is found below.
        leaders[k] = valid ? k : kInvalidRowIndex;
    }
    __syncthreads();

    // Leaders: every pair (k, j < k) with the same valid value lowers leaders[k] to j, so it ends at the first such j.
    // The pairs are spread over the whole CTA (pair p: k = p >> pairShift, j = p & pairMask, with 2^pairShift the
    // power of two at or above indexCount), so the depth a thread is indexCount * 2^pairShift / blockDim pairs (4 for
    // 32 indices) where a scan by index k alone would be up to k deep and leave most of the CTA waiting on it.
    // indexCount is in [2, kSparseRowIndices], so pairShift is in [1, 8] and pairCount fits 32 bits.
    const uint32_t pairShift = 32U - static_cast<uint32_t>(__clz(static_cast<int>(indexCount - 1U)));
    const uint32_t pairMask = (1U << pairShift) - 1U;
    const uint32_t pairCount = indexCount << pairShift;
    for (uint32_t pair = threadIdx.x; pair < pairCount; pair += blockDim.x) {
        const uint32_t k = pair >> pairShift;
        const uint32_t j = pair & pairMask;
        if (j >= k) continue;
        const uint32_t localIndex = rowIndices[k];
        if (localIndex != kInvalidRowIndex && rowIndices[j] == localIndex) atomicMin(&leaders[k], j);
    }
    __syncthreads();

    // indexCount <= accumulatorFloats (checked by the caller), so at least one feature a pass.
    const uint32_t slotsPerIndex = accumulatorFloats / indexCount;
    const FeatureIndexT featuresPerPass =
        elementsPerValue < static_cast<FeatureIndexT>(slotsPerIndex) ? elementsPerValue : static_cast<FeatureIndexT>(slotsPerIndex);
    FeatureIndexT featureBegin = 0;
    while (true) {
        const FeatureIndexT remainingFeatures = elementsPerValue - featureBegin;
        const FeatureIndexT passFeatures = remainingFeatures < featuresPerPass ? remainingFeatures : featuresPerPass;

        for (uint32_t k = tokenSlot; k < indexCount; k += tokensPerBlock) {
            const uint32_t leader = leaders[k];
            if (leader == kInvalidRowIndex) continue;
            const ValueT* gradient = outputGradient + (static_cast<PackedIndexT>(indicesBegin) + k) * width + featureBegin;
            float* slots = accumulator + static_cast<size_t>(leader) * static_cast<size_t>(featuresPerPass);
            for (FeatureIndexT feature = lane; feature < passFeatures; feature += lanesPerToken)
                atomicAdd(&slots[feature], gradientToFloat(gradient[feature]));
        }
        __syncthreads();

        for (uint32_t k = tokenSlot; k < indexCount; k += tokensPerBlock) {
            if (leaders[k] != k) continue;
            ValueT* destination =
                sourceGradient + (static_cast<PackedIndexT>(sourceBegin) + rowIndices[k]) * width + featureBegin;
            float* slots = accumulator + static_cast<size_t>(k) * static_cast<size_t>(featuresPerPass);
            for (FeatureIndexT feature = lane; feature < passFeatures; feature += lanesPerToken) {
                const float value = slots[feature];
                slots[feature] = 0.0f;
                destination[feature] = gradientFromFloat<ValueT>(value);
            }
        }
        __syncthreads();

        if (remainingFeatures <= featuresPerPass) break;
        featureBegin += featuresPerPass;
    }
}

template <typename SourceOffsetT,
          typename IndexOffsetT,
          typename IndexT,
          typename ValueT,
          typename PackedIndexT,
          typename FeatureIndexT,
          typename RowT>
__device__ __forceinline__ void gatherBackwardRows(const SourceOffsetT* sourceOffsets,
                                                   const IndexT* indicesValues,
                                                   const IndexOffsetT* indicesOffsets,
                                                   const ValueT* outputGradient,
                                                   ValueT* sourceGradient,
                                                   FeatureIndexT elementsPerValue,
                                                   float* accumulator,
                                                   uint32_t accumulatorFloats,
                                                   uint32_t* rowIndices,
                                                   uint32_t* leaders,
                                                   uint32_t lanesPerToken,
                                                   uint32_t tokensPerBlock,
                                                   uint32_t tokenSlot,
                                                   uint32_t lane,
                                                   RowT batchSize) {
    constexpr bool kAccumulateInFloat = !std::is_same_v<ValueT, float>;
    // The accumulating paths expect an all-zero accumulator and leave it so. A CTA zeroes it before its first such row
    // only, so CTAs whose rows all take the direct path pay nothing for it (accumulatorZeroed is CTA-uniform).
    bool accumulatorZeroed = false;
    RowT row = static_cast<RowT>(blockIdx.x);
    const RowT rowStride = static_cast<RowT>(gridDim.x);
    while (row < batchSize) {
        const SourceOffsetT sourceBegin = sourceOffsets[row];
        const SourceOffsetT sourceEnd = sourceOffsets[row + 1];
        const SourceOffsetT sourceLength = sourceEnd - sourceBegin;
        const IndexOffsetT indicesBegin = indicesOffsets[row];
        const IndexOffsetT indicesEnd = indicesOffsets[row + 1];
        const IndexOffsetT indexCount = indicesEnd - indicesBegin;

        bool accumulated = false;
        if constexpr (kAccumulateInFloat) {
            // The row's counts are the same for every thread of the CTA, so the barriers inside are uniform.
            if (!accumulatorZeroed && indexCount > static_cast<IndexOffsetT>(1)) {
                for (uint32_t i = threadIdx.x; i < accumulatorFloats; i += blockDim.x) accumulator[i] = 0.0f;
                __syncthreads();
                accumulatorZeroed = true;
            }
            const PackedIndexT rowScalars =
                static_cast<PackedIndexT>(sourceLength) * static_cast<PackedIndexT>(elementsPerValue);
            const bool sparse = indexCount > static_cast<IndexOffsetT>(1) &&
                                rowScalars > static_cast<PackedIndexT>(accumulatorFloats) &&
                                indexCount <= static_cast<IndexOffsetT>(kSparseRowIndices) &&
                                indexCount <= static_cast<IndexOffsetT>(accumulatorFloats) &&
                                static_cast<uint64_t>(sourceLength) < static_cast<uint64_t>(kInvalidRowIndex);
            if (sparse) {
                accumulateSparseRowInFloat<IndexOffsetT, IndexT, ValueT, PackedIndexT, FeatureIndexT, SourceOffsetT>(
                    sourceBegin,
                    sourceLength,
                    indicesBegin,
                    static_cast<uint32_t>(indexCount),
                    indicesValues,
                    outputGradient,
                    sourceGradient,
                    elementsPerValue,
                    accumulator,
                    accumulatorFloats,
                    rowIndices,
                    leaders,
                    lanesPerToken,
                    tokensPerBlock,
                    tokenSlot,
                    lane);
                accumulated = true;
            } else if (indexCount > static_cast<IndexOffsetT>(1)) {
                accumulateRowInFloat<IndexOffsetT, IndexT, ValueT, PackedIndexT, FeatureIndexT, SourceOffsetT>(
                    sourceBegin,
                    sourceLength,
                    indicesBegin,
                    indicesEnd,
                    indicesValues,
                    outputGradient,
                    sourceGradient,
                    elementsPerValue,
                    accumulator,
                    accumulatorFloats,
                    lanesPerToken,
                    tokensPerBlock,
                    tokenSlot,
                    lane);
                accumulated = true;
            }
        }

        if (!accumulated) {
            // The packed source row is contiguous. Zero it cooperatively in this CTA (16 bytes a thread), then use the
            // same CTA for the row's one value (a copy) or, FP32 only, its row-local scatter-add.
            const PackedIndexT rowScalarBegin =
                static_cast<PackedIndexT>(sourceBegin) * static_cast<PackedIndexT>(elementsPerValue);
            const PackedIndexT rowScalarCount =
                static_cast<PackedIndexT>(sourceLength) * static_cast<PackedIndexT>(elementsPerValue);
            zeroScalarsVectorized<ValueT, PackedIndexT>(sourceGradient + rowScalarBegin, rowScalarCount);
            __syncthreads();

            using CompareT = std::conditional_t<(sizeof(IndexT) > sizeof(SourceOffsetT)), IndexT, SourceOffsetT>;
            if (indexCount == static_cast<IndexOffsetT>(1)) {
                // One scatter destination: no other token can alias it, so the value is a plain copy. The row's zero
                // stores above are already out, and the barrier orders them before the copy's.
                if (elementsPerValue <= static_cast<FeatureIndexT>(lanesPerToken)) {
                    // At most one element a lane: the first token's lanes copy one element each (one load deep).
                    // Measured (RTX 5090, 8192 rows): the 16-byte copy below gains nothing at these widths and
                    // cost a timer step on 256-source rows of 8 and 16 elements.
                    if (tokenSlot == 0U && static_cast<FeatureIndexT>(lane) < elementsPerValue) {
                        const IndexT localIndex = indicesValues[indicesBegin];
                        if (static_cast<CompareT>(localIndex) < static_cast<CompareT>(sourceLength)) {
                            const SourceOffsetT sourceToken = sourceBegin + static_cast<SourceOffsetT>(localIndex);
                            sourceGradient[static_cast<PackedIndexT>(sourceToken) * static_cast<PackedIndexT>(elementsPerValue) +
                                           static_cast<PackedIndexT>(lane)] =
                                outputGradient[static_cast<PackedIndexT>(indicesBegin) * static_cast<PackedIndexT>(elementsPerValue) +
                                               static_cast<PackedIndexT>(lane)];
                        }
                    }
                } else if (static_cast<FeatureIndexT>(threadIdx.x) < copyScalarsThreads<ValueT, FeatureIndexT>(elementsPerValue)) {
                    // More elements than lanes (a lane would copy several, one after another): 16 bytes a thread
                    // where the addresses allow, by as many threads as the value has 16-byte groups. Only those
                    // threads load the index.
                    const IndexT localIndex = indicesValues[indicesBegin];
                    if (static_cast<CompareT>(localIndex) < static_cast<CompareT>(sourceLength)) {
                        const SourceOffsetT sourceToken = sourceBegin + static_cast<SourceOffsetT>(localIndex);
                        copyScalarsVectorized<ValueT, FeatureIndexT>(
                            sourceGradient + static_cast<PackedIndexT>(sourceToken) * static_cast<PackedIndexT>(elementsPerValue),
                            outputGradient + static_cast<PackedIndexT>(indicesBegin) * static_cast<PackedIndexT>(elementsPerValue),
                            elementsPerValue);
                    }
                }
            } else if constexpr (!kAccumulateInFloat) {
                // FP32 only: 16-bit rows with several indices accumulate above. Row-local indices may repeat, so
                // distinct output tokens can target the same source scalar: a true scatter-add dependency.
                if (static_cast<IndexOffsetT>(tokenSlot) < indexCount) {
                    IndexOffsetT outputToken = indicesBegin + static_cast<IndexOffsetT>(tokenSlot);
                    while (outputToken < indicesEnd) {
                        const IndexT localIndex = indicesValues[outputToken];
                        if (static_cast<CompareT>(localIndex) < static_cast<CompareT>(sourceLength)) {
                            const SourceOffsetT sourceToken = sourceBegin + static_cast<SourceOffsetT>(localIndex);
                            const PackedIndexT sourceScalarBegin =
                                static_cast<PackedIndexT>(sourceToken) * static_cast<PackedIndexT>(elementsPerValue);
                            const PackedIndexT outputScalarBegin =
                                static_cast<PackedIndexT>(outputToken) * static_cast<PackedIndexT>(elementsPerValue);
                            FeatureIndexT feature = static_cast<FeatureIndexT>(lane);
                            while (feature < elementsPerValue) {
                                atomicAdd(&sourceGradient[sourceScalarBegin + static_cast<PackedIndexT>(feature)],
                                          outputGradient[outputScalarBegin + static_cast<PackedIndexT>(feature)]);
                                const FeatureIndexT remainingFeatures = elementsPerValue - feature;
                                if (static_cast<FeatureIndexT>(lanesPerToken) >= remainingFeatures) break;
                                feature += static_cast<FeatureIndexT>(lanesPerToken);
                            }
                        }

                        const IndexOffsetT remainingTokens = indicesEnd - outputToken;
                        if (static_cast<IndexOffsetT>(tokensPerBlock) >= remainingTokens) break;
                        outputToken += static_cast<IndexOffsetT>(tokensPerBlock);
                    }
                }
            }
        }

        const RowT remainingRows = batchSize - row;
        if (rowStride >= remainingRows) break;
        row += rowStride;
    }
}

template <typename SourceOffsetT,
          typename IndexOffsetT,
          typename IndexT,
          typename ValueT,
          typename PackedIndexT,
          typename FeatureIndexT,
          typename RowT>
// Six 256-thread CTAs a multiprocessor (1536 threads, 40 registers a thread): the direct path (single-index rows)
// needs the occupancy, and the accumulating paths must not raise the register count for it.
__global__ void __launch_bounds__(kThreads, 6) gatherBackwardKernel(const SourceOffsetT* sourceOffsets,
                                     const IndexT* indicesValues,
                                     const IndexOffsetT* indicesOffsets,
                                     const ValueT* outputGradient,
                                     ValueT* sourceGradient,
                                     FeatureIndexT elementsPerValue,
                                     uint32_t accumulatorFloats,
                                     uint32_t laneShift,
                                     RowT batchSize) {
    // float4 so the accumulator is 16-byte aligned for the vectorized store. The long-row index cache and leaders
    // follow it (16-bit values only; see backwardSharedBytes).
    extern __shared__ float4 raggedGatherBackwardAccumulator4[];
    float* raggedGatherBackwardAccumulator = reinterpret_cast<float*>(raggedGatherBackwardAccumulator4);
    uint32_t* rowIndices = reinterpret_cast<uint32_t*>(raggedGatherBackwardAccumulator4 + (accumulatorFloats + 3U) / 4U);
    uint32_t* leaders = rowIndices + kSparseRowIndices;
    const uint32_t lanesPerToken = 1U << laneShift;
    const uint32_t tokensPerBlock = kThreads >> laneShift;
    const uint32_t tokenSlot = threadIdx.x >> laneShift;
    const uint32_t lane = threadIdx.x & (lanesPerToken - 1U);

    gatherBackwardRows<SourceOffsetT, IndexOffsetT, IndexT, ValueT, PackedIndexT, FeatureIndexT, RowT>(
        sourceOffsets,
        indicesValues,
        indicesOffsets,
        outputGradient,
        sourceGradient,
        elementsPerValue,
        raggedGatherBackwardAccumulator,
        accumulatorFloats,
        rowIndices,
        leaders,
        lanesPerToken,
        tokensPerBlock,
        tokenSlot,
        lane,
        batchSize);
}

template <typename SourceOffsetT,
          typename IndexOffsetT,
          typename IndexT,
          typename CopyT,
          typename PackedIndexT,
          typename CopyIndexT>
void launchGatherCopyIndexTyped(const Tensor& sourceValues,
                                const Tensor& sourceOffsets,
                                const Tensor& indicesValues,
                                const Tensor& indicesOffsets,
                                Tensor& outputValues,
                                uint64_t copyItemsPerValue,
                                uint32_t forcedLanesPerToken,
                                uint64_t batchSize,
                                Stream& stream) {
    const uint32_t blocks = blocksForRows(batchSize);
    const uint32_t laneShift = laneShiftForSelection(copyItemsPerValue, forcedLanesPerToken);
    if (batchSize <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        gatherKernel<SourceOffsetT, IndexOffsetT, IndexT, CopyT, PackedIndexT, CopyIndexT, uint32_t>
            <<<blocks, kThreads, 0, stream.getStream()>>>(reinterpret_cast<const CopyT*>(sourceValues.getMemPtr()),
                                                         sourceOffsets.getMemPtr<SourceOffsetT>(),
                                                         indicesValues.getMemPtr<IndexT>(),
                                                         indicesOffsets.getMemPtr<IndexOffsetT>(),
                                                         reinterpret_cast<CopyT*>(outputValues.getMemPtr()),
                                                         static_cast<CopyIndexT>(copyItemsPerValue),
                                                         laneShift,
                                                         static_cast<uint32_t>(batchSize));
    } else {
        gatherKernel<SourceOffsetT, IndexOffsetT, IndexT, CopyT, PackedIndexT, CopyIndexT, uint64_t>
            <<<blocks, kThreads, 0, stream.getStream()>>>(reinterpret_cast<const CopyT*>(sourceValues.getMemPtr()),
                                                         sourceOffsets.getMemPtr<SourceOffsetT>(),
                                                         indicesValues.getMemPtr<IndexT>(),
                                                         indicesOffsets.getMemPtr<IndexOffsetT>(),
                                                         reinterpret_cast<CopyT*>(outputValues.getMemPtr()),
                                                         static_cast<CopyIndexT>(copyItemsPerValue),
                                                         laneShift,
                                                         batchSize);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename SourceOffsetT, typename IndexOffsetT, typename IndexT, typename CopyT>
void launchGatherCopyTyped(const Tensor& sourceValues,
                           const Tensor& sourceOffsets,
                           const Tensor& indicesValues,
                           const Tensor& indicesOffsets,
                           Tensor& outputValues,
                           uint64_t copyItemsPerValue,
                           uint32_t copyWidth,
                           uint32_t forcedLanesPerToken,
                           uint64_t batchSize,
                           Stream& stream) {
    const uint64_t sourcePackedItems = sourceValues.getArraySizeInBytes() / copyWidth;
    const uint64_t outputPackedItems = outputValues.getArraySizeInBytes() / copyWidth;
    const uint64_t maxPackedItems = std::max({sourcePackedItems, outputPackedItems, copyItemsPerValue});
    if (maxPackedItems <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        launchGatherCopyIndexTyped<SourceOffsetT, IndexOffsetT, IndexT, CopyT, uint32_t, uint32_t>(sourceValues,
                                                                                                  sourceOffsets,
                                                                                                  indicesValues,
                                                                                                  indicesOffsets,
                                                                                                  outputValues,
                                                                                                  copyItemsPerValue,
                                                                                                  forcedLanesPerToken,
                                                                                                  batchSize,
                                                                                                  stream);
    } else if (copyItemsPerValue <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        launchGatherCopyIndexTyped<SourceOffsetT, IndexOffsetT, IndexT, CopyT, uint64_t, uint32_t>(sourceValues,
                                                                                                  sourceOffsets,
                                                                                                  indicesValues,
                                                                                                  indicesOffsets,
                                                                                                  outputValues,
                                                                                                  copyItemsPerValue,
                                                                                                  forcedLanesPerToken,
                                                                                                  batchSize,
                                                                                                  stream);
    } else {
        launchGatherCopyIndexTyped<SourceOffsetT, IndexOffsetT, IndexT, CopyT, uint64_t, uint64_t>(sourceValues,
                                                                                                  sourceOffsets,
                                                                                                  indicesValues,
                                                                                                  indicesOffsets,
                                                                                                  outputValues,
                                                                                                  copyItemsPerValue,
                                                                                                  forcedLanesPerToken,
                                                                                                  batchSize,
                                                                                                  stream);
    }
}

template <typename SourceOffsetT, typename IndexOffsetT, typename IndexT>
void launchGatherTyped(const Tensor& sourceValues,
                       const Tensor& sourceOffsets,
                       const Tensor& indicesValues,
                       const Tensor& indicesOffsets,
                       Tensor& outputValues,
                       uint64_t batchSize,
                       uint32_t forcedCopyWidth,
                       uint32_t forcedLanesPerToken,
                       Stream& stream) {
    const uint64_t trailingElements = elementsPerValue(sourceValues);
    const uint64_t elementBytes = TensorDescriptor::getElementSizeInBytes(sourceValues.getDataType());
    if (trailingElements > std::numeric_limits<uint64_t>::max() / elementBytes) {
        throw std::overflow_error("RaggedGather trailing value byte count overflow.");
    }
    const uint64_t valueBytes = trailingElements * elementBytes;
    const uint32_t copyWidth = copyWidthForSelection(sourceValues, outputValues, valueBytes, forcedCopyWidth);
    const uint64_t copyItemsPerValue = valueBytes / copyWidth;

    switch (copyWidth) {
        case 16:
            launchGatherCopyTyped<SourceOffsetT, IndexOffsetT, IndexT, uint4>(sourceValues,
                                                                            sourceOffsets,
                                                                            indicesValues,
                                                                            indicesOffsets,
                                                                            outputValues,
                                                                            copyItemsPerValue,
                                                                            copyWidth,
                                                                            forcedLanesPerToken,
                                                                            batchSize,
                                                                            stream);
            return;
        case 8:
            launchGatherCopyTyped<SourceOffsetT, IndexOffsetT, IndexT, uint64_t>(sourceValues,
                                                                                sourceOffsets,
                                                                                indicesValues,
                                                                                indicesOffsets,
                                                                                outputValues,
                                                                                copyItemsPerValue,
                                                                                copyWidth,
                                                                                forcedLanesPerToken,
                                                                                batchSize,
                                                                                stream);
            return;
        case 4:
            launchGatherCopyTyped<SourceOffsetT, IndexOffsetT, IndexT, uint32_t>(sourceValues,
                                                                                sourceOffsets,
                                                                                indicesValues,
                                                                                indicesOffsets,
                                                                                outputValues,
                                                                                copyItemsPerValue,
                                                                                copyWidth,
                                                                                forcedLanesPerToken,
                                                                                batchSize,
                                                                                stream);
            return;
        case 2:
            launchGatherCopyTyped<SourceOffsetT, IndexOffsetT, IndexT, uint16_t>(sourceValues,
                                                                                sourceOffsets,
                                                                                indicesValues,
                                                                                indicesOffsets,
                                                                                outputValues,
                                                                                copyItemsPerValue,
                                                                                copyWidth,
                                                                                forcedLanesPerToken,
                                                                                batchSize,
                                                                                stream);
            return;
        default:
            launchGatherCopyTyped<SourceOffsetT, IndexOffsetT, IndexT, uint8_t>(sourceValues,
                                                                               sourceOffsets,
                                                                               indicesValues,
                                                                               indicesOffsets,
                                                                               outputValues,
                                                                               copyItemsPerValue,
                                                                               copyWidth,
                                                                               forcedLanesPerToken,
                                                                               batchSize,
                                                                               stream);
            return;
    }
}

template <typename SourceOffsetT,
          typename IndexOffsetT,
          typename IndexT,
          typename ValueT,
          typename PackedIndexT,
          typename FeatureIndexT>
void launchBackwardPackedTyped(const Tensor& sourceOffsets,
                               const Tensor& indicesValues,
                               const Tensor& indicesOffsets,
                               const Tensor& outputGradient,
                               Tensor& sourceGradient,
                               uint64_t trailingElements,
                               uint32_t forcedLanesPerToken,
                               uint32_t forcedAccumulatorFloats,
                               uint64_t batchSize,
                               Stream& stream) {
    const uint32_t laneShift = laneShiftForSelection(trailingElements, forcedLanesPerToken);
    const uint32_t blocks = blocksForRows(batchSize);
    const uint32_t accumulatorFloats = backwardAccumulatorFloatsForSelection(
        sourceGradient.getDataType(), sourceGradient.getTotalNumElements(), forcedAccumulatorFloats);
    const size_t sharedBytes = backwardSharedBytes(accumulatorFloats);
    if (batchSize <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        gatherBackwardKernel<SourceOffsetT, IndexOffsetT, IndexT, ValueT, PackedIndexT, FeatureIndexT, uint32_t>
            <<<blocks, kThreads, sharedBytes, stream.getStream()>>>(sourceOffsets.getMemPtr<SourceOffsetT>(),
                                                         indicesValues.getMemPtr<IndexT>(),
                                                         indicesOffsets.getMemPtr<IndexOffsetT>(),
                                                         outputGradient.getMemPtr<ValueT>(),
                                                         sourceGradient.getMemPtr<ValueT>(),
                                                         static_cast<FeatureIndexT>(trailingElements),
                                                         accumulatorFloats,
                                                         laneShift,
                                                         static_cast<uint32_t>(batchSize));
    } else {
        gatherBackwardKernel<SourceOffsetT, IndexOffsetT, IndexT, ValueT, PackedIndexT, FeatureIndexT, uint64_t>
            <<<blocks, kThreads, sharedBytes, stream.getStream()>>>(sourceOffsets.getMemPtr<SourceOffsetT>(),
                                                         indicesValues.getMemPtr<IndexT>(),
                                                         indicesOffsets.getMemPtr<IndexOffsetT>(),
                                                         outputGradient.getMemPtr<ValueT>(),
                                                         sourceGradient.getMemPtr<ValueT>(),
                                                         static_cast<FeatureIndexT>(trailingElements),
                                                         accumulatorFloats,
                                                         laneShift,
                                                         batchSize);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename SourceOffsetT, typename IndexOffsetT, typename IndexT, typename ValueT>
void launchBackwardTyped(const Tensor& sourceOffsets,
                         const Tensor& indicesValues,
                         const Tensor& indicesOffsets,
                         const Tensor& outputGradient,
                         Tensor& sourceGradient,
                         uint64_t batchSize,
                         uint32_t forcedLanesPerToken,
                         uint32_t forcedAccumulatorFloats,
                         Stream& stream) {
    const uint64_t trailingElements = elementsPerValue(sourceGradient);
    const uint64_t maxPackedScalars = std::max(sourceGradient.getTotalNumElements(), outputGradient.getTotalNumElements());
    const uint64_t packedIndexRequirement = std::max(maxPackedScalars, trailingElements);
    if (packedIndexRequirement <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        launchBackwardPackedTyped<SourceOffsetT, IndexOffsetT, IndexT, ValueT, uint32_t, uint32_t>(sourceOffsets,
                                                                                                  indicesValues,
                                                                                                  indicesOffsets,
                                                                                                  outputGradient,
                                                                                                  sourceGradient,
                                                                                                  trailingElements,
                                                                                                  forcedLanesPerToken,
                                                                                                  forcedAccumulatorFloats,
                                                                                                  batchSize,
                                                                                                  stream);
    } else if (trailingElements <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        launchBackwardPackedTyped<SourceOffsetT, IndexOffsetT, IndexT, ValueT, uint64_t, uint32_t>(sourceOffsets,
                                                                                                  indicesValues,
                                                                                                  indicesOffsets,
                                                                                                  outputGradient,
                                                                                                  sourceGradient,
                                                                                                  trailingElements,
                                                                                                  forcedLanesPerToken,
                                                                                                  forcedAccumulatorFloats,
                                                                                                  batchSize,
                                                                                                  stream);
    } else {
        launchBackwardPackedTyped<SourceOffsetT, IndexOffsetT, IndexT, ValueT, uint64_t, uint64_t>(sourceOffsets,
                                                                                                  indicesValues,
                                                                                                  indicesOffsets,
                                                                                                  outputGradient,
                                                                                                  sourceGradient,
                                                                                                  trailingElements,
                                                                                                  forcedLanesPerToken,
                                                                                                  forcedAccumulatorFloats,
                                                                                                  batchSize,
                                                                                                  stream);
    }
}

template <typename SourceOffsetT, typename IndexOffsetT>
void dispatchForwardIndex(const Tensor& sourceValues,
                          const Tensor& sourceOffsets,
                          const Tensor& indicesValues,
                          const Tensor& indicesOffsets,
                          Tensor& outputValues,
                          uint64_t batchSize,
                          uint32_t forcedCopyWidth,
                          uint32_t forcedLanesPerToken,
                          Stream& stream) {
    if (indicesValues.getDataType() == DataType::UINT32) {
        launchGatherTyped<SourceOffsetT, IndexOffsetT, uint32_t>(
            sourceValues, sourceOffsets, indicesValues, indicesOffsets, outputValues, batchSize,
            forcedCopyWidth, forcedLanesPerToken, stream);
    } else {
        launchGatherTyped<SourceOffsetT, IndexOffsetT, uint64_t>(
            sourceValues, sourceOffsets, indicesValues, indicesOffsets, outputValues, batchSize,
            forcedCopyWidth, forcedLanesPerToken, stream);
    }
}

template <typename SourceOffsetT, typename IndexOffsetT, typename ValueT>
void dispatchBackwardIndex(const Tensor& sourceOffsets,
                           const Tensor& indicesValues,
                           const Tensor& indicesOffsets,
                           const Tensor& outputGradient,
                           Tensor& sourceGradient,
                           uint64_t batchSize,
                           uint32_t forcedLanesPerToken,
                           uint32_t forcedAccumulatorFloats,
                           Stream& stream) {
    if (indicesValues.getDataType() == DataType::UINT32) {
        launchBackwardTyped<SourceOffsetT, IndexOffsetT, uint32_t, ValueT>(
            sourceOffsets, indicesValues, indicesOffsets, outputGradient, sourceGradient, batchSize,
            forcedLanesPerToken, forcedAccumulatorFloats, stream);
    } else {
        launchBackwardTyped<SourceOffsetT, IndexOffsetT, uint64_t, ValueT>(
            sourceOffsets, indicesValues, indicesOffsets, outputGradient, sourceGradient, batchSize,
            forcedLanesPerToken, forcedAccumulatorFloats, stream);
    }
}

template <typename SourceOffsetT>
void dispatchForwardIndexOffsets(const Tensor& sourceValues,
                                 const Tensor& sourceOffsets,
                                 const Tensor& indicesValues,
                                 const Tensor& indicesOffsets,
                                 Tensor& outputValues,
                                 uint64_t batchSize,
                                 uint32_t forcedCopyWidth,
                                 uint32_t forcedLanesPerToken,
                                 Stream& stream) {
    if (indicesOffsets.getDataType() == DataType::UINT32) {
        dispatchForwardIndex<SourceOffsetT, uint32_t>(
            sourceValues, sourceOffsets, indicesValues, indicesOffsets, outputValues, batchSize,
            forcedCopyWidth, forcedLanesPerToken, stream);
    } else {
        dispatchForwardIndex<SourceOffsetT, uint64_t>(
            sourceValues, sourceOffsets, indicesValues, indicesOffsets, outputValues, batchSize,
            forcedCopyWidth, forcedLanesPerToken, stream);
    }
}

template <typename SourceOffsetT, typename ValueT>
void dispatchBackwardIndexOffsets(const Tensor& sourceOffsets,
                                  const Tensor& indicesValues,
                                  const Tensor& indicesOffsets,
                                  const Tensor& outputGradient,
                                  Tensor& sourceGradient,
                                  uint64_t batchSize,
                                  uint32_t forcedLanesPerToken,
                                  uint32_t forcedAccumulatorFloats,
                                  Stream& stream) {
    if (indicesOffsets.getDataType() == DataType::UINT32) {
        dispatchBackwardIndex<SourceOffsetT, uint32_t, ValueT>(
            sourceOffsets, indicesValues, indicesOffsets, outputGradient, sourceGradient, batchSize,
            forcedLanesPerToken, forcedAccumulatorFloats, stream);
    } else {
        dispatchBackwardIndex<SourceOffsetT, uint64_t, ValueT>(
            sourceOffsets, indicesValues, indicesOffsets, outputGradient, sourceGradient, batchSize,
            forcedLanesPerToken, forcedAccumulatorFloats, stream);
    }
}

}  // namespace

void launchRaggedGather(const Tensor& source_values,
                        const Tensor& source_offsets,
                        const Tensor& indices_values,
                        const Tensor& indices_offsets,
                        Tensor& output_values,
                        uint64_t batch_size,
                        Stream& stream) {
    validateForward(source_values, source_offsets, indices_values, indices_offsets, output_values, batch_size);
    ScopedGpu scopedGpu(stream.getGpuNum());
    if (source_offsets.getDataType() == DataType::UINT32) {
        dispatchForwardIndexOffsets<uint32_t>(
            source_values, source_offsets, indices_values, indices_offsets, output_values, batch_size, 0, 0, stream);
    } else {
        dispatchForwardIndexOffsets<uint64_t>(
            source_values, source_offsets, indices_values, indices_offsets, output_values, batch_size, 0, 0, stream);
    }
}

void launchRaggedGatherBackward(const Tensor& source_offsets,
                                const Tensor& indices_values,
                                const Tensor& indices_offsets,
                                const Tensor& output_gradient,
                                Tensor& source_gradient,
                                uint64_t batch_size,
                                Stream& stream) {
    validateBackward(source_offsets, indices_values, indices_offsets, output_gradient, source_gradient, batch_size);

    ScopedGpu scopedGpu(stream.getGpuNum());
    auto launchForValueType = [&](auto typeTag) {
        using ValueT = decltype(typeTag);
        if (source_offsets.getDataType() == DataType::UINT32) {
            dispatchBackwardIndexOffsets<uint32_t, ValueT>(
                source_offsets, indices_values, indices_offsets, output_gradient, source_gradient, batch_size, 0, 0, stream);
        } else {
            dispatchBackwardIndexOffsets<uint64_t, ValueT>(
                source_offsets, indices_values, indices_offsets, output_gradient, source_gradient, batch_size, 0, 0, stream);
        }
    };

    switch (source_gradient.getDataType()) {
        case DataType::FP16:
            launchForValueType(__half{});
            return;
        case DataType::BF16:
            launchForValueType(__nv_bfloat16{});
            return;
        case DataType::FP32:
            launchForValueType(float{});
            return;
        default:
            throw std::invalid_argument("RaggedGather backward supports only FP16, BF16, and FP32 feature gradients.");
    }
}

RaggedGatherForwardBenchmarkLaunchInfo raggedGatherForwardLaunchInfoForBenchmark(
    const Tensor& source_values,
    const Tensor& output_values,
    uint64_t batch_size,
    uint32_t forced_copy_width_bytes,
    uint32_t forced_lanes_per_token) {
    requireGpu(source_values, "source values");
    requireGpu(output_values, "output values");
    requireSamePlacement(source_values, output_values, "source/output values");
    const std::vector<uint64_t> sourceDimensions = source_values.getDimensions();
    const std::vector<uint64_t> outputDimensions = output_values.getDimensions();
    if (source_values.getDataType() != output_values.getDataType() || sourceDimensions.size() != outputDimensions.size() ||
        sourceDimensions.empty() ||
        !std::equal(sourceDimensions.begin() + 1, sourceDimensions.end(), outputDimensions.begin() + 1)) {
        throw std::invalid_argument("RaggedGather benchmark source/output values must share dtype and trailing dimensions.");
    }
    const uint64_t trailingElements = elementsPerValue(source_values);
    const uint64_t elementBytes = TensorDescriptor::getElementSizeInBytes(source_values.getDataType());
    if (trailingElements > std::numeric_limits<uint64_t>::max() / elementBytes)
        throw std::overflow_error("RaggedGather benchmark trailing value byte count overflow.");
    const uint64_t valueBytes = trailingElements * elementBytes;
    const uint32_t copyWidth = copyWidthForSelection(source_values, output_values, valueBytes, forced_copy_width_bytes);
    const uint64_t copyItems = valueBytes / copyWidth;
    const uint32_t laneShift = laneShiftForSelection(copyItems, forced_lanes_per_token);
    const uint32_t lanes = 1U << laneShift;
    return RaggedGatherForwardBenchmarkLaunchInfo{
        blocksForRows(batch_size), copyWidth, lanes, kThreads / lanes, copyItems};
}

RaggedGatherBackwardBenchmarkLaunchInfo raggedGatherBackwardLaunchInfoForBenchmark(
    const Tensor& source_gradient,
    uint64_t batch_size,
    uint32_t forced_lanes_per_token,
    uint32_t forced_accumulator_floats) {
    requireGpu(source_gradient, "source gradient");
    const uint64_t trailingElements = elementsPerValue(source_gradient);
    const uint32_t laneShift = laneShiftForSelection(trailingElements, forced_lanes_per_token);
    const uint32_t lanes = 1U << laneShift;
    const uint32_t accumulatorFloats = backwardAccumulatorFloatsForSelection(
        source_gradient.getDataType(), source_gradient.getTotalNumElements(), forced_accumulator_floats);
    return RaggedGatherBackwardBenchmarkLaunchInfo{
        blocksForRows(batch_size), lanes, kThreads / lanes, trailingElements, accumulatorFloats};
}

void launchRaggedGatherForBenchmark(const Tensor& source_values,
                                    const Tensor& source_offsets,
                                    const Tensor& indices_values,
                                    const Tensor& indices_offsets,
                                    Tensor& output_values,
                                    uint64_t batch_size,
                                    uint32_t forced_copy_width_bytes,
                                    uint32_t forced_lanes_per_token,
                                    Stream& stream) {
    validateForward(source_values, source_offsets, indices_values, indices_offsets, output_values, batch_size);
    ScopedGpu scopedGpu(stream.getGpuNum());
    if (source_offsets.getDataType() == DataType::UINT32) {
        dispatchForwardIndexOffsets<uint32_t>(source_values,
                                              source_offsets,
                                              indices_values,
                                              indices_offsets,
                                              output_values,
                                              batch_size,
                                              forced_copy_width_bytes,
                                              forced_lanes_per_token,
                                              stream);
    } else {
        dispatchForwardIndexOffsets<uint64_t>(source_values,
                                              source_offsets,
                                              indices_values,
                                              indices_offsets,
                                              output_values,
                                              batch_size,
                                              forced_copy_width_bytes,
                                              forced_lanes_per_token,
                                              stream);
    }
}

void launchRaggedGatherBackwardForBenchmark(const Tensor& source_offsets,
                                            const Tensor& indices_values,
                                            const Tensor& indices_offsets,
                                            const Tensor& output_gradient,
                                            Tensor& source_gradient,
                                            uint64_t batch_size,
                                            uint32_t forced_lanes_per_token,
                                            Stream& stream,
                                            uint32_t forced_accumulator_floats) {
    validateBackward(source_offsets, indices_values, indices_offsets, output_gradient, source_gradient, batch_size);
    ScopedGpu scopedGpu(stream.getGpuNum());
    auto launchForValueType = [&](auto typeTag) {
        using ValueT = decltype(typeTag);
        if (source_offsets.getDataType() == DataType::UINT32) {
            dispatchBackwardIndexOffsets<uint32_t, ValueT>(source_offsets,
                                                           indices_values,
                                                           indices_offsets,
                                                           output_gradient,
                                                           source_gradient,
                                                           batch_size,
                                                           forced_lanes_per_token,
                                                           forced_accumulator_floats,
                                                           stream);
        } else {
            dispatchBackwardIndexOffsets<uint64_t, ValueT>(source_offsets,
                                                           indices_values,
                                                           indices_offsets,
                                                           output_gradient,
                                                           source_gradient,
                                                           batch_size,
                                                           forced_lanes_per_token,
                                                           forced_accumulator_floats,
                                                           stream);
        }
    };
    switch (source_gradient.getDataType()) {
        case DataType::FP16: launchForValueType(__half{}); return;
        case DataType::BF16: launchForValueType(__nv_bfloat16{}); return;
        case DataType::FP32: launchForValueType(float{}); return;
        default:
            throw std::invalid_argument("RaggedGather backward supports only FP16, BF16, and FP32 feature gradients.");
    }
}

}  // namespace ThorImplementation

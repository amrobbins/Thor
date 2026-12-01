#include "Utilities/TensorOperations/Masking/BatchValidity.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace ThorImplementation {
namespace {

uint64_t requireBatchCapacity(const Tensor& tensor, uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(tensor.isInitialized());
    THOR_THROW_IF_FALSE(tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU);
    THOR_THROW_IF_FALSE(tensor.isDenseContiguous());
    const std::vector<uint64_t> dimensions = tensor.getDimensions();
    THOR_THROW_IF_FALSE(!dimensions.empty());
    THOR_THROW_IF_FALSE(dimensions.front() >= 1);
    THOR_THROW_IF_FALSE(dimensions.front() <= std::numeric_limits<uint32_t>::max());
    THOR_THROW_IF_FALSE(validExampleCount >= 1);
    THOR_THROW_IF_FALSE(validExampleCount <= dimensions.front());
    return dimensions.front();
}

__global__ void writeBatchValidityMaskKernel(float* values,
                                             uint64_t elementsPerExample,
                                             uint32_t batchCapacity,
                                             uint32_t validExampleCount) {
    const uint64_t totalElements = elementsPerExample * batchCapacity;
    for (uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < totalElements;
         index += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const uint32_t example = static_cast<uint32_t>(index / elementsPerExample);
        values[index] = example < validExampleCount ? 1.0f : 0.0f;
    }
}

// Every tail word copies the word at the same position of the last valid row. Word is uint4 when a row is a multiple
// of 16 bytes (rows then start 16-byte aligned, since the tensor starts 256-byte aligned), else uint32_t or uint8_t.
template <typename Word>
__global__ void replicateLastValidBatchRowKernel(Word* values, uint64_t wordsPerRow, uint64_t validRows, uint64_t tailWords) {
    const Word* source = values + (validRows - 1) * wordsPerRow;
    Word* tail = values + validRows * wordsPerRow;
    for (uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < tailWords;
         index += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        tail[index] = source[index % wordsPerRow];
    }
}

template <typename Word>
void launchReplicateLastValidBatchRow(void* values, uint64_t rowBytes, uint64_t validRows, uint64_t tailRows, cudaStream_t stream) {
    const uint64_t wordsPerRow = rowBytes / sizeof(Word);
    const uint64_t tailWords = wordsPerRow * tailRows;
    constexpr uint32_t blockSize = 256;
    const uint32_t gridSize = static_cast<uint32_t>(std::min<uint64_t>((tailWords + blockSize - 1) / blockSize, 65535));
    replicateLastValidBatchRowKernel<Word>
        <<<gridSize, blockSize, 0, stream>>>(static_cast<Word*>(values), wordsPerRow, validRows, tailWords);
}

}  // namespace

void replicateLastValidBatchRow(Tensor& tensor, uint32_t validExampleCount, Stream stream) {
    const uint64_t batchCapacity = requireBatchCapacity(tensor, validExampleCount);
    THOR_THROW_IF_FALSE(stream.isInitialized());
    THOR_THROW_IF_FALSE(stream.getGpuNum() == tensor.getPlacement().getDeviceNum());
    if (validExampleCount == batchCapacity)
        return;

    const uint64_t totalBytes = tensor.getArraySizeInBytes();
    THOR_THROW_IF_FALSE(totalBytes % batchCapacity == 0);
    const uint64_t rowBytes = totalBytes / batchCapacity;
    if (rowBytes == 0)
        return;
    const uint64_t tailRows = batchCapacity - validExampleCount;

    ScopedGpu scopedGpu(tensor.getPlacement().getDeviceNum());
    void* values = tensor.getMemPtr<void>();
    if (rowBytes % 16 == 0) {
        launchReplicateLastValidBatchRow<uint4>(values, rowBytes, validExampleCount, tailRows, stream.getStream());
    } else if (rowBytes % 4 == 0) {
        launchReplicateLastValidBatchRow<uint32_t>(values, rowBytes, validExampleCount, tailRows, stream.getStream());
    } else {
        launchReplicateLastValidBatchRow<uint8_t>(values, rowBytes, validExampleCount, tailRows, stream.getStream());
    }
    CUDA_CHECK(cudaGetLastError());
}

void zeroInvalidBatchTail(Tensor& tensor, uint32_t validExampleCount, Stream stream) {
    const uint64_t batchCapacity = requireBatchCapacity(tensor, validExampleCount);
    THOR_THROW_IF_FALSE(stream.isInitialized());
    THOR_THROW_IF_FALSE(stream.getGpuNum() == tensor.getPlacement().getDeviceNum());
    if (validExampleCount == batchCapacity)
        return;

    const uint64_t totalBytes = tensor.getArraySizeInBytes();
    THOR_THROW_IF_FALSE(totalBytes % batchCapacity == 0);
    const uint64_t bytesPerExample = totalBytes / batchCapacity;
    const uint64_t byteOffset = bytesPerExample * validExampleCount;
    const uint64_t bytesToZero = totalBytes - byteOffset;

    ScopedGpu scopedGpu(tensor.getPlacement().getDeviceNum());
    uint8_t* firstInvalidByte = static_cast<uint8_t*>(tensor.getMemPtr<void>()) + byteOffset;
    CUDA_CHECK(cudaMemsetAsync(firstInvalidByte, 0, bytesToZero, stream.getStream()));
}

void writeBatchValidityMask(Tensor& tensor, uint32_t validExampleCount, Stream stream) {
    const uint64_t batchCapacity64 = requireBatchCapacity(tensor, validExampleCount);
    THOR_THROW_IF_FALSE(stream.isInitialized());
    THOR_THROW_IF_FALSE(stream.getGpuNum() == tensor.getPlacement().getDeviceNum());
    THOR_THROW_IF_FALSE(tensor.getDataType() == DataType::FP32);
    const uint32_t batchCapacity = static_cast<uint32_t>(batchCapacity64);
    THOR_THROW_IF_FALSE(tensor.getTotalNumElements() % batchCapacity == 0);
    const uint64_t elementsPerExample = tensor.getTotalNumElements() / batchCapacity;

    constexpr uint32_t blockSize = 256;
    const uint64_t totalElements = tensor.getTotalNumElements();
    const uint32_t gridSize = static_cast<uint32_t>(std::min<uint64_t>((totalElements + blockSize - 1) / blockSize, 65535));

    ScopedGpu scopedGpu(tensor.getPlacement().getDeviceNum());
    writeBatchValidityMaskKernel<<<gridSize, blockSize, 0, stream.getStream()>>>(
        tensor.getMemPtr<float>(), elementsPerExample, batchCapacity, validExampleCount);
    CUDA_CHECK(cudaGetLastError());
}

void writeBatchValidityMaskIfChanged(Tensor& tensor,
                                     uint32_t validExampleCount,
                                     Stream stream,
                                     BatchValidityMaskWritten& written) {
    if (written.tensorId.has_value() && written.tensorId.value() == tensor.getTensorId() &&
        written.validExampleCount == validExampleCount) {
        return;
    }
    writeBatchValidityMask(tensor, validExampleCount, stream);
    written.tensorId = tensor.getTensorId();
    written.validExampleCount = validExampleCount;
}

}  // namespace ThorImplementation

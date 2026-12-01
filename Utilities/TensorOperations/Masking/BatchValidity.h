#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cstdint>
#include <optional>

namespace ThorImplementation {

/**
 * Zeroes every physical row in [validExampleCount, batchCapacity).
 *
 * Batch tensors must be dense, contiguous, and row-major with the batch axis as
 * the leading dimension. Tensor dimensions and storage remain unchanged.
 */
void zeroInvalidBatchTail(Tensor& tensor, uint32_t validExampleCount, Stream stream);

/**
 * Copies the last valid example (row validExampleCount - 1) into every physical row in [validExampleCount,
 * batchCapacity). Nothing to do for a full batch.
 *
 * Thor's partial-batch contract: an inactive row of a dense batch input holds a copy of a real example, so every
 * value computed from it is as finite as a real example's, and the loss's validity mask makes every gradient from it
 * exactly zero. Layers then need no masking of their own. Same layout requirements as zeroInvalidBatchTail.
 */
void replicateLastValidBatchRow(Tensor& tensor, uint32_t validExampleCount, Stream stream);

/**
 * Writes an FP32 1/0 mask whose leading dimension is the physical batch
 * capacity: valid rows are one and invalid tail rows are zero.
 *
 * The mask may have singleton trailing dimensions so that an expression can
 * broadcast one validity value across every output belonging to an example.
 */
void writeBatchValidityMask(Tensor& tensor, uint32_t validExampleCount, Stream stream);

/**
 * What a validity mask last holds: the tensor it was written into and the valid count it was written for.
 */
struct BatchValidityMaskWritten {
    std::optional<uint64_t> tensorId;
    uint32_t validExampleCount = 0;
};

/**
 * writeBatchValidityMask, skipped when `written` says this tensor already holds the mask for this valid count (every
 * full batch after the first, in steady training). Records what it wrote in `written`. The mask's only writer must be
 * this call, so that what `written` says stays true.
 */
void writeBatchValidityMaskIfChanged(Tensor& tensor,
                                     uint32_t validExampleCount,
                                     Stream stream,
                                     BatchValidityMaskWritten& written);

}  // namespace ThorImplementation

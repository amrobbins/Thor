#pragma once

#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/Copy/DenseCopyPlan.h"

#include <cstdint>
#include <vector>

namespace ThorImplementation {

// Thor's permutation / transpose / materialization operation: copy a span's elements, in row-major order of its
// dimensions, into a dense tensor of the same dtype and shape. The words are copied as they are: no conversion.
// Source and destination must be on the same GPU, and destination must be dense. DenseCopyPlan.h has the families: one
// memcpy for a dense span, the matrix transpose kernel for a plain rotation of a dense matrix, a shared-tile transpose
// when rows narrower than a sector (or, from 4 MiB, of up to two sectors) change order otherwise, a packed gather for
// other permutations of single words, a row copy for the rest.

/** The plan for copying `source` into the dense `destination` (a Tensor converts), for this pair's layouts, addresses
 *  and GPU. Throws std::invalid_argument unless they have one descriptor and GPU and the destination is dense. */
[[nodiscard]] DenseCopyPlan planCopyToDense(const StridedSpan& source, const StridedSpan& destination);

/** The plan for `dims` / `strides` (elements) of `element_bytes` elements at the source address, copied to a dense
 *  destination at the other: for memory that is no tensor, a part of a workspace. Of the addresses only the alignment
 *  counts, so an aligned one's stands for any other's of that alignment. Throws as DenseCopyInternal::planLayout. */
[[nodiscard]] DenseCopyPlan planCopyToDense(const std::vector<uint64_t>& dims, const std::vector<uint64_t>& strides,
                                            uint32_t element_bytes, uintptr_t source_address,
                                            uintptr_t destination_address);

/**
 * One copy by `plan`: one launch (or memcpy), stream-ordered, no allocation and no synchronization. The spans may be
 * others than the plan was made for, with the same layouts, dtype and GPU, and addresses aligned to its word (a
 * packed gather's destination: to 16 bytes). Throws std::invalid_argument otherwise.
 */
void launchCopyToDense(const DenseCopyPlan& plan, const StridedSpan& source, const StridedSpan& destination,
                       Stream stream);

/** The same between two addresses on the stream's GPU, which the caller knows to hold the plan's layouts. Throws
 *  std::invalid_argument for one that is not aligned to the plan's word. */
void launchCopyToDense(const DenseCopyPlan& plan, const void* source, void* destination, const Stream& stream);

/** planCopyToDense, then launchCopyToDense. */
void copyToDenseAsync(const StridedSpan& source, Tensor& destination, Stream stream);

}  // namespace ThorImplementation

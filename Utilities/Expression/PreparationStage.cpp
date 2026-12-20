#include "Utilities/Expression/PreparationStage.h"

#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"

namespace ThorImplementation {

StampedDenseCopy::StampedDenseCopy(const StridedSpan& source, const Tensor& destination, const Stream& stream)
    : source(source), destination(destination), stream(stream) {
    if (!destination.isInitialized() || !destination.isDenseContiguous() || destination.getDescriptor() != source.getDescriptor() ||
        destination.getPlacement() != source.getPlacement()) {
        throw std::invalid_argument("StampedDenseCopy requires a dense destination of the source span's dtype, shape and placement.");
    }
    plan = planCopyToDense(source, destination);
}

void StampedDenseCopy::runOn(Stream& run_stream) const { launchCopyToDense(plan, source, destination, run_stream); }

StampedSanitizePackedTail::StampedSanitizePackedTail(const Tensor& tensor,
                                                     const Tensor& row_partition_offsets,
                                                     uint64_t ragged_batch_size,
                                                     uint64_t packed_row_capacity,
                                                     const Stream& stream)
    : tensor(tensor),
      row_partition_offsets(row_partition_offsets),
      ragged_batch_size(ragged_batch_size),
      packed_row_capacity(packed_row_capacity),
      elements_per_packed_row(packed_row_capacity == 0 ? 0 : tensor.getTotalNumElements() / packed_row_capacity),
      capacity_buckets(packed_row_capacity == 0 ? std::vector<uint64_t>{}
                                                : makeRaggedMatmulCapacityBuckets(packed_row_capacity)),
      stream(stream) {
    if (packed_row_capacity == 0 || ragged_batch_size == 0) {
        throw std::invalid_argument("SANITIZE_PACKED_TAIL requires non-zero packed-row capacity and ragged batch size.");
    }
    if (tensor.getTotalNumElements() == 0 || tensor.getTotalNumElements() % packed_row_capacity != 0 ||
        elements_per_packed_row == 0 || !tensor.isDenseContiguous()) {
        throw std::runtime_error(
            "SANITIZE_PACKED_TAIL requires dense contiguous storage whose element count is divisible by packed-row capacity.");
    }
    if (tensor.getPlacement() != row_partition_offsets.getPlacement()) {
        throw std::runtime_error("SANITIZE_PACKED_TAIL tensor and row-partition offsets must share placement.");
    }
}

bool StampedSanitizePackedTail::sanitizesSameAs(const StampedSanitizePackedTail& other) const {
    return tensor.getMemPtr<void>() == other.tensor.getMemPtr<void>() &&
           tensor.getArraySizeInBytes() == other.tensor.getArraySizeInBytes() &&
           row_partition_offsets.getMemPtr<void>() == other.row_partition_offsets.getMemPtr<void>() &&
           row_partition_offsets.getArraySizeInBytes() == other.row_partition_offsets.getArraySizeInBytes() &&
           ragged_batch_size == other.ragged_batch_size && packed_row_capacity == other.packed_row_capacity;
}

void StampedSanitizePackedTail::runOn(Stream& run_stream) const {
    if (done_by_forward) {
        return;
    }
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets, ragged_batch_size, packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const uint64_t selected_rows =
        active_rows == 0 ? capacity_buckets.front() : chooseRaggedMatmulCapacityBucket(active_rows, capacity_buckets);
    if (selected_rows < active_rows || selected_rows > packed_row_capacity) {
        throw std::runtime_error("SANITIZE_PACKED_TAIL selected an invalid physical row extent.");
    }
    if (active_rows == selected_rows) {
        return;
    }

    const uint64_t active_elements = active_rows * elements_per_packed_row;
    const uint64_t sanitize_elements = (selected_rows - active_rows) * elements_per_packed_row;
    Tensor target = tensor;
    target.memsetElementsAsync(run_stream, 0, active_elements, sanitize_elements);
}

}  // namespace ThorImplementation

#pragma once

// The operand-preparation stages Expression inserts in front of consumers, never asked for by an expression itself:
// StampedSanitizePackedTail zeroes the inactive bucket slack of a packed value before consumers that read a capacity
// bucket larger than the active rows, and StampedDenseCopy copies a strided span into a dense tensor for consumers
// that read dense storage. Their definitions are PreparationStage.cpp.

#include <cstdint>
#include <memory>

#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

// Physical preparation stage for packed-row consumers that execute a larger
// capacity bucket than the current logical active-row count. This stage mutates
// only the inactive bucket slack of an existing packed tensor; it does not
// produce a new logical value. Expression inserts and shares one such stage per
// physical packed value so read-only consumers never hide in-place writes in
// their own run methods.
class StampedSanitizePackedTail final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::SanitizePackedTail;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedSanitizePackedTail(const Tensor& tensor,
                              const Tensor& row_partition_offsets,
                              uint64_t ragged_batch_size,
                              uint64_t packed_row_capacity,
                              const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return tensor.getPlacement().getDeviceNum(); }
    [[nodiscard]] static constexpr RaggedPartitionRequirement raggedPartitionRequirement() noexcept {
        return RaggedPartitionRequirement::HOST_EXTENT;
    }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        if (done_by_forward) {
            // Nothing runs: the linked forward zeroes this tail (markDoneByForward).
            diagnostic.detail = "sanitize packed tail (done by the forward)";
            return diagnostic;
        }
        // Zeroes the rows past the active ones in place (the active extent comes from the offsets carrier's host
        // state, not its device contents): the tensor is read and written.
        diagnostic.detail = "sanitize packed tail";
        detail::addStageTensor(diagnostic.reads, "tensor", tensor);
        detail::addStageTensor(diagnostic.writes, "tensor", tensor);
        return diagnostic;
    }

    // The same work as other's: one tensor (address and size), one row partition (offsets address and size), one batch
    // size and capacity.
    [[nodiscard]] bool sanitizesSameAs(const StampedSanitizePackedTail& other) const;
    // A backward's sanitize whose tail the linked training forward already zeroed (the same work, with nothing writing
    // the tensor in between: StampedExecutionPlan::linkPackedTailSanitizationsFrom) runs nothing.
    void markDoneByForward() { done_by_forward = true; }
    [[nodiscard]] bool doneByForward() const { return done_by_forward; }

   private:
    const Tensor tensor;
    const Tensor row_partition_offsets;
    const uint64_t ragged_batch_size;
    const uint64_t packed_row_capacity;
    const uint64_t elements_per_packed_row;
    const std::vector<uint64_t> capacity_buckets;
    Stream stream;
    bool done_by_forward = false;
};

// Copies a strided span into a dense tensor of its own, for a consumer that reads dense storage (every stage but fused
// kernels, plain MATMUL operands and reductions). Expression inserts one per span value that such a consumer reads, and
// shares it among them.
class StampedDenseCopy final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::DenseCopy;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    StampedDenseCopy(const StridedSpan& source, const Tensor& destination, const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    uint32_t gpuNum() const override { return destination.getPlacement().getDeviceNum(); }
    Tensor getOutputTensor() const { return destination; }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "dense copy";
        diagnostic.reads.push_back(detail::stageTensorDiagnostic("source", source));
        diagnostic.writes.push_back(detail::stageTensorDiagnostic("destination", destination));
        return diagnostic;
    }

   private:
    const StridedSpan source;
    Tensor destination;
    Stream stream;
    DenseCopyPlan plan;  // stamped once (StridedCopy.h)
};

}  // namespace ThorImplementation

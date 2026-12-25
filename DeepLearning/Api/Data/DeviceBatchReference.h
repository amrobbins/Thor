#pragma once

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/RaggedTensorDescriptor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace Thor {

/**
 * Optional device-memory access hint carried with a DeviceBatchReference.
 *
 * The hint is deliberately descriptive rather than CUDA-owning: the
 * materializer identifies the repeatedly-read source allocation and its
 * current device-wide persisting-L2 assignment, while NetworkInput owns the
 * processing stream on which that policy can be applied.  generation changes
 * whenever the shared device budget is rebalanced; Stream includes it in the
 * access-policy cache key so steady-state batches avoid redundant CUDA calls.
 */
struct DeviceBatchAccessPolicy {
    int deviceNum = -1;
    uint64_t tensorId = 0;
    const void *base = nullptr;
    uint64_t bytes = 0;
    float persistingHitRatio = 0.0f;
    uint64_t generation = 0;

    bool operator==(const DeviceBatchAccessPolicy &rhs) const = default;
};

/**
 * Type-erased description of one device-resident batch field.
 *
 * The materializer owns or shares every object needed to enqueue the field's
 * device work.  Implementations may capture a resident field, a shared batch
 * selection, and readiness events.  enqueueMaterialization() must only enqueue
 * work on the supplied NetworkInput processing stream; it must not synchronize
 * the host.
 */
class DeviceBatchMaterializer {
   public:
    virtual ~DeviceBatchMaterializer() = default;

    [[nodiscard]] virtual ThorImplementation::TensorDescriptor getOutputDescriptor() const = 0;
    [[nodiscard]] virtual ThorImplementation::TensorPlacement getOutputPlacement() const = 0;

    // Most device references have no special source-access policy. Compact
    // window materializers override this when their immutable source has an
    // active persisting-L2 lease.
    [[nodiscard]] virtual std::optional<DeviceBatchAccessPolicy> getAccessPolicy() const {
        return std::nullopt;
    }

    virtual void enqueueMaterialization(
        ThorImplementation::Tensor& destination,
        Stream& destinationStream) const = 0;
};

/**
 * Small copyable fixed-capacity batch value used in place of a materialized
 * tensor.
 *
 * NetworkInput stores this value in its normal queue slot.  The referenced
 * materializer then writes the selected field directly into NetworkInput's
 * statically connected featureOutput tensor. Batch carries the independent
 * valid-example count for a particular submission.
 *
 * A ragged field's reference also carries the batch's ragged descriptor and its
 * authoritative host row partition ([B + 1] offsets). Its materializer writes the
 * packed values; Thor publishes the partition from the host offsets, as it does
 * for a RaggedTensor.
 */
class DeviceBatchReference {
   public:
    DeviceBatchReference() = default;

    DeviceBatchReference(std::shared_ptr<const DeviceBatchMaterializer> materializer,
                         uint32_t batchCapacity)
        : materializer(std::move(materializer)), batchCapacity(batchCapacity) {
        THOR_THROW_IF_FALSE(this->materializer != nullptr);
        THOR_THROW_IF_FALSE(batchCapacity >= 1);
    }

    // A ragged field: the materializer writes values of raggedDescriptor's values descriptor.
    DeviceBatchReference(std::shared_ptr<const DeviceBatchMaterializer> materializer,
                         ThorImplementation::RaggedTensorDescriptor raggedDescriptor,
                         std::vector<uint64_t> hostOffsets)
        : materializer(std::move(materializer)),
          raggedDescriptor(raggedDescriptor),
          hostOffsets(std::make_shared<const std::vector<uint64_t>>(std::move(hostOffsets))) {
        THOR_THROW_IF_FALSE(this->materializer != nullptr);
        THOR_THROW_IF_FALSE(this->materializer->getOutputDescriptor() == raggedDescriptor.getValuesDescriptor());
        THOR_THROW_IF_FALSE(raggedDescriptor.getBatchSize() >= 1);
        THOR_THROW_IF_FALSE(raggedDescriptor.getBatchSize() <= std::numeric_limits<uint32_t>::max());
        THOR_THROW_IF_FALSE(this->hostOffsets->size() == raggedDescriptor.getBatchSize() + 1);
        THOR_THROW_IF_FALSE(this->hostOffsets->front() == 0);
        THOR_THROW_IF_FALSE(this->hostOffsets->back() <= raggedDescriptor.getMaxTotalValues());
        batchCapacity = static_cast<uint32_t>(raggedDescriptor.getBatchSize());
    }

    [[nodiscard]] bool isInitialized() const { return materializer != nullptr; }
    [[nodiscard]] uint32_t getBatchCapacity() const {
        THOR_THROW_IF_FALSE(isInitialized());
        return batchCapacity;
    }
    [[nodiscard]] bool isRagged() const { return raggedDescriptor.has_value(); }
    [[nodiscard]] const ThorImplementation::RaggedTensorDescriptor& getRaggedDescriptor() const {
        THOR_THROW_IF_FALSE(isRagged());
        return raggedDescriptor.value();
    }
    [[nodiscard]] const std::vector<uint64_t>& getHostOffsets() const {
        THOR_THROW_IF_FALSE(isRagged());
        return *hostOffsets;
    }
    // What the materializer writes: the field's tensor, or a ragged field's packed values.
    [[nodiscard]] ThorImplementation::TensorDescriptor getOutputDescriptor() const {
        THOR_THROW_IF_FALSE(isInitialized());
        return materializer->getOutputDescriptor();
    }
    [[nodiscard]] ThorImplementation::TensorPlacement getOutputPlacement() const {
        THOR_THROW_IF_FALSE(isInitialized());
        return materializer->getOutputPlacement();
    }
    [[nodiscard]] std::optional<DeviceBatchAccessPolicy> getAccessPolicy() const {
        THOR_THROW_IF_FALSE(isInitialized());
        return materializer->getAccessPolicy();
    }

    void enqueueMaterialization(ThorImplementation::Tensor& destination,
                                Stream& destinationStream) const {
        THOR_THROW_IF_FALSE(isInitialized());
        materializer->enqueueMaterialization(destination, destinationStream);
    }

   private:
    std::shared_ptr<const DeviceBatchMaterializer> materializer;
    uint32_t batchCapacity = 0;
    // Set only for a ragged field.
    std::optional<ThorImplementation::RaggedTensorDescriptor> raggedDescriptor;
    std::shared_ptr<const std::vector<uint64_t>> hostOffsets;
};

}  // namespace Thor

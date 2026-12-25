#pragma once

#include "DeepLearning/Api/Data/DeviceBatchReference.h"
#include "DeepLearning/Implementation/Data/Residency/DeviceResidentNamedDataset.h"
#include "DeepLearning/Implementation/Data/Residency/DeviceWindowL2Cache.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/TensorSpan.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

// The access hint of a reference whose source has a persisting-L2 lease; none without an active one.
inline std::optional<Thor::DeviceBatchAccessPolicy> residentFieldAccessPolicy(
    const std::shared_ptr<const Thor::DeviceWindowL2CacheLease> &lease) {
    if (lease == nullptr) return std::nullopt;
    const Thor::DeviceWindowL2CacheLeaseSnapshot snapshot = lease->snapshot();
    if (!snapshot.active()) return std::nullopt;
    return Thor::DeviceBatchAccessPolicy{
        .deviceNum = snapshot.deviceNum,
        .tensorId = snapshot.tensorId,
        .base = snapshot.base,
        .bytes = snapshot.windowBytes,
        .persistingHitRatio = snapshot.hitRatio,
        .generation = snapshot.generation,
    };
}

/**
 * Gathers one ragged field of one batch from a resident dataset (compact file storage or a canonical snapshot) into the
 * packed values tensor it is given: a network's own input tensor, so the batch's values are written once.
 *
 * rowIndices and offsets are the batch's device-side selection: the rows, and the [B + 1] partition of the values. Both
 * are valid from selectionReady on, until the session slot that owns them is recycled.
 */
class ResidentRaggedFieldMaterializer final : public Thor::DeviceBatchMaterializer {
   public:
    ResidentRaggedFieldMaterializer(
        std::shared_ptr<const DeviceResidentNamedDataset> dataset,
        std::string fieldName,
        ThorImplementation::TensorDescriptor valuesDescriptor,
        ThorImplementation::TensorSpan rowIndices,
        ThorImplementation::Tensor offsets,
        uint64_t validExampleCount,
        Event selectionReady,
        std::shared_ptr<const Thor::DeviceWindowL2CacheLease> l2CacheLease = nullptr)
        : dataset(std::move(dataset)),
          fieldName(std::move(fieldName)),
          valuesDescriptor(std::move(valuesDescriptor)),
          rowIndices(std::move(rowIndices)),
          offsets(std::move(offsets)),
          validExampleCount(validExampleCount),
          selectionReady(std::move(selectionReady)),
          l2CacheLease(std::move(l2CacheLease)) {
        THOR_THROW_IF_FALSE(this->dataset != nullptr);
        THOR_THROW_IF_FALSE(this->dataset->hasCompactRaggedField(this->fieldName) ||
                            this->dataset->hasSnapshotRaggedField(this->fieldName));
        THOR_THROW_IF_FALSE(this->rowIndices.isInitialized());
        THOR_THROW_IF_FALSE(this->offsets.isInitialized());
        THOR_THROW_IF_FALSE(this->selectionReady.isInitialized());
    }

    ThorImplementation::TensorDescriptor getOutputDescriptor() const override { return valuesDescriptor; }
    ThorImplementation::TensorPlacement getOutputPlacement() const override { return dataset->getPlacement(); }
    std::optional<Thor::DeviceBatchAccessPolicy> getAccessPolicy() const override {
        return residentFieldAccessPolicy(l2CacheLease);
    }

    void enqueueMaterialization(ThorImplementation::Tensor &destination, Stream &destinationStream) const override {
        THOR_THROW_IF_FALSE(destination.isInitialized());
        THOR_THROW_IF_FALSE(destination.getDescriptor() == valuesDescriptor);
        THOR_THROW_IF_FALSE(destination.getPlacement() == dataset->getPlacement());
        destinationStream.waitEvent(selectionReady);
        if (dataset->hasCompactRaggedField(fieldName)) {
            dataset->enqueueCompactRaggedFieldMaterialization(
                fieldName, rowIndices, validExampleCount, destination, offsets, destinationStream);
        } else {
            dataset->enqueueSnapshotRaggedFieldMaterialization(
                fieldName, rowIndices, validExampleCount, destination, offsets, destinationStream);
        }
    }

   private:
    std::shared_ptr<const DeviceResidentNamedDataset> dataset;
    std::string fieldName;
    ThorImplementation::TensorDescriptor valuesDescriptor;
    ThorImplementation::TensorSpan rowIndices;
    ThorImplementation::Tensor offsets;
    uint64_t validExampleCount = 0;
    Event selectionReady;
    std::shared_ptr<const Thor::DeviceWindowL2CacheLease> l2CacheLease;
};

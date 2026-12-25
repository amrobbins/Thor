#pragma once

#include "DeepLearning/Api/Data/BatchPolicy.h"
#include "DeepLearning/Api/Data/DatasetSplitManifest.h"
#include "DeepLearning/Implementation/Data/Materialization/DeviceDatasetMaterialization.h"
#include "DeepLearning/Api/Data/BatchSession.h"
#include "DeepLearning/Implementation/Data/Residency/DeviceDatasetResidency.h"
#include "Utilities/Common/Stream.h"
#include "DeepLearning/Implementation/Data/Residency/DeviceResidentNamedDataset.h"
#include "DeepLearning/Implementation/Tensor/RaggedTensor.h"
#include "Utilities/Random/FullPeriodRandom.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

// One batch's rows on the device, and what its fields' gathers read with them (DeviceResidentNamedBatchSession.cpp).
struct DeviceResidentBatchSelection;

struct DeviceResidentNamedBatchSessionStats {
    std::string splitName;
    uint64_t batchesLeased = 0;
    uint64_t batchesReturned = 0;
    uint64_t currentAvailableBatches = 0;
    uint64_t batchQueueDepth = 0;
    uint64_t residentExamples = 0;
    uint64_t residentBytes = 0;
};

/**
 * Mutable batch session over one canonical DeviceResidentNamedDataset.
 *
 * Split membership, cursors, randomization and row-index tensors are
 * session-owned. Persistent field storage remains shared and split-independent
 * in DeviceResidentNamedDataset.
 *
 * Every field is returned as a DeviceBatchReference: the batch's rows are
 * gathered from the resident field straight into the network input that takes
 * it, so a batch's values are written once and the session holds none.
 */
class DeviceResidentNamedBatchSession : public Thor::BatchSession {
   public:
    DeviceResidentNamedBatchSession(
        Thor::DeviceDatasetLease dataset,
        Thor::DatasetSplitManifest splits,
        Thor::BatchPolicy batching,
        uint64_t batchQueueDepth = 2,
        std::string datasetName = {});
    DeviceResidentNamedBatchSession(
        Thor::DeviceDatasetLease dataset,
        Thor::DeviceDatasetSessionDescription session,
        uint64_t batchQueueDepth = 2,
        std::string datasetName = {});
    ~DeviceResidentNamedBatchSession() override;

    DeviceResidentNamedBatchSession(const DeviceResidentNamedBatchSession &) = delete;
    DeviceResidentNamedBatchSession &operator=(const DeviceResidentNamedBatchSession &) = delete;
    DeviceResidentNamedBatchSession(DeviceResidentNamedBatchSession &&) = delete;
    DeviceResidentNamedBatchSession &operator=(DeviceResidentNamedBatchSession &&) = delete;


    uint64_t getNumBatchesPerEpoch(ExampleType exampleType) override;
    uint64_t getNumExamples(ExampleType exampleType) override;
    uint64_t getNextBatchNum(ExampleType exampleType) override;
    [[nodiscard]] Thor::BatchFieldSourceDescription getBatchFieldSourceDescription(
        const std::string &fieldName) const override;
    [[nodiscard]] std::vector<Event> getSynchronizeEvents() const override;
    [[nodiscard]] const Thor::DatasetFieldMaterializationRequirements&
    getDatasetFieldMaterializationRequirements() const override {
        return fieldRequirements;
    }
    void cancel() override;

    [[nodiscard]] const std::shared_ptr<const DeviceResidentNamedDataset> &getDeviceDataset() const { return dataset.getShared(); }
    [[nodiscard]] const Thor::DatasetSplitManifest &getSplitManifest() const { return splits; }
    [[nodiscard]] const Thor::BatchPolicy &getBatchPolicy() const { return batching; }
    [[nodiscard]] uint64_t getBatchQueueDepth() const { return batchQueueDepth; }
    [[nodiscard]] bool isCancelled() const { return cancelled.load(std::memory_order_acquire); }
    [[nodiscard]] DeviceResidentNamedBatchSessionStats getStatsSnapshot(ExampleType exampleType) const;

   private:
    Batch acquireBatch(ExampleType exampleType, uint64_t &batchNum) override;
    void recycleBatch(ExampleType exampleType, Batch &&batch) override;
    void setBatchTailModeForRuntimeImpl(ThorImplementation::BatchTailMode mode) override;
    struct SplitRuntime {
        ExampleType exampleType = ExampleType::TRAIN;
        std::string splitName;
        std::shared_ptr<const Thor::ExampleIndexSet> sourceIndices;
        bool randomized = false;
        std::optional<uint64_t> seed;
        struct PendingBatch {
            std::shared_ptr<DeviceResidentBatchSelection> selection;
            std::vector<Event> consumedEvents;
        };

        uint64_t batchesPerEpoch = 0;
        std::deque<std::shared_ptr<DeviceResidentBatchSelection>> availableBatches;
        std::deque<PendingBatch> pendingBatches;
        std::unique_ptr<FullPeriodRandom> randomizer;
        uint64_t nextBatchNum = 0;
        uint64_t nextLogicalPosition = 0;
        uint64_t batchesLeased = 0;
        uint64_t batchesReturned = 0;
        // Set when a returned batch's source-consumed event reports a device error. Whether that batch's reads finished
        // is unknown, so its selection is kept here and never reused, and the next lease of this split throws the error.
        std::exception_ptr releaseFailure;
        std::vector<std::shared_ptr<DeviceResidentBatchSelection>> unreusableBatches;
        mutable std::mutex mutex;
        std::condition_variable notEmpty;
        Stream selectionUploadStream;

        [[nodiscard]] uint64_t numExamples() const {
            return sourceIndices == nullptr ? 0 : static_cast<uint64_t>(sourceIndices->size());
        }
    };

    Thor::DeviceDatasetLease dataset;
    Thor::DatasetSplitManifest splits;
    Thor::BatchPolicy batching;
    Thor::DatasetFieldMaterializationRequirements fieldRequirements;
    uint64_t batchQueueDepth = 0;
    std::map<ExampleType, std::unique_ptr<SplitRuntime>> splitRuntimes;
    std::atomic<bool> cancelled{false};

    void initializeSplit(ExampleType exampleType,
                         std::shared_ptr<const Thor::ExampleIndexSet> sourceIndices,
                         bool randomized,
                         std::optional<uint64_t> seed);
    [[nodiscard]] SplitRuntime &runtimeFor(ExampleType exampleType);
    [[nodiscard]] const SplitRuntime &runtimeFor(ExampleType exampleType) const;
    [[nodiscard]] std::shared_ptr<DeviceResidentBatchSelection> allocateSelection() const;
    void validateReturnedBatch(const Batch &batch) const;
    void fillRowIndexTensor(SplitRuntime &runtime,
                            DeviceResidentBatchSelection &selection,
                            uint32_t validExampleCount);
    void releaseSelection(
        ExampleType exampleType,
        std::shared_ptr<DeviceResidentBatchSelection> selection,
        std::vector<Event> consumedEvents) noexcept;
};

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

struct DeviceResidentNamedBatchSessionStats {
    std::string splitName;
    uint64_t batchesGathered = 0;
    uint64_t batchesReturned = 0;
    uint64_t currentAvailableBatches = 0;
    uint64_t batchQueueDepth = 0;
    uint64_t residentExamples = 0;
    uint64_t residentBytes = 0;
};

/**
 * Mutable batch session over one canonical DeviceResidentNamedDataset.
 *
 * Split membership, cursors, randomization, row-index tensors and reusable
 * batch buffers are session-owned. Persistent field storage remains shared and
 * split-independent in DeviceResidentNamedDataset.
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
    [[nodiscard]] std::optional<ThorImplementation::TensorPlacement> getBatchTensorPlacement(
        const std::string &tensorName) const override;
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
        struct BatchStorage {
            std::map<std::string, ThorImplementation::Tensor> tensors;
            std::map<std::string, ThorImplementation::RaggedTensor> raggedTensors;
            std::map<std::string, ThorImplementation::Tensor> raggedOffsetsHostStaging;
            // The batch's row indices, staged and on the device. Each storage has its own, so the host can stage the
            // next batch's indices while this batch's upload and gather are still queued.
            ThorImplementation::Tensor rowIndicesHost;
            ThorImplementation::Tensor rowIndicesDevice;
            // Recorded on the gather stream after this batch's gathers: the batch's producer-ready event. Consumers
            // wait on it (BatchSourceReference::waitUntilReady); the storage is reused only after it, and after every
            // consumer's read.
            Event gathered;
        };
        struct PendingBatch {
            BatchStorage storage;
            std::vector<Event> consumedEvents;
        };

        uint64_t batchesPerEpoch = 0;
        std::deque<BatchStorage> availableBatches;
        std::deque<PendingBatch> pendingBatches;
        std::unique_ptr<FullPeriodRandom> randomizer;
        uint64_t nextBatchNum = 0;
        uint64_t nextLogicalPosition = 0;
        uint64_t batchesGathered = 0;
        uint64_t batchesReturned = 0;
        // Set when a returned batch's source-consumed event reports a device error. Whether that batch's reads finished
        // is unknown, so its storage is kept here and never reused, and the next lease of this split throws the error.
        std::exception_ptr releaseFailure;
        std::vector<BatchStorage> unreusableBatches;
        mutable std::mutex mutex;
        std::condition_variable notEmpty;
        Stream gatherStream;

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
    [[nodiscard]] SplitRuntime::BatchStorage allocateBatchStorage() const;
    void validateReturnedBatch(const Batch &batch) const;
    void fillRowIndexTensor(SplitRuntime &runtime,
                            SplitRuntime::BatchStorage &storage,
                            uint32_t validExampleCount);
    void releaseBatchTensorSet(
        ExampleType exampleType,
        std::shared_ptr<SplitRuntime::BatchStorage> storage,
        std::vector<Event> consumedEvents) noexcept;
};

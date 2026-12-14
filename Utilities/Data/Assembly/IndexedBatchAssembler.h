#pragma once

#include "DeepLearning/Implementation/Tensor/RaggedTensor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Api/Data/DatasetSplitManifest.h"
#include "Utilities/Data/Readers/IndexedDatasetReader.h"
#include "DeepLearning/Api/Data/DatasetLayout.h"
#include "Utilities/Random/FullPeriodRandom.h"
#include "Utilities/WorkQueue/AsyncQueue.h"
#include "Utilities/WorkQueue/AsyncTensorQueue.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <condition_variable>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>


struct IndexedBatchAssemblerStats {
    std::string splitName;
    uint64_t recordsRequested = 0;
    uint64_t logicalRecordBytesRequested = 0;
    uint64_t readCallsSubmitted = 0;
    uint64_t readBytesSubmitted = 0;
    uint64_t readCallsCompleted = 0;
    uint64_t readBytesCompleted = 0;
    uint64_t windowedSourceReadCalls = 0;
    uint64_t windowedSourceReadBytes = 0;
    uint64_t recordsCopied = 0;
    uint64_t recordCopyBytes = 0;
    uint64_t recordCopyMemcpyCalls = 0;
    uint64_t recordCopyActiveNanoseconds = 0;
    uint64_t recordCopyPopWaitNanoseconds = 0;
    uint64_t completedRecordQueuePushWaitNanoseconds = 0;
    uint64_t copiedRecordQueuePushWaitNanoseconds = 0;
    uint64_t recordBufferPoolCapacity = 0;
    uint64_t currentRecordBufferPoolDepth = 0;
    uint64_t batchesAssembled = 0;
    uint64_t batchesDelivered = 0;
    uint64_t batchBuffersReturned = 0;
    uint64_t currentReadyBatches = 0;
    uint64_t currentPendingBatches = 0;
    uint64_t currentCompletedRecordQueueDepth = 0;
    uint64_t currentCopiedRecordQueueDepth = 0;
    uint64_t targetBatchQueueDepth = 0;
    uint64_t shardReadQueueDepth = 0;
    uint64_t shardRequestQueueDepth = 0;
    uint64_t completedRecordQueueDepth = 0;
    uint64_t recordCopyThreadCount = 0;
    uint64_t recordSizeBytes = 0;
    std::string resolvedIoBackend;

    uint64_t loadWorkPopWaitNanoseconds = 0;
    uint64_t loadWorkPopCalls = 0;
    uint64_t loadWorkerBatches = 0;
    uint64_t loadWorkerActiveNanoseconds = 0;
    uint64_t loadWorkerReadSubmitNanoseconds = 0;
    uint64_t loadWorkerReadDrainNanoseconds = 0;
    uint64_t loadWorkerCompletedBatchPushWaitNanoseconds = 0;
    uint64_t readvSubmitNanoseconds = 0;
    uint64_t readvSubmitBackpressureCount = 0;
    uint64_t readvSubmitBackpressureNanoseconds = 0;
    uint64_t readvCompletionWaitCalls = 0;
    uint64_t readvCompletionWaitNanoseconds = 0;
    uint64_t readerDrainCalls = 0;
    uint64_t readerDrainNanoseconds = 0;
    uint64_t readerDrainContextVisits = 0;
    uint64_t readerDrainSubmitCalls = 0;
    uint64_t readerDrainSubmitNanoseconds = 0;
    uint64_t readerDrainWaitLoopNanoseconds = 0;
    uint64_t readerDrainCompletionProcessNanoseconds = 0;
    uint64_t readerDrainCompletions = 0;
    uint64_t readerDrainMaxInflightReads = 0;
    uint64_t readerShardContextOpenCount = 0;
    uint64_t readerMaxOpenShardContexts = 0;
    uint64_t readerLoadExampleCalls = 0;
    uint64_t readerLoadExampleNanoseconds = 0;
    uint64_t readerResolveShardNanoseconds = 0;
    uint64_t readerShardContextLookupCalls = 0;
    uint64_t readerShardContextCacheHits = 0;
    uint64_t readerShardContextCacheMisses = 0;
    uint64_t readerShardContextLookupNanoseconds = 0;
    uint64_t readerShardReadRequestNanoseconds = 0;
    uint64_t readerIovecSlotAcquireNanoseconds = 0;
    uint64_t readerIovecFillNanoseconds = 0;
    uint64_t readerReadvSubmitCallNanoseconds = 0;
    uint64_t getBatchCalls = 0;
    uint64_t getBatchReadyQueueEmptyCount = 0;
    uint64_t getBatchImmediateCount = 0;
    uint64_t getBatchWaitNanoseconds = 0;
    uint64_t getBatchTensorUnloadWaitNanoseconds = 0;
    uint64_t returnBufferCalls = 0;
    uint64_t returnBufferWaitNanoseconds = 0;
    uint64_t startBatchCalls = 0;
    uint64_t startBatchTensorAcquireNanoseconds = 0;
    uint64_t startBatchPlanningNanoseconds = 0;
    uint64_t pushLoadWorkWaitNanoseconds = 0;
    uint64_t waitForCompletedBatchCalls = 0;
    uint64_t waitForCompletedBatchNanoseconds = 0;
    uint64_t publishCompletedBatchCalls = 0;
    uint64_t publishCompletedBatchNanoseconds = 0;
    uint64_t currentPendingLoadedBatches = 0;
    uint64_t currentPendingUnloadedBatches = 0;
    uint64_t oldestPendingBatchAgeNanoseconds = 0;
    uint64_t averagePendingBatchAgeNanoseconds = 0;

    double readAmplification() const {
        // read_amplification is a physical-read/logical-read ratio.  With the
        // asynchronous indexed assembler, records can be planned before their
        // reader-session stats have been flushed back into this snapshot, so
        // logicalRecordBytesRequested can legitimately lead readBytesSubmitted.
        // Use the logical byte count represented by submitted read calls instead
        // of the broader planning counter, otherwise a normal prefetch lead makes
        // a direct 1:1 read path appear to have amplification below 1.0.
        if (readCallsSubmitted == 0 || recordSizeBytes == 0) {
            return 0.0;
        }
        const double logicalBytesSubmitted =
            static_cast<double>(readCallsSubmitted) * static_cast<double>(recordSizeBytes);
        if (logicalBytesSubmitted == 0.0) {
            return 0.0;
        }
        return static_cast<double>(readBytesSubmitted) / logicalBytesSubmitted;
    }

    double planningLeadRecords() const {
        if (recordsRequested < readCallsSubmitted) {
            return 0.0;
        }
        return static_cast<double>(recordsRequested - readCallsSubmitted);
    }

    double averageCopyNanosecondsPerRecord() const {
        if (recordsCopied == 0) {
            return 0.0;
        }
        return static_cast<double>(recordCopyActiveNanoseconds) / static_cast<double>(recordsCopied);
    }

    double averageCopyMemcpyCallsPerRecord() const {
        if (recordsCopied == 0) {
            return 0.0;
        }
        return static_cast<double>(recordCopyMemcpyCalls) / static_cast<double>(recordsCopied);
    }

    double averageCopyBytesPerRecord() const {
        if (recordsCopied == 0) {
            return 0.0;
        }
        return static_cast<double>(recordCopyBytes) / static_cast<double>(recordsCopied);
    }
};

struct IndexedBatchState;

struct IndexedCompletedBatch {
    uint64_t batchOrdinal = 0;
};

struct IndexedReadyBatch {
    uint64_t batchNum = 0;
    uint32_t validExampleCount = 0;
};

struct IndexedBatchLoadWork {
    IndexedBatchState *batchState = nullptr;
    uint64_t batchOrdinal = 0;
    uint64_t slotBegin = 0;
    uint64_t slotEnd = 0;
};

struct IndexedBatchState {
    uint64_t batchOrdinal = 0;
    uint64_t batchNum = 0;
    uint32_t validExampleCount = 0;
    uint64_t expectedRecords = 0;
    uint64_t expectedLoadChunks = 0;
    std::atomic<uint64_t> completedLoadChunks{0};
    bool loadComplete = false;
    std::map<std::string, ThorImplementation::Tensor> tensors;
    std::map<std::string, ThorImplementation::RaggedTensor> raggedTensors;
    std::vector<std::vector<IndexedRaggedTensorReference>> raggedReferences;
    std::vector<IndexedRaggedTensorReference *> raggedReferenceBasePointers;
    std::vector<uint8_t *> tensorBasePointers;
    std::vector<uint8_t *> windowedTensorBasePointers;
    std::vector<uint8_t *> windowedMaskBasePointers;
    std::vector<uint64_t> globalExampleIndices;
    std::chrono::steady_clock::time_point pendingSince;
    std::chrono::steady_clock::time_point loadedAt;
};

/**
 * Indexed split assembler for IndexedNamedBatchSession.
 *
 * Owns the per-split async read/prefetch pipeline:
 *   logical split positions -> global row ids -> reader sessions direct-load into
 *   dense named CPU batch tensors -> ready batch queues consumed by acquireBatch().
 */
class IndexedBatchAssembler {
   public:
    IndexedBatchAssembler(std::shared_ptr<IndexedDatasetReader> reader,
                          DatasetLayout layout,
                          std::shared_ptr<const Thor::ExampleIndexSet> indices,
                          std::string splitName,
                          uint64_t batchSize,
                          uint64_t batchQueueDepth,
                          bool randomized = false,
                          std::optional<uint64_t> seed = std::nullopt,
                          bool wrapTail = false,
                          std::map<std::string, ThorImplementation::RaggedTensorDescriptor> raggedTensorDescriptors = {});
    ~IndexedBatchAssembler();

    IndexedBatchAssembler(const IndexedBatchAssembler &) = delete;
    IndexedBatchAssembler &operator=(const IndexedBatchAssembler &) = delete;
    IndexedBatchAssembler(IndexedBatchAssembler &&) = delete;
    IndexedBatchAssembler &operator=(IndexedBatchAssembler &&) = delete;

    uint64_t getNumBatchesPerEpoch() const;
    uint64_t getNumExamples() const;
    uint64_t getNextBatchNum();
    [[nodiscard]] const Thor::ExampleIndexSet &getIndices() const { return *indices; }
    [[nodiscard]] bool isRandomized() const { return randomized; }
    IndexedBatchAssemblerStats getStatsSnapshot();

#ifdef THOR_GTEST
    uint64_t getReadyBatchCountForTesting() {
        throwIfWorkerFailed();
        const int occupancy = readyBatchQueue.occupancy();
        THOR_THROW_IF_FALSE(occupancy >= 0);
        return static_cast<uint64_t>(occupancy);
    }
#endif

    void acquireBatch(std::map<std::string, ThorImplementation::Tensor> &tensors,
                      std::map<std::string, ThorImplementation::RaggedTensor> &raggedTensors,
                      IndexedReadyBatch &readyBatch);
    void returnBuffers(const std::map<std::string, ThorImplementation::Tensor> &tensors,
                       const std::map<std::string, ThorImplementation::RaggedTensor> &raggedTensors);
    // Fails the assembler from outside, as a worker failure does: the first failure is kept, and acquireBatch (including
    // one already waiting) and returnBuffers throw it. For an owner that lost buffers, which would never come back.
    void fail(std::exception_ptr failure);

   private:
    std::shared_ptr<IndexedDatasetReader> reader;
    DatasetLayout layout;
    std::shared_ptr<const Thor::ExampleIndexSet> indices;
    std::string splitName;
    std::map<std::string, ThorImplementation::TensorDescriptor> batchTensorDescriptors;
    std::map<std::string, std::unique_ptr<AsyncTensorQueue>> batchTensorQueues;
    std::map<std::string, ThorImplementation::RaggedTensorDescriptor> raggedTensorDescriptors;
    std::map<std::string, std::unique_ptr<AsyncTensorQueue>> raggedValuesQueues;
    std::map<std::string, std::unique_ptr<AsyncTensorQueue>> raggedOffsetsQueues;
    std::vector<uint64_t> layoutTensorOrdinals;
    std::vector<uint64_t> layoutWindowedTensorOrdinals;
    std::vector<uint64_t> layoutRaggedTensorOrdinals;

    uint64_t batchSize;
    uint64_t batchQueueDepth;
    uint64_t shardReadQueueDepth;
    uint64_t shardRequestQueueDepth;
    uint64_t completedBatchQueueDepth;
    uint64_t recordSizeBytes;
    uint64_t batchesPerEpoch;
    uint64_t numDatasetExamples;
    // Scheduling may run ahead of delivery by the prefetch depth. Keep the
    // two cursors separate so getNextBatchNum() never has to wait for a ready
    // batch or report the assembler's speculative scheduling position.
    uint64_t nextBatchToSchedule;
    uint64_t nextBatchToDeliver;
    uint64_t nextLogicalPosition;
    uint64_t nextBatchOrdinal;
    uint64_t nextPublishOrdinal;
    bool randomized;
    bool wrapTail;
    std::unique_ptr<FullPeriodRandom> randomizer;

    AsyncQueue<IndexedBatchLoadWork> loadWorkQueue;
    AsyncQueue<IndexedCompletedBatch> completedBatchQueue;
    AsyncQueue<IndexedReadyBatch> readyBatchQueue;
    std::vector<std::thread> loadWorkerThreads;
    std::thread assemblerThread;

    std::map<uint64_t, std::shared_ptr<IndexedBatchState>> pendingBatches;
    mutable std::mutex pendingBatchesMutex;

    std::atomic<uint64_t> statsRecordsRequested{0};
    std::atomic<uint64_t> statsLogicalRecordBytesRequested{0};
    std::atomic<uint64_t> statsReadCallsSubmitted{0};
    std::atomic<uint64_t> statsReadBytesSubmitted{0};
    std::atomic<uint64_t> statsReadCallsCompleted{0};
    std::atomic<uint64_t> statsReadBytesCompleted{0};
    std::atomic<uint64_t> statsWindowedSourceReadCalls{0};
    std::atomic<uint64_t> statsWindowedSourceReadBytes{0};
    std::atomic<uint64_t> statsRecordsCopied{0};
    std::atomic<uint64_t> statsRecordCopyBytes{0};
    std::atomic<uint64_t> statsRecordCopyMemcpyCalls{0};
    std::atomic<uint64_t> statsRecordCopyActiveNanoseconds{0};
    std::atomic<uint64_t> statsRecordCopyPopWaitNanoseconds{0};
    std::atomic<uint64_t> statsCompletedRecordQueuePushWaitNanoseconds{0};
    std::atomic<uint64_t> statsCopiedRecordQueuePushWaitNanoseconds{0};
    std::atomic<uint64_t> statsBatchesAssembled{0};
    std::atomic<uint64_t> statsBatchesDelivered{0};
    std::atomic<uint64_t> statsBatchBuffersReturned{0};
    std::atomic<uint64_t> statsLoadWorkPopWaitNanoseconds{0};
    std::atomic<uint64_t> statsLoadWorkPopCalls{0};
    std::atomic<uint64_t> statsLoadWorkerBatches{0};
    std::atomic<uint64_t> statsLoadWorkerActiveNanoseconds{0};
    std::atomic<uint64_t> statsLoadWorkerReadSubmitNanoseconds{0};
    std::atomic<uint64_t> statsLoadWorkerReadDrainNanoseconds{0};
    std::atomic<uint64_t> statsLoadWorkerCompletedBatchPushWaitNanoseconds{0};
    std::atomic<uint64_t> statsReadvSubmitNanoseconds{0};
    std::atomic<uint64_t> statsReadvSubmitBackpressureCount{0};
    std::atomic<uint64_t> statsReadvSubmitBackpressureNanoseconds{0};
    std::atomic<uint64_t> statsReadvCompletionWaitCalls{0};
    std::atomic<uint64_t> statsReadvCompletionWaitNanoseconds{0};
    std::atomic<uint64_t> statsReaderDrainCalls{0};
    std::atomic<uint64_t> statsReaderDrainNanoseconds{0};
    std::atomic<uint64_t> statsReaderDrainContextVisits{0};
    std::atomic<uint64_t> statsReaderDrainSubmitCalls{0};
    std::atomic<uint64_t> statsReaderDrainSubmitNanoseconds{0};
    std::atomic<uint64_t> statsReaderDrainWaitLoopNanoseconds{0};
    std::atomic<uint64_t> statsReaderDrainCompletionProcessNanoseconds{0};
    std::atomic<uint64_t> statsReaderDrainCompletions{0};
    std::atomic<uint64_t> statsReaderDrainMaxInflightReads{0};
    std::atomic<uint64_t> statsReaderShardContextOpenCount{0};
    std::atomic<uint64_t> statsReaderMaxOpenShardContexts{0};
    std::atomic<uint64_t> statsReaderLoadExampleCalls{0};
    std::atomic<uint64_t> statsReaderLoadExampleNanoseconds{0};
    std::atomic<uint64_t> statsReaderResolveShardNanoseconds{0};
    std::atomic<uint64_t> statsReaderShardContextLookupCalls{0};
    std::atomic<uint64_t> statsReaderShardContextCacheHits{0};
    std::atomic<uint64_t> statsReaderShardContextCacheMisses{0};
    std::atomic<uint64_t> statsReaderShardContextLookupNanoseconds{0};
    std::atomic<uint64_t> statsReaderShardReadRequestNanoseconds{0};
    std::atomic<uint64_t> statsReaderIovecSlotAcquireNanoseconds{0};
    std::atomic<uint64_t> statsReaderIovecFillNanoseconds{0};
    std::atomic<uint64_t> statsReaderReadvSubmitCallNanoseconds{0};
    std::atomic<uint64_t> statsGetBatchCalls{0};
    std::atomic<uint64_t> statsGetBatchReadyQueueEmptyCount{0};
    std::atomic<uint64_t> statsGetBatchImmediateCount{0};
    std::atomic<uint64_t> statsGetBatchWaitNanoseconds{0};
    std::atomic<uint64_t> statsGetBatchTensorUnloadWaitNanoseconds{0};
    std::atomic<uint64_t> statsReturnBufferCalls{0};
    std::atomic<uint64_t> statsReturnBufferWaitNanoseconds{0};
    std::atomic<uint64_t> statsStartBatchCalls{0};
    std::atomic<uint64_t> statsStartBatchTensorAcquireNanoseconds{0};
    std::atomic<uint64_t> statsStartBatchPlanningNanoseconds{0};
    std::atomic<uint64_t> statsPushLoadWorkWaitNanoseconds{0};
    std::atomic<uint64_t> statsWaitForCompletedBatchCalls{0};
    std::atomic<uint64_t> statsWaitForCompletedBatchNanoseconds{0};
    std::atomic<uint64_t> statsPublishCompletedBatchCalls{0};
    std::atomic<uint64_t> statsPublishCompletedBatchNanoseconds{0};
    mutable std::mutex statsMutex;
    std::string resolvedIoBackend;

    mutable std::mutex workerExceptionMutex;
    std::exception_ptr workerException;
    std::mutex batchDeliveryMutex;
    std::mutex returnBuffersMutex;
    uint64_t loadWorkerThreadCount;
    uint64_t loadWorkQueueDepth;
    uint64_t recordCopyThreadCount;
    uint64_t recordBufferPoolDepth;

    void open();
    void close();

    void loadWorkerThread(uint64_t workerIndex);
    void loadWorkerThreadMain(uint64_t workerIndex);
    void batchAssemblerThread();
    void batchAssemblerThreadMain();

    bool startNextBatch();
    bool canStartNextBatchWithoutBlocking();
    bool pushLoadWork(const IndexedBatchLoadWork &work);
    bool waitForCompletedBatch();
    void markAvailableCompletedBatches();
    bool markBatchLoaded(uint64_t batchOrdinal);
    bool publishCompletedBatches();
    uint64_t pendingBatchCount() const;
    void fillPendingBatchAgeStats(IndexedBatchAssemblerStats &stats) const;
    uint64_t nextLogicalSplitPosition();
    void validateGlobalIndex(uint64_t index, const char *context) const;
    void materializeRaggedBatch(IndexedDatasetReader::Session &session, IndexedBatchState &batchState) const;
    void validateReturnedTensorMapExact(const std::map<std::string, ThorImplementation::Tensor> &tensors) const;
    void validateReturnedRaggedTensorMapExact(
        const std::map<std::string, ThorImplementation::RaggedTensor> &raggedTensors) const;
    void recordWorkerException(std::exception_ptr exception);
    void throwIfWorkerFailed() const;
    void setResolvedIoBackend(const std::string &backendName);
    void emitStatsIfEnabled(const char *event, uint64_t batchNum = 0);
};

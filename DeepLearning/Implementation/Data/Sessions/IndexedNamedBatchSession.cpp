#include "DeepLearning/Implementation/Data/Sessions/IndexedNamedBatchSession.h"
#include "DeepLearning/Implementation/Data/Sessions/IndexedNamedBatchSessionFactory.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Data/FileDatasetRuntimeAccess.h"
#include "Utilities/Common/SynchronizationDiagnostics.h"
#include "Utilities/Common/NotifiedWait.h"

#include <exception>
#include <map>
#include <new>
#include <stdexcept>
#include <utility>

namespace {

const char *splitNameForStats(ExampleType exampleType) {
    if (exampleType == ExampleType::TRAIN) {
        return "train";
    }
    if (exampleType == ExampleType::VALIDATE) {
        return "validate";
    }
    if (exampleType == ExampleType::TEST) {
        return "test";
    }
    return "unknown";
}

void splitHostBatchBuffersOrThrow(
    const Batch &batch,
    std::map<std::string, ThorImplementation::Tensor> &tensors,
    std::map<std::string, ThorImplementation::RaggedTensor> &raggedTensors,
    const std::string &context) {
    tensors.clear();
    raggedTensors.clear();
    for (const auto &[name, value] : batch.values()) {
        if (std::holds_alternative<ThorImplementation::Tensor>(value)) {
            tensors.emplace(name, std::get<ThorImplementation::Tensor>(value));
        } else if (std::holds_alternative<ThorImplementation::RaggedTensor>(value)) {
            raggedTensors.emplace(name, std::get<ThorImplementation::RaggedTensor>(value));
        } else {
            throw std::runtime_error(context + " contains device-resident batch input '" + name +
                                     "', but indexed file sessions own host buffers only.");
        }
    }
}

}  // namespace

IndexedNamedBatchSession::IndexedNamedBatchSession(std::shared_ptr<const Thor::FileDataset> dataset,
                                                   Thor::DatasetSplitManifest splits,
                                                   Thor::BatchPolicy batching,
                                                   uint64_t batchQueueDepth,
                                                   Thor::DatasetFieldMaterializationRequirements fieldRequirements)
    : dataset(std::move(dataset)),
      splitManifest(std::move(splits)),
      fieldRequirements(std::move(fieldRequirements)),
      batchQueueDepth(batchQueueDepth),
      randomizeTrain(batching.getRandomizeTrain()),
      seed(batching.getRandomSeed()) {
    if (this->dataset == nullptr) {
        throw std::runtime_error("IndexedNamedBatchSession dataset must not be null.");
    }
    if (batchQueueDepth == 0) {
        throw std::runtime_error("IndexedNamedBatchSession batch_queue_depth must be >= 1.");
    }

    splitManifest.validateAgainst(*this->dataset);
    if (this->fieldRequirements.empty()) {
        for (const Thor::DatasetField& field : this->dataset->getSchema().getFields()) {
            if (field.kind == Thor::DatasetFieldKind::RAGGED) {
                throw std::runtime_error(
                    "IndexedNamedBatchSession requires an explicit materialization descriptor for ragged field '" +
                    field.name + "'.");
            }
            this->fieldRequirements.emplace(
                field.id, Thor::DatasetFieldMaterializationRequirement::dense(field.id));
        }
    }
    this->batchSize = batching.getBatchSize();
    for (const auto& [fieldId, requirement] : this->fieldRequirements) {
        if (fieldId != requirement.fieldId) {
            throw std::runtime_error("IndexedNamedBatchSession field requirement key/id mismatch.");
        }
        const Thor::DatasetField& field = this->dataset->getSchema().getField(fieldId);
        if (field.kind == Thor::DatasetFieldKind::RAGGED) {
            if (!requirement.raggedTensorDescriptor.has_value()) {
                throw std::runtime_error(
                    "IndexedNamedBatchSession ragged field '" + field.name +
                    "' requires a materialization descriptor.");
            }
            const auto& descriptor = requirement.raggedTensorDescriptor.value();
            if (descriptor.getValuesDataType() != field.dataType ||
                descriptor.getTrailingDimensions() != field.dimensions ||
                descriptor.getBatchSize() != this->batchSize) {
                throw std::runtime_error(
                    "IndexedNamedBatchSession ragged materialization contract does not match field '" +
                    field.name + "'.");
            }
        } else if (requirement.raggedTensorDescriptor.has_value()) {
            throw std::runtime_error(
                "IndexedNamedBatchSession non-ragged field '" + field.name +
                "' cannot carry a RaggedTensor materialization descriptor.");
        }
    }
    numDatasetExamples = this->dataset->getNumExamples();


    rebuildAssemblers(/*wrapTail=*/false);
    recyclerThread = std::thread(&IndexedNamedBatchSession::recyclerMain, this);
}

IndexedNamedBatchSession::~IndexedNamedBatchSession() { cancel(); }

void IndexedNamedBatchSession::validateIndex(uint64_t index, const char *splitName) const {
    if (index >= numDatasetExamples) {
        throw std::runtime_error(std::string("IndexedNamedBatchSession ") + splitName +
                                 "_indices contains row index outside dataset row count.");
    }
}

void IndexedNamedBatchSession::validateIndices(const Thor::ExampleIndexSet &indices, const char *splitName) const {
    if (indices.isRangeBacked()) {
        for (const Thor::ExampleIndexRange &range : indices.getRanges()) {
            validateIndex(range.last(), splitName);
        }
        return;
    }
    for (uint64_t position = 0; position < indices.size(); ++position) {
        validateIndex(indices.at(position), splitName);
    }
}

std::unique_ptr<IndexedBatchAssembler> IndexedNamedBatchSession::createAssembler(
    std::shared_ptr<const Thor::ExampleIndexSet> indices,
    const char *splitName,
    bool randomized,
    std::optional<uint64_t> splitSeed,
    bool wrapTail) const {
    if (indices == nullptr || indices->empty()) {
        return nullptr;
    }
    validateIndices(*indices, splitName);
    const std::shared_ptr<IndexedDatasetReader> &reader =
        ThorImplementation::FileDatasetRuntimeAccess::reader(*dataset);
    const DatasetLayout &layout =
        ThorImplementation::FileDatasetRuntimeAccess::layout(*dataset);
    std::map<std::string, ThorImplementation::RaggedTensorDescriptor> raggedTensorDescriptors;
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        (void)fieldId;
        if (!requirement.raggedTensorDescriptor.has_value()) {
            continue;
        }
        const Thor::DatasetField &field = dataset->getSchema().getField(requirement.fieldId);
        THOR_THROW_IF_FALSE(field.kind == Thor::DatasetFieldKind::RAGGED);
        raggedTensorDescriptors.emplace(field.name, requirement.raggedTensorDescriptor.value());
    }
    return std::make_unique<IndexedBatchAssembler>(
        reader,
        layout,
        std::move(indices),
        splitName,
        batchSize,
        batchQueueDepth,
        randomized,
        splitSeed,
        wrapTail,
        std::move(raggedTensorDescriptors));
}


void IndexedNamedBatchSession::rebuildAssemblers(bool wrapTail) {
    trainAssembler.reset();
    validateAssembler.reset();
    testAssembler.reset();
    trainAssembler = createAssembler(
        splitManifest.getSharedTrain(), "train", randomizeTrain, seed, wrapTail);
    validateAssembler = createAssembler(
        splitManifest.getSharedValidate(), "validate", false, std::nullopt, wrapTail);
    testAssembler = createAssembler(
        splitManifest.getSharedTest(), "test", false, std::nullopt, wrapTail);
}

void IndexedNamedBatchSession::setBatchTailModeForRuntimeImpl(
    ThorImplementation::BatchTailMode mode) {
    THOR_THROW_IF_FALSE(!cancelled.load(std::memory_order_acquire));
    {
        std::lock_guard<std::mutex> lock(recyclerMutex);
        THOR_THROW_IF_FALSE(pendingReturnedBuffers.empty());
    }
    rebuildAssemblers(mode == ThorImplementation::BatchTailMode::WRAP);
}

IndexedBatchAssembler *IndexedNamedBatchSession::assemblerFor(ExampleType exampleType) {
    if (exampleType == ExampleType::TRAIN) {
        return trainAssembler.get();
    }
    if (exampleType == ExampleType::VALIDATE) {
        return validateAssembler.get();
    }
    if (exampleType == ExampleType::TEST) {
        return testAssembler.get();
    }
    throw std::runtime_error("Unsupported ExampleType");
}

const IndexedBatchAssembler *IndexedNamedBatchSession::assemblerFor(ExampleType exampleType) const {
    if (exampleType == ExampleType::TRAIN) {
        return trainAssembler.get();
    }
    if (exampleType == ExampleType::VALIDATE) {
        return validateAssembler.get();
    }
    if (exampleType == ExampleType::TEST) {
        return testAssembler.get();
    }
    throw std::runtime_error("Unsupported ExampleType");
}

Batch IndexedNamedBatchSession::acquireBatch(ExampleType exampleType, uint64_t &batchNum) {
    if (cancelled.load(std::memory_order_acquire)) {
        throw std::runtime_error("IndexedNamedBatchSession has been cancelled.");
    }
    throwIfRecyclerFailed();
    IndexedBatchAssembler *assembler = assemblerFor(exampleType);
    if (assembler == nullptr) {
        throw std::runtime_error("IndexedNamedBatchSession cannot get a batch from an empty split.");
    }

    std::map<std::string, ThorImplementation::Tensor> tensors;
    std::map<std::string, ThorImplementation::RaggedTensor> raggedTensors;
    IndexedReadyBatch readyBatch;
    assembler->acquireBatch(tensors, raggedTensors, readyBatch);
    batchNum = readyBatch.batchNum;
    auto sourceTensors = std::make_shared<std::map<std::string, ThorImplementation::Tensor>>(
        std::move(tensors));
    auto sourceRaggedTensors =
        std::make_shared<std::map<std::string, ThorImplementation::RaggedTensor>>(std::move(raggedTensors));
    Batch batch = batchFromTensorMap(*sourceTensors);
    for (const auto &[name, ragged] : *sourceRaggedTensors) {
        batch.insert(name, ragged);
    }
    if (readyBatch.validExampleCount < getBatchSize()) {
        batch.setValidExampleCount(readyBatch.validExampleCount);
    }

    std::set<std::string> fieldNames;
    for (const auto &[name, tensor] : *sourceTensors) {
        (void)tensor;
        fieldNames.insert(name);
    }
    for (const auto &[name, ragged] : *sourceRaggedTensors) {
        (void)ragged;
        fieldNames.insert(name);
    }

    std::shared_ptr<IndexedNamedBatchSession> sharedSelf =
        std::dynamic_pointer_cast<IndexedNamedBatchSession>(shared_from_this());
    THOR_THROW_IF_FALSE(sharedSelf != nullptr);
    std::weak_ptr<IndexedNamedBatchSession> weakSelf = sharedSelf;
    Thor::BatchSourceOwner sourceOwner(
        [weakSelf, exampleType, sourceTensors, sourceRaggedTensors](std::vector<Event> consumedEvents) mutable {
            if (std::shared_ptr<IndexedNamedBatchSession> session = weakSelf.lock()) {
                session->enqueueReturnedBuffers(
                    exampleType,
                    std::move(sourceTensors),
                    std::move(sourceRaggedTensors),
                    std::move(consumedEvents));
                return;
            }
            // A session normally remains alive through BatchLease ownership. If
            // teardown has already broken that relationship, still keep host
            // buffers alive until all asynchronous input copies have completed.
            Event::synchronizeEachNoThrow(consumedEvents);
        });
    addBatchSourceResource(batch, std::move(fieldNames), std::move(sourceOwner));
    return batch;
}

void IndexedNamedBatchSession::recycleBatch(ExampleType exampleType, Batch &&batch) {
    if (batch.ownsSourceResourceLifecycle()) {
        // The source owner, rather than BatchLease destruction, returns the
        // assembler buffers after every NetworkInput upload has consumed them.
        // Batch copies retain source references but do not own this lifecycle.
        // Require the complete source-reference contract before releasing them.
        THOR_THROW_IF_FALSE(batch.allFieldsHaveSourceReferences());
        batch.clear();
        return;
    }

    if (cancelled.load(std::memory_order_acquire)) {
        return;
    }
    throwIfRecyclerFailed();
    IndexedBatchAssembler *assembler = assemblerFor(exampleType);
    if (assembler == nullptr) {
        throw std::runtime_error("IndexedNamedBatchSession cannot return buffers to an empty split.");
    }

    std::map<std::string, ThorImplementation::Tensor> tensors;
    std::map<std::string, ThorImplementation::RaggedTensor> raggedTensors;
    splitHostBatchBuffersOrThrow(
        batch, tensors, raggedTensors, "IndexedNamedBatchSession returned batch");
    assembler->returnBuffers(tensors, raggedTensors);
}

uint64_t IndexedNamedBatchSession::getNumBatchesPerEpoch(ExampleType exampleType) {
    const IndexedBatchAssembler *assembler = assemblerFor(exampleType);
    return assembler == nullptr ? 0 : assembler->getNumBatchesPerEpoch();
}

uint64_t IndexedNamedBatchSession::getNumExamples(ExampleType exampleType) {
    const IndexedBatchAssembler *assembler = assemblerFor(exampleType);
    return assembler == nullptr ? 0 : assembler->getNumExamples();
}

uint64_t IndexedNamedBatchSession::getNextBatchNum(ExampleType exampleType) {
    IndexedBatchAssembler *assembler = assemblerFor(exampleType);
    return assembler == nullptr ? 0 : assembler->getNextBatchNum();
}



IndexedBatchAssemblerStats IndexedNamedBatchSession::getStatsSnapshot(ExampleType exampleType) {
    throwIfRecyclerFailed();
    IndexedBatchAssembler *assembler = assemblerFor(exampleType);
    if (assembler != nullptr) {
        return assembler->getStatsSnapshot();
    }

    IndexedBatchAssemblerStats stats;
    stats.splitName = splitNameForStats(exampleType);
    stats.targetBatchQueueDepth = batchQueueDepth;
    stats.recordSizeBytes =
        ThorImplementation::FileDatasetRuntimeAccess::layout(*dataset).recordSizeBytes();
    stats.resolvedIoBackend = "empty";
    return stats;
}

const DatasetLayout &IndexedNamedBatchSession::getLayout() const {
    return ThorImplementation::FileDatasetRuntimeAccess::layout(*dataset);
}

uint64_t IndexedNamedBatchSession::getNumDatasetExamples() const { return numDatasetExamples; }

uint64_t IndexedNamedBatchSession::getBatchQueueDepth() const { return batchQueueDepth; }

bool IndexedNamedBatchSession::getRandomizeTrain() const { return randomizeTrain; }

std::optional<uint64_t> IndexedNamedBatchSession::getRandomSeed() const { return seed; }

const Thor::ExampleIndexSet &IndexedNamedBatchSession::getSplitIndices(ExampleType exampleType) const {
    if (exampleType == ExampleType::TRAIN) {
        return splitManifest.getTrain();
    }
    if (exampleType == ExampleType::VALIDATE) {
        return splitManifest.getValidate();
    }
    if (exampleType == ExampleType::TEST) {
        return splitManifest.getTest();
    }
    throw std::runtime_error("Unsupported ExampleType");
}

bool IndexedNamedBatchSession::hasExplicitTestSplit() const { return splitManifest.hasExplicitTestSplit(); }

void IndexedNamedBatchSession::enqueueReturnedBuffers(
    ExampleType exampleType,
    std::shared_ptr<std::map<std::string, ThorImplementation::Tensor>> tensors,
    std::shared_ptr<std::map<std::string, ThorImplementation::RaggedTensor>> raggedTensors,
    std::vector<Event> consumedEvents) noexcept {
    if (tensors == nullptr || raggedTensors == nullptr) {
        return;
    }

    // A manually released batch, or any batch that was never submitted to a
    // NetworkInput, has no asynchronous source consumers. Return those buffers
    // synchronously so the observable assembler counters and ready-buffer pool
    // preserve their historical immediate-after-reset behavior.
    if (consumedEvents.empty()) {
        std::lock_guard<std::mutex> guard(recyclerMutex);
        if (recyclerStopping || cancelled.load(std::memory_order_acquire)) {
            return;
        }
        try {
            IndexedBatchAssembler *assembler = assemblerFor(exampleType);
            if (assembler != nullptr) {
                assembler->returnBuffers(*tensors, *raggedTensors);
            }
        } catch (...) {
            recordRecyclerFailureLocked(std::current_exception());
        }
        return;
    }

    // Built first so it stays ours if the push throws: a deque push that throws has no effect.
    PendingReturnedBuffers entry{exampleType, std::move(tensors), std::move(raggedTensors), std::move(consumedEvents)};
    std::exception_ptr requeueFailure;
    try {
        std::lock_guard<std::mutex> guard(recyclerMutex);
#ifdef THOR_DEBUG
        if (ThorImplementation::detail::takeInjectedBatchRequeueFailureForTests()) throw std::bad_alloc();
#endif
        if (!recyclerStopping) {
            pendingReturnedBuffers.push_back(std::move(entry));
            recyclerNotEmpty.notify_one();
            return;
        }
    } catch (...) {
        requeueFailure = std::current_exception();
    }

    // The recycler is shutting down, or requeuing failed (the queue allocates). Do not destroy the host source tensors
    // until outstanding asynchronous copies have stopped reading them.
    Event::synchronizeEachNoThrow(entry.consumedEvents);
    if (requeueFailure != nullptr) {
        // The buffers never get back to their assembler, so fail the session rather than leave an acquire waiting.
        std::lock_guard<std::mutex> guard(recyclerMutex);
        recordRecyclerFailureLocked(requeueFailure);
    }
}

void IndexedNamedBatchSession::recyclerMain() noexcept {
    while (true) {
        PendingReturnedBuffers pending;
        {
            std::unique_lock<std::mutex> lock(recyclerMutex);
            ThorImplementation::waitForNotification(recyclerNotEmpty, lock, ThorImplementation::kNotificationSafetyRecheckInterval, [&] {
                return recyclerStopping || !pendingReturnedBuffers.empty();
            });
            if (pendingReturnedBuffers.empty()) {
                return;
            }
            pending = std::move(pendingReturnedBuffers.front());
            pendingReturnedBuffers.pop_front();
        }

        try {
            for (Event &event : pending.consumedEvents) {
                event.synchronize();
            }
            if (!cancelled.load(std::memory_order_acquire)) {
                IndexedBatchAssembler *assembler = assemblerFor(pending.exampleType);
                if (assembler != nullptr) {
                    assembler->returnBuffers(*pending.tensors, *pending.raggedTensors);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(recyclerMutex);
            recordRecyclerFailureLocked(std::current_exception());
        }
    }
}

// Called with recyclerMutex held. Keeps the first failure for acquireBatch to throw, and fails the assemblers too: buffers
// that were not returned never will be, so an acquire already waiting on an assembler for them must wake and throw.
void IndexedNamedBatchSession::recordRecyclerFailureLocked(std::exception_ptr failure) noexcept {
    if (recyclerFailure == nullptr) {
        recyclerFailure = failure;
    }
    if (recyclerStopping) {
        return;  // cancel() is tearing the assemblers down; nothing waits on them.
    }
    for (IndexedBatchAssembler *assembler : {trainAssembler.get(), validateAssembler.get(), testAssembler.get()}) {
        if (assembler != nullptr) {
            assembler->fail(failure);
        }
    }
}

void IndexedNamedBatchSession::stopRecycler() noexcept {
    {
        std::lock_guard<std::mutex> guard(recyclerMutex);
        recyclerStopping = true;
    }
    recyclerNotEmpty.notify_all();
    if (recyclerThread.joinable()) {
        recyclerThread.join();
    }
}

void IndexedNamedBatchSession::throwIfRecyclerFailed() const {
    std::exception_ptr failure;
    {
        std::lock_guard<std::mutex> guard(recyclerMutex);
        failure = recyclerFailure;
    }
    if (failure != nullptr) {
        std::rethrow_exception(failure);
    }
}

void IndexedNamedBatchSession::cancel() {
    if (cancelled.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    stopRecycler();
    trainAssembler.reset();
    validateAssembler.reset();
    testAssembler.reset();
}

namespace ThorImplementation {

std::shared_ptr<Thor::BatchSession> openIndexedNamedBatchSession(
    std::shared_ptr<const Thor::FileDataset> dataset,
    const Thor::DatasetSplitManifest &splits,
    const Thor::BatchPolicy &batching,
    uint64_t maxInFlightBatches,
    const Thor::DatasetFieldMaterializationRequirements &fieldRequirements) {
    return std::make_shared<IndexedNamedBatchSession>(
        std::move(dataset), splits, batching, maxInFlightBatches, fieldRequirements);
}

}  // namespace ThorImplementation

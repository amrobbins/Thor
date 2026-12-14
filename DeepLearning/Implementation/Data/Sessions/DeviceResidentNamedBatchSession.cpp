#include "DeepLearning/Implementation/Data/Sessions/DeviceResidentNamedBatchSession.h"
#include "DeepLearning/Implementation/Data/BatchCardinality.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Data/Residency/DeviceResidentNamedGatherKernel.h"
#include "Utilities/Common/SynchronizationDiagnostics.h"
#include "Utilities/Common/NotifiedWait.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

using ThorImplementation::DataType;
using ThorImplementation::RaggedTensor;
using ThorImplementation::RaggedTensorDescriptor;
using ThorImplementation::RowPartitionRuntime;
using ThorImplementation::Tensor;
using ThorImplementation::TensorDescriptor;
using ThorImplementation::TensorPlacement;

namespace {

struct BatchTensorSpec {
    std::string name;
    DataType dataType = DataType::FP32;
    std::vector<uint64_t> exampleDimensions;
};

uint64_t batchesFor(uint64_t numExamples, uint64_t batchSize) {
    THOR_THROW_IF_FALSE(batchSize > 0);
    return (numExamples / batchSize) + ((numExamples % batchSize) == 0 ? 0 : 1);
}

const char *splitNameFor(ExampleType exampleType) {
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

std::vector<uint64_t> batchDimensionsFor(
    const std::vector<uint64_t> &exampleDimensions,
    uint64_t batchSize) {
    std::vector<uint64_t> dimensions;
    dimensions.reserve(exampleDimensions.size() + 1);
    dimensions.push_back(batchSize);
    dimensions.insert(dimensions.end(), exampleDimensions.begin(), exampleDimensions.end());
    return dimensions;
}

std::vector<BatchTensorSpec> batchTensorSpecsFor(const DatasetLayout &layout) {
    std::vector<BatchTensorSpec> specs;
    specs.reserve(layout.tensors().size() + layout.windowedTensors().size() * 2);
    for (const DatasetLayout::TensorSpec &spec : layout.tensors()) {
        specs.push_back(BatchTensorSpec{spec.name, spec.dataType, spec.dimensions});
    }
    for (const DatasetLayout::WindowedTensorSpec &spec : layout.windowedTensors()) {
        specs.push_back(BatchTensorSpec{spec.name, spec.dataType, spec.dimensions});
        if (spec.maskName.has_value()) {
            specs.push_back(BatchTensorSpec{
                spec.maskName.value(),
                DataType::UINT8,
                std::vector<uint64_t>{spec.windowLength()}});
        }
    }
    return specs;
}

void stageRaggedOffsets(const std::vector<uint64_t> &hostOffsets, Tensor &staging) {
    THOR_THROW_IF_FALSE(staging.isInitialized());
    THOR_THROW_IF_FALSE(
        staging.getPlacement().getMemDevice() == TensorPlacement::MemDevices::CPU);
    THOR_THROW_IF_FALSE(staging.getDimensions().size() == 1);
    THOR_THROW_IF_FALSE(staging.getDimensions().front() == hostOffsets.size());

    switch (staging.getDataType()) {
        case DataType::UINT32: {
            uint32_t *destination = staging.getMemPtr<uint32_t>();
            for (size_t i = 0; i < hostOffsets.size(); ++i) {
                THOR_THROW_IF_FALSE(hostOffsets[i] <= std::numeric_limits<uint32_t>::max());
                destination[i] = static_cast<uint32_t>(hostOffsets[i]);
            }
            return;
        }
        case DataType::UINT64: {
            uint64_t *destination = staging.getMemPtr<uint64_t>();
            std::copy(hostOffsets.begin(), hostOffsets.end(), destination);
            return;
        }
        default:
            break;
    }
    throw std::runtime_error(
        "Device-resident ragged offsets staging requires UINT32 or UINT64 dtype.");
}

}  // namespace

DeviceResidentNamedBatchSession::DeviceResidentNamedBatchSession(
    Thor::DeviceDatasetLease dataset,
    Thor::DatasetSplitManifest splits,
    Thor::BatchPolicy batching,
    uint64_t batchQueueDepth,
    std::string datasetName)
    : Thor::BatchSession(std::move(datasetName)),
      dataset(std::move(dataset)),
      splits(std::move(splits)),
      batching(std::move(batching)),
      batchQueueDepth(batchQueueDepth) {
    if (!this->dataset) {
        throw std::runtime_error("DeviceResidentNamedBatchSession requires a dataset.");
    }
    if (batchQueueDepth == 0) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession batch_queue_depth must be >= 1.");
    }
    if (this->splits.getDatasetId() != this->dataset->getDatasetId()) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession split manifest belongs to a different dataset.");
    }
    if (this->splits.getNumExamples() != this->dataset->getNumExamples()) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession split manifest row count does not match resident dataset.");
    }

    this->batchSize = this->batching.getBatchSize();
    for (const Thor::DatasetField &field : this->dataset->getSchema().getFields()) {
        if (field.kind == Thor::DatasetFieldKind::RAGGED) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession requires explicit materialization descriptors for ragged dataset fields.");
        }
        fieldRequirements.emplace(
            field.id, Thor::DatasetFieldMaterializationRequirement::dense(field.id));
    }
    for (const BatchTensorSpec &spec : batchTensorSpecsFor(this->dataset->getLayout())) {
        if (!this->dataset->hasTensor(spec.name)) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession resident dataset is missing tensor '" +
                spec.name + "'.");
        }
    }

    initializeSplit(
        ExampleType::TRAIN,
        this->splits.getSharedTrain(),
        this->batching.getRandomizeTrain(),
        this->batching.getRandomSeed());
    initializeSplit(
        ExampleType::VALIDATE,
        this->splits.getSharedValidate(),
        false,
        std::nullopt);
    initializeSplit(
        ExampleType::TEST,
        this->splits.getSharedTest(),
        false,
        std::nullopt);
}

DeviceResidentNamedBatchSession::DeviceResidentNamedBatchSession(
    Thor::DeviceDatasetLease dataset,
    Thor::DeviceDatasetSessionDescription session,
    uint64_t batchQueueDepth,
    std::string datasetName)
    : Thor::BatchSession(std::move(datasetName)),
      dataset(std::move(dataset)),
      splits(session.getSplits()),
      batching(session.getBatching()),
      fieldRequirements(session.getFieldRequirements()),
      batchQueueDepth(batchQueueDepth) {
    if (!this->dataset) {
        throw std::runtime_error("DeviceResidentNamedBatchSession requires a dataset.");
    }
    if (batchQueueDepth == 0) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession batch_queue_depth must be >= 1.");
    }
    if (this->splits.getDatasetId() != this->dataset->getDatasetId()) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession split manifest belongs to a different dataset.");
    }
    if (this->splits.getNumExamples() != this->dataset->getNumExamples()) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession split manifest row count does not match resident dataset.");
    }

    this->batchSize = this->batching.getBatchSize();
    if (fieldRequirements.empty()) {
        for (const Thor::DatasetField &field : this->dataset->getSchema().getFields()) {
            if (field.kind == Thor::DatasetFieldKind::RAGGED) {
                throw std::runtime_error(
                    "DeviceResidentNamedBatchSession requires an explicit materialization descriptor for ragged field '" +
                    field.name + "'.");
            }
            fieldRequirements.emplace(
                field.id, Thor::DatasetFieldMaterializationRequirement::dense(field.id));
        }
    }
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (fieldId != requirement.fieldId) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession field requirement key/id mismatch.");
        }
        const Thor::DatasetField &field = this->dataset->getSchema().getField(fieldId);
        if (field.kind == Thor::DatasetFieldKind::RAGGED) {
            if (!requirement.raggedTensorDescriptor.has_value()) {
                throw std::runtime_error(
                    "DeviceResidentNamedBatchSession ragged field '" + field.name +
                    "' requires a materialization descriptor.");
            }
            const RaggedTensorDescriptor &descriptor =
                requirement.raggedTensorDescriptor.value();
            if (descriptor.getValuesDataType() != field.dataType ||
                descriptor.getTrailingDimensions() != field.dimensions ||
                descriptor.getBatchSize() != this->batchSize) {
                throw std::runtime_error(
                    "DeviceResidentNamedBatchSession ragged materialization contract does not match field '" +
                    field.name + "'.");
            }
            if (!this->dataset->hasSnapshotRaggedField(field.name)) {
                throw std::runtime_error(
                    "DeviceResidentNamedBatchSession resident dataset is missing ragged field '" +
                    field.name + "'.");
            }
        } else if (requirement.raggedTensorDescriptor.has_value()) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession non-ragged field '" + field.name +
                "' cannot carry a RaggedTensor materialization descriptor.");
        }
    }
    for (const BatchTensorSpec &spec : batchTensorSpecsFor(this->dataset->getLayout())) {
        if (!this->dataset->hasTensor(spec.name)) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession resident dataset is missing tensor '" +
                spec.name + "'.");
        }
    }

    initializeSplit(
        ExampleType::TRAIN,
        this->splits.getSharedTrain(),
        this->batching.getRandomizeTrain(),
        this->batching.getRandomSeed());
    initializeSplit(
        ExampleType::VALIDATE,
        this->splits.getSharedValidate(),
        false,
        std::nullopt);
    initializeSplit(
        ExampleType::TEST,
        this->splits.getSharedTest(),
        false,
        std::nullopt);
}

DeviceResidentNamedBatchSession::~DeviceResidentNamedBatchSession() {
    cancel();
    // Pending batch tensors may still be read by NetworkInput D2D copies. Keep
    // those allocations alive until every source-consumed event has completed.
    for (auto &entry : splitRuntimes) {
        if (entry.second == nullptr) {
            continue;
        }
        std::lock_guard<std::mutex> guard(entry.second->mutex);
        for (SplitRuntime::PendingBatch &pending : entry.second->pendingBatches) {
            Event::synchronizeEachNoThrow(pending.consumedEvents);
        }
    }
}

void DeviceResidentNamedBatchSession::cancel() {
    if (cancelled.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    // cancelled is not set under a split's mutex: taking the mutex before notifying ensures an acquire that found it unset
    // is already waiting, so the notification cannot fall between its check and its wait.
    for (auto &entry : splitRuntimes) {
        if (entry.second != nullptr) {
            { std::lock_guard<std::mutex> guard(entry.second->mutex); }
            entry.second->notEmpty.notify_all();
        }
    }
}

void DeviceResidentNamedBatchSession::initializeSplit(
    ExampleType exampleType,
    std::shared_ptr<const Thor::ExampleIndexSet> sourceIndices,
    bool randomized,
    std::optional<uint64_t> seed) {
    auto runtime = std::make_unique<SplitRuntime>();
    runtime->exampleType = exampleType;
    runtime->splitName = splitNameFor(exampleType);
    runtime->sourceIndices = std::move(sourceIndices);
    runtime->randomized = randomized;
    runtime->seed = seed;
    runtime->batchesPerEpoch = batchesFor(runtime->numExamples(), batchSize);
    runtime->gatherStream = Stream(dataset->getPlacement());

    if (runtime->numExamples() != 0) {
        if (runtime->randomized) {
            runtime->randomizer =
                std::make_unique<FullPeriodRandom>(runtime->numExamples(), false);
            if (runtime->seed.has_value()) {
                runtime->randomizer->reseed(runtime->seed.value());
            }
        }
        for (uint64_t i = 0; i < batchQueueDepth; ++i) {
            runtime->availableBatches.push_back(allocateBatchStorage());
        }
    }

    auto [it, inserted] = splitRuntimes.emplace(exampleType, std::move(runtime));
    THOR_THROW_IF_FALSE(inserted);
    (void)it;
}

DeviceResidentNamedBatchSession::SplitRuntime::BatchStorage
DeviceResidentNamedBatchSession::allocateBatchStorage() const {
    SplitRuntime::BatchStorage storage;
    storage.rowIndicesHost = Tensor(
        TensorPlacement(TensorPlacement::MemDevices::CPU),
        TensorDescriptor(DataType::UINT64, {batchSize}));
    storage.rowIndicesDevice = Tensor(
        dataset->getPlacement(),
        TensorDescriptor(DataType::UINT64, {batchSize}));
    for (const BatchTensorSpec &spec : batchTensorSpecsFor(dataset->getLayout())) {
        storage.tensors.emplace(
            spec.name,
            Tensor(
                dataset->getPlacement(),
                TensorDescriptor(
                    spec.dataType,
                    batchDimensionsFor(spec.exampleDimensions, batchSize))));
    }
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const Thor::DatasetField &field = dataset->getSchema().getField(fieldId);
        const RaggedTensorDescriptor &descriptor = requirement.raggedTensorDescriptor.value();
        Tensor values(dataset->getPlacement(), descriptor.getValuesDescriptor());
        Tensor offsets(dataset->getPlacement(), descriptor.getOffsetsDescriptor());
        Tensor offsetsHost(
            TensorPlacement(TensorPlacement::MemDevices::CPU), descriptor.getOffsetsDescriptor());
        RowPartitionRuntime rowPartition(offsets, descriptor.getRowPartition());
        storage.raggedTensors.emplace(field.name, RaggedTensor(values, rowPartition));
        storage.raggedOffsetsHostStaging.emplace(field.name, std::move(offsetsHost));
    }
    return storage;
}

DeviceResidentNamedBatchSession::SplitRuntime &
DeviceResidentNamedBatchSession::runtimeFor(ExampleType exampleType) {
    const auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession does not contain requested split.");
    }
    return *found->second;
}

const DeviceResidentNamedBatchSession::SplitRuntime &
DeviceResidentNamedBatchSession::runtimeFor(ExampleType exampleType) const {
    const auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession does not contain requested split.");
    }
    return *found->second;
}

void DeviceResidentNamedBatchSession::fillRowIndexTensor(
    SplitRuntime &runtime,
    SplitRuntime::BatchStorage &storage,
    uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(runtime.numExamples() > 0);
    THOR_THROW_IF_FALSE(validExampleCount >= 1);
    THOR_THROW_IF_FALSE(validExampleCount <= batchSize);
    uint64_t *rowIndices = storage.rowIndicesHost.getMemPtr<uint64_t>();
    for (uint64_t slot = 0; slot < validExampleCount; ++slot) {
        uint64_t logicalPosition = 0;
        if (runtime.randomized) {
            THOR_THROW_IF_FALSE(runtime.randomizer != nullptr);
            logicalPosition = runtime.randomizer->getRandomNumber();
        } else {
            logicalPosition = runtime.nextLogicalPosition;
            runtime.nextLogicalPosition += 1;
            if (runtime.nextLogicalPosition == runtime.numExamples()) {
                runtime.nextLogicalPosition = 0;
            }
        }
        THOR_THROW_IF_FALSE(logicalPosition < runtime.numExamples());
        const uint64_t sourceRow = runtime.sourceIndices->at(logicalPosition);
        THOR_THROW_IF_FALSE(sourceRow < dataset->getNumExamples());
        rowIndices[slot] = sourceRow;
    }
}

Batch DeviceResidentNamedBatchSession::acquireBatch(
    ExampleType exampleType,
    uint64_t &batchNum) {
    if (cancelled.load(std::memory_order_acquire)) {
        throw std::runtime_error("DeviceResidentNamedBatchSession has been cancelled.");
    }
    SplitRuntime &runtime = runtimeFor(exampleType);
    std::unique_lock<std::mutex> lock(runtime.mutex);
    if (runtime.numExamples() == 0) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession cannot get a batch from an empty split.");
    }
    ThorImplementation::waitForNotification(runtime.notEmpty, lock, ThorImplementation::kNotificationSafetyRecheckInterval, [&] {
        return cancelled.load(std::memory_order_acquire) ||
               runtime.releaseFailure != nullptr ||
               !runtime.availableBatches.empty() ||
               !runtime.pendingBatches.empty();
    });
    if (cancelled.load(std::memory_order_acquire)) {
        throw std::runtime_error("DeviceResidentNamedBatchSession has been cancelled.");
    }
    if (runtime.releaseFailure != nullptr) {
        std::rethrow_exception(runtime.releaseFailure);
    }

    SplitRuntime::BatchStorage storage;
    if (!runtime.availableBatches.empty()) {
        storage = std::move(runtime.availableBatches.front());
        runtime.availableBatches.pop_front();
    } else {
        THOR_THROW_IF_FALSE(!runtime.pendingBatches.empty());
        SplitRuntime::PendingBatch pending = std::move(runtime.pendingBatches.front());
        runtime.pendingBatches.pop_front();
        lock.unlock();
        try {
            for (Event &event : pending.consumedEvents) {
                event.synchronize();
            }
        } catch (...) {
            // A device error: the storage may still be read, so it is kept but never reused, and every later acquire of
            // this split throws too rather than wait for a batch that will not come back.
            lock.lock();
            if (runtime.releaseFailure == nullptr)
                runtime.releaseFailure = std::current_exception();
            runtime.unreusableBatches.push_back(std::move(pending.storage));
            runtime.notEmpty.notify_all();
            throw;
        }
        lock.lock();
        storage = std::move(pending.storage);
    }

    if (cancelled.load(std::memory_order_acquire)) {
        runtime.availableBatches.push_front(std::move(storage));
        throw std::runtime_error("DeviceResidentNamedBatchSession has been cancelled.");
    }

    batchNum = runtime.nextBatchNum;
    const uint32_t validExampleCount =
        usesWrappedBatchTailForRuntime()
            ? ThorImplementation::fullBatchValidExampleCount(batchSize)
            : ThorImplementation::validExamplesForBatch(
                  batchNum,
                  runtime.numExamples(),
                  batchSize);
    runtime.nextBatchNum =
        (runtime.nextBatchNum + 1) % runtime.batchesPerEpoch;
    fillRowIndexTensor(runtime, storage, validExampleCount);

    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const Thor::DatasetField &field = dataset->getSchema().getField(fieldId);
        const RaggedBatchExtent extent = dataset->validateSnapshotRaggedBatchCapacity(
            field.name,
            storage.rowIndicesHost,
            validExampleCount,
            requirement.raggedTensorDescriptor->getMaxTotalValues(),
            requirement.raggedTensorDescriptor->getMaxValuesPerRowOrZero());
        RowPartitionRuntime& rowPartition =
            storage.raggedTensors.at(field.name).getRowPartitionRuntime();
        rowPartition.setHostOffsets(extent.hostOffsets);
        stageRaggedOffsets(
            extent.hostOffsets, storage.raggedOffsetsHostStaging.at(field.name));
    }

    storage.rowIndicesHost.uploadSection(
        storage.rowIndicesDevice,
        runtime.gatherStream,
        /*sourceOffset=*/0,
        /*destOffset=*/0,
        static_cast<uint64_t>(validExampleCount) * sizeof(uint64_t));
    for (auto &[fieldName, ragged] : storage.raggedTensors) {
        Tensor deviceOffsets = ragged.getOffsets();
        deviceOffsets.copyFromAsync(
            storage.raggedOffsetsHostStaging.at(fieldName), runtime.gatherStream);
    }

    for (const BatchTensorSpec &spec : batchTensorSpecsFor(dataset->getLayout())) {
        Tensor &destination = storage.tensors.at(spec.name);
        const Tensor &source = dataset->tensor(spec.name);
        launchDeviceResidentNamedGatherKernel(
            source,
            destination,
            storage.rowIndicesDevice,
            validExampleCount,
            runtime.gatherStream);
    }
    for (auto &[fieldName, ragged] : storage.raggedTensors) {
        dataset->enqueueSnapshotRaggedFieldMaterialization(
            fieldName,
            storage.rowIndicesDevice,
            validExampleCount,
            ragged,
            runtime.gatherStream);
    }
    // No host wait: the gathers' completion is the batch's producer-ready event, which every NetworkInput waits on
    // before it reads the batch (BatchSourceReference::waitUntilReady), and which the storage's reuse waits on with
    // the consumers' reads.
    runtime.gatherStream.putEvent(storage.gathered, /*enableTiming=*/false, /*expectingHostToWaitOnThisOne=*/true);
    const Event gathered = storage.gathered;
    runtime.batchesGathered += 1;

    auto sourceStorage =
        std::make_shared<SplitRuntime::BatchStorage>(std::move(storage));
    Batch batch;
    for (const auto &[name, tensor] : sourceStorage->tensors) {
        batch.insert(name, tensor);
    }
    for (const auto &[name, ragged] : sourceStorage->raggedTensors) {
        batch.insert(name, ragged);
    }
    if (validExampleCount < batchSize) {
        batch.setValidExampleCount(validExampleCount);
    }
    std::set<std::string> fieldNames;
    for (const auto &[name, tensor] : sourceStorage->tensors) {
        (void)tensor;
        fieldNames.insert(name);
    }
    for (const auto &[name, ragged] : sourceStorage->raggedTensors) {
        (void)ragged;
        fieldNames.insert(name);
    }

    std::shared_ptr<DeviceResidentNamedBatchSession> sharedSelf =
        std::dynamic_pointer_cast<DeviceResidentNamedBatchSession>(shared_from_this());
    THOR_THROW_IF_FALSE(sharedSelf != nullptr);
    std::weak_ptr<DeviceResidentNamedBatchSession> weakSelf = sharedSelf;
    Thor::BatchSourceOwner sourceOwner(
        [weakSelf, exampleType, sourceStorage](std::vector<Event> consumedEvents) mutable {
            if (std::shared_ptr<DeviceResidentNamedBatchSession> session = weakSelf.lock()) {
                session->releaseBatchTensorSet(
                    exampleType,
                    std::move(sourceStorage),
                    std::move(consumedEvents));
                return;
            }
            Event::synchronizeEachNoThrow(consumedEvents);
        },
        gathered);
    addBatchSourceResource(batch, std::move(fieldNames), std::move(sourceOwner));
    validateReturnedBatch(batch);
    return batch;
}

void DeviceResidentNamedBatchSession::validateReturnedBatch(const Batch &batch) const {
    const std::vector<BatchTensorSpec> specs = batchTensorSpecsFor(dataset->getLayout());
    uint64_t expectedFields = specs.size();
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        (void)fieldId;
        if (requirement.raggedTensorDescriptor.has_value()) expectedFields += 1;
    }
    if (batch.size() != expectedFields) {
        throw std::runtime_error(
            "DeviceResidentNamedBatchSession returned batch has wrong field count.");
    }
    for (const BatchTensorSpec &spec : specs) {
        if (!batch.contains(spec.name) || !batch.isTensor(spec.name)) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned batch is missing tensor '" +
                spec.name + "'.");
        }
        const Tensor &tensor = batch.getTensor(spec.name);
        if (!tensor.isInitialized()) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned batch contains uninitialized tensor '" +
                spec.name + "'.");
        }
        if (tensor.getPlacement() != dataset->getPlacement()) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned batch tensor '" +
                spec.name + "' is not on the resident dataset placement.");
        }
        const TensorDescriptor expected(
            spec.dataType,
            batchDimensionsFor(spec.exampleDimensions, batchSize));
        if (tensor.getDescriptor() != expected) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned batch tensor '" +
                spec.name + "' has the wrong descriptor.");
        }
    }
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const Thor::DatasetField &field = dataset->getSchema().getField(fieldId);
        if (!batch.contains(field.name) || !batch.isRaggedTensor(field.name)) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned batch is missing ragged tensor '" +
                field.name + "'.");
        }
        const RaggedTensor &ragged = batch.getRaggedTensor(field.name);
        if (!ragged.isInitialized() || ragged.getPlacement() != dataset->getPlacement() ||
            ragged.getDescriptor() != requirement.raggedTensorDescriptor.value()) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned ragged tensor '" +
                field.name + "' has the wrong placement or descriptor.");
        }
    }
}

void DeviceResidentNamedBatchSession::releaseBatchTensorSet(
    ExampleType exampleType,
    std::shared_ptr<SplitRuntime::BatchStorage> storage,
    std::vector<Event> consumedEvents) noexcept {
    if (storage == nullptr) {
        return;
    }
    auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        Event::synchronizeEachNoThrow(consumedEvents);
        return;
    }

    SplitRuntime &runtime = *found->second;
    if (cancelled.load(std::memory_order_acquire)) {
        Event::synchronizeEachNoThrow(consumedEvents);
        return;
    }

    // Every batch carries its gather's producer-ready event, so the events are never empty. Events already
    // complete (the usual case by the time a batch's sources are released) need no wait at the next lease: the storage
    // is available at once. A device error is not a pending batch: it is recorded for the next lease to throw, since
    // this callback cannot.
    bool allComplete = true;
    std::exception_ptr queryFailure;
    try {
        for (Event &event : consumedEvents) {
            if (!event.query()) {
                allComplete = false;
                break;
            }
        }
    } catch (const std::exception &e) {
        queryFailure = std::make_exception_ptr(std::runtime_error(
            "DeviceResidentNamedBatchSession: a returned batch's source-consumed event reported a device error, so its "
            "storage is not reused: " + std::string(e.what())));
    } catch (...) {
        queryFailure = std::current_exception();
    }

    std::exception_ptr requeueFailure;
    try {
        std::lock_guard<std::mutex> guard(runtime.mutex);
#ifdef THOR_DEBUG
        if (ThorImplementation::detail::takeInjectedBatchRequeueFailureForTests()) throw std::bad_alloc();
#endif
        if (queryFailure != nullptr) {
            if (runtime.releaseFailure == nullptr)
                runtime.releaseFailure = queryFailure;
            runtime.unreusableBatches.push_back(*storage);
            runtime.batchesReturned += 1;
            runtime.notEmpty.notify_all();
            return;
        }
        if (consumedEvents.empty() || allComplete) {
            runtime.availableBatches.push_back(*storage);
        } else {
            runtime.pendingBatches.push_back(
                SplitRuntime::PendingBatch{
                    *storage,
                    consumedEvents});
        }
        runtime.batchesReturned += 1;
        runtime.notEmpty.notify_one();
        return;
    } catch (...) {
        requeueFailure = std::current_exception();
    }

    // Requeuing the storage failed (the queues allocate). Keep it alive until its asynchronous D2D reads complete, then
    // fail the split: without that the pool stays a batch short for good, and an acquire could wait forever for it.
    Event::synchronizeEachNoThrow(consumedEvents);
    std::lock_guard<std::mutex> guard(runtime.mutex);
    if (runtime.releaseFailure == nullptr)
        runtime.releaseFailure = requeueFailure;
    runtime.batchesReturned += 1;
    runtime.notEmpty.notify_all();
}

void DeviceResidentNamedBatchSession::setBatchTailModeForRuntimeImpl(
    ThorImplementation::BatchTailMode mode) {
    (void)mode;
    for (const auto &[exampleType, runtime] : splitRuntimes) {
        (void)exampleType;
        THOR_THROW_IF_FALSE(runtime != nullptr);
        std::lock_guard<std::mutex> lock(runtime->mutex);
        THOR_THROW_IF_FALSE(runtime->nextBatchNum == 0);
        THOR_THROW_IF_FALSE(runtime->batchesGathered == 0);
        THOR_THROW_IF_FALSE(runtime->batchesReturned == 0);
    }
}

void DeviceResidentNamedBatchSession::recycleBatch(
    ExampleType exampleType,
    Batch &&batch) {
    if (batch.ownsSourceResourceLifecycle()) {
        THOR_THROW_IF_FALSE(batch.allFieldsHaveSourceReferences());
        validateReturnedBatch(batch);
        // Clearing seals an owner that a manual caller did not release after
        // submission. Batch copies do not own this lifecycle and therefore
        // continue through the ordinary exact validation/recycle path below.
        batch.clear();
        return;
    }

    if (cancelled.load(std::memory_order_acquire)) {
        return;
    }
    SplitRuntime &runtime = runtimeFor(exampleType);
    validateReturnedBatch(batch);
    SplitRuntime::BatchStorage storage;
    for (const BatchTensorSpec &spec : batchTensorSpecsFor(dataset->getLayout())) {
        storage.tensors.emplace(spec.name, batch.getTensor(spec.name));
    }
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const std::string &name = dataset->getSchema().getField(fieldId).name;
        storage.raggedTensors.emplace(name, batch.getRaggedTensor(name));
    }
    {
        std::lock_guard<std::mutex> guard(runtime.mutex);
        runtime.availableBatches.push_back(std::move(storage));
        runtime.batchesReturned += 1;
    }
    runtime.notEmpty.notify_one();
}

uint64_t DeviceResidentNamedBatchSession::getNumBatchesPerEpoch(
    ExampleType exampleType) {
    return runtimeFor(exampleType).batchesPerEpoch;
}

uint64_t DeviceResidentNamedBatchSession::getNumExamples(
    ExampleType exampleType) {
    return runtimeFor(exampleType).numExamples();
}

uint64_t DeviceResidentNamedBatchSession::getNextBatchNum(
    ExampleType exampleType) {
    SplitRuntime &runtime = runtimeFor(exampleType);
    std::lock_guard<std::mutex> guard(runtime.mutex);
    return runtime.numExamples() == 0 ? 0 : runtime.nextBatchNum;
}

std::optional<TensorPlacement>
DeviceResidentNamedBatchSession::getBatchTensorPlacement(
    const std::string &tensorName) const {
    if (dataset->hasTensor(tensorName) || dataset->hasSnapshotRaggedField(tensorName)) {
        return dataset->getPlacement();
    }
    return std::nullopt;
}

std::vector<Event> DeviceResidentNamedBatchSession::getSynchronizeEvents() const {
    std::vector<Event> events;
    events.reserve(splitRuntimes.size());
    for (const auto &entry : splitRuntimes) {
        if (entry.second == nullptr || entry.second->numExamples() == 0) {
            continue;
        }
        std::lock_guard<std::mutex> guard(entry.second->mutex);
        events.push_back(entry.second->gatherStream.putEvent(false, true));
        for (const SplitRuntime::PendingBatch &pending :
             entry.second->pendingBatches) {
            events.insert(
                events.end(),
                pending.consumedEvents.begin(),
                pending.consumedEvents.end());
        }
    }
    return events;
}

DeviceResidentNamedBatchSessionStats
DeviceResidentNamedBatchSession::getStatsSnapshot(ExampleType exampleType) const {
    const SplitRuntime &runtime = runtimeFor(exampleType);
    std::lock_guard<std::mutex> guard(runtime.mutex);
    DeviceResidentNamedBatchSessionStats stats;
    stats.splitName = runtime.splitName;
    stats.residentExamples = dataset->getNumExamples();
    stats.residentBytes = dataset->totalBytes();
    stats.batchesGathered = runtime.batchesGathered;
    stats.batchesReturned = runtime.batchesReturned;
    stats.currentAvailableBatches = runtime.availableBatches.size();
    stats.batchQueueDepth = batchQueueDepth;
    return stats;
}

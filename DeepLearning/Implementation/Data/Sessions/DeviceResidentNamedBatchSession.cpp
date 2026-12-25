#include "DeepLearning/Implementation/Data/Sessions/DeviceResidentNamedBatchSession.h"
#include "DeepLearning/Implementation/Data/BatchCardinality.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Data/Residency/DeviceResidentNamedGatherKernel.h"
#include "DeepLearning/Implementation/Data/Sessions/ResidentRaggedFieldMaterializer.h"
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
using ThorImplementation::RaggedTensorDescriptor;
using ThorImplementation::Tensor;
using ThorImplementation::TensorDescriptor;
using ThorImplementation::TensorPlacement;

struct DeviceResidentBatchSelection {
    // The batch's rows, staged and on the device. Each selection has its own, so the host can stage the next batch's
    // while this batch's upload and gathers are still queued.
    Tensor rowIndicesHost;
    Tensor rowIndicesDevice;
    uint32_t validExampleCount = 0;
    // By ragged field: the device representation of the batch's row partition, which the field's gather reads.
    std::map<std::string, Tensor> raggedOffsetsHost;
    std::map<std::string, Tensor> raggedOffsetsDevice;
    // Recorded after the uploads: every gather waits on it. The selection is reused only after it and after every gather.
    Event ready;
};

namespace {

// Gathers one dense field's rows of one batch from the resident dataset into the tensor it is given.
class ResidentDenseFieldMaterializer final : public Thor::DeviceBatchMaterializer {
   public:
    ResidentDenseFieldMaterializer(std::shared_ptr<const DeviceResidentNamedDataset> dataset,
                                   std::string fieldName,
                                   std::shared_ptr<const DeviceResidentBatchSelection> selection,
                                   TensorDescriptor outputDescriptor)
        : dataset(std::move(dataset)),
          fieldName(std::move(fieldName)),
          selection(std::move(selection)),
          outputDescriptor(std::move(outputDescriptor)) {
        THOR_THROW_IF_FALSE(this->dataset != nullptr);
        THOR_THROW_IF_FALSE(this->dataset->hasTensor(this->fieldName));
        THOR_THROW_IF_FALSE(this->selection != nullptr);
    }

    TensorDescriptor getOutputDescriptor() const override { return outputDescriptor; }
    TensorPlacement getOutputPlacement() const override { return dataset->getPlacement(); }

    void enqueueMaterialization(Tensor &destination, Stream &destinationStream) const override {
        THOR_THROW_IF_FALSE(destination.isInitialized());
        THOR_THROW_IF_FALSE(destination.getDescriptor() == outputDescriptor);
        THOR_THROW_IF_FALSE(destination.getPlacement() == dataset->getPlacement());
        THOR_THROW_IF_FALSE(selection->ready.isInitialized());
        destinationStream.waitEvent(selection->ready);
        launchDeviceResidentNamedGatherKernel(dataset->tensor(fieldName),
                                              destination,
                                              selection->rowIndicesDevice,
                                              selection->validExampleCount,
                                              destinationStream);
    }

   private:
    std::shared_ptr<const DeviceResidentNamedDataset> dataset;
    std::string fieldName;
    std::shared_ptr<const DeviceResidentBatchSelection> selection;
    TensorDescriptor outputDescriptor;
};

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
    // Pending selections may still be read by the network inputs' gathers. Keep
    // them alive until every source-consumed event has completed.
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
    runtime->selectionUploadStream = Stream(dataset->getPlacement());

    if (runtime->numExamples() != 0) {
        if (runtime->randomized) {
            runtime->randomizer =
                std::make_unique<FullPeriodRandom>(runtime->numExamples(), false);
            if (runtime->seed.has_value()) {
                runtime->randomizer->reseed(runtime->seed.value());
            }
        }
        for (uint64_t i = 0; i < batchQueueDepth; ++i) {
            runtime->availableBatches.push_back(allocateSelection());
        }
    }

    auto [it, inserted] = splitRuntimes.emplace(exampleType, std::move(runtime));
    THOR_THROW_IF_FALSE(inserted);
    (void)it;
}

std::shared_ptr<DeviceResidentBatchSelection>
DeviceResidentNamedBatchSession::allocateSelection() const {
    auto selection = std::make_shared<DeviceResidentBatchSelection>();
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    const TensorDescriptor rowIndices(DataType::UINT64, {batchSize});
    selection->rowIndicesHost = Tensor(cpuPlacement, rowIndices);
    selection->rowIndicesDevice = Tensor(dataset->getPlacement(), rowIndices);
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const std::string &name = dataset->getSchema().getField(fieldId).name;
        const TensorDescriptor offsets = requirement.raggedTensorDescriptor->getOffsetsDescriptor();
        selection->raggedOffsetsHost.emplace(name, Tensor(cpuPlacement, offsets));
        selection->raggedOffsetsDevice.emplace(name, Tensor(dataset->getPlacement(), offsets));
    }
    return selection;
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
    DeviceResidentBatchSelection &selection,
    uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(runtime.numExamples() > 0);
    THOR_THROW_IF_FALSE(validExampleCount >= 1);
    THOR_THROW_IF_FALSE(validExampleCount <= batchSize);
    selection.validExampleCount = validExampleCount;
    uint64_t *rowIndices = selection.rowIndicesHost.getMemPtr<uint64_t>();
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

    std::shared_ptr<DeviceResidentBatchSelection> selection;
    if (!runtime.availableBatches.empty()) {
        selection = std::move(runtime.availableBatches.front());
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
            // A device error: the selection may still be read, so it is kept but never reused, and every later acquire of
            // this split throws too rather than wait for a batch that will not come back.
            lock.lock();
            if (runtime.releaseFailure == nullptr)
                runtime.releaseFailure = std::current_exception();
            runtime.unreusableBatches.push_back(std::move(pending.selection));
            runtime.notEmpty.notify_all();
            throw;
        }
        lock.lock();
        selection = std::move(pending.selection);
    }

    if (cancelled.load(std::memory_order_acquire)) {
        runtime.availableBatches.push_front(std::move(selection));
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
    // The batch's authoritative row partition of each ragged field; the device copy is what the field's gather reads.
    std::map<std::string, std::vector<uint64_t>> raggedHostOffsets;
    try {
        fillRowIndexTensor(runtime, *selection, validExampleCount);
        for (const auto &[fieldId, requirement] : fieldRequirements) {
            if (!requirement.raggedTensorDescriptor.has_value()) continue;
            const std::string &name = dataset->getSchema().getField(fieldId).name;
            RaggedBatchExtent extent = dataset->validateSnapshotRaggedBatchCapacity(
                name,
                selection->rowIndicesHost,
                validExampleCount,
                requirement.raggedTensorDescriptor->getMaxTotalValues(),
                requirement.raggedTensorDescriptor->getMaxValuesPerRowOrZero());
            stageRaggedOffsets(extent.hostOffsets, selection->raggedOffsetsHost.at(name));
            raggedHostOffsets.emplace(name, std::move(extent.hostOffsets));
        }
    } catch (...) {
        // Only host staging has touched the selection: it goes back, so a later lease does not wait for it forever.
        runtime.availableBatches.push_front(std::move(selection));
        throw;
    }

    selection->rowIndicesHost.uploadSection(
        selection->rowIndicesDevice,
        runtime.selectionUploadStream,
        /*sourceOffset=*/0,
        /*destOffset=*/0,
        static_cast<uint64_t>(validExampleCount) * sizeof(uint64_t));
    for (auto &[name, offsets] : selection->raggedOffsetsDevice)
        offsets.copyFromAsync(selection->raggedOffsetsHost.at(name), runtime.selectionUploadStream);
    // No host wait: each field's gather waits on this event on the stream of the NetworkInput it writes, and the
    // selection's reuse waits on it with the gathers.
    runtime.selectionUploadStream.putEvent(selection->ready, /*enableTiming=*/false, /*expectingHostToWaitOnThisOne=*/true);
    const Event ready = selection->ready;
    runtime.batchesLeased += 1;

    Batch batch;
    std::set<std::string> fieldNames;
    for (const BatchTensorSpec &spec : batchTensorSpecsFor(dataset->getLayout())) {
        batch.insert(
            spec.name,
            Thor::DeviceBatchReference(
                std::make_shared<ResidentDenseFieldMaterializer>(
                    dataset.getShared(),
                    spec.name,
                    selection,
                    TensorDescriptor(spec.dataType, batchDimensionsFor(spec.exampleDimensions, batchSize))),
                ThorImplementation::fullBatchValidExampleCount(batchSize)));
        fieldNames.insert(spec.name);
    }
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const std::string &name = dataset->getSchema().getField(fieldId).name;
        const RaggedTensorDescriptor &descriptor = requirement.raggedTensorDescriptor.value();
        batch.insert(
            name,
            Thor::DeviceBatchReference(
                std::make_shared<ResidentRaggedFieldMaterializer>(
                    dataset.getShared(),
                    name,
                    descriptor.getValuesDescriptor(),
                    selection->rowIndicesDevice,
                    selection->raggedOffsetsDevice.at(name),
                    validExampleCount,
                    ready),
                descriptor,
                std::move(raggedHostOffsets.at(name))));
        fieldNames.insert(name);
    }
    if (validExampleCount < batchSize) {
        batch.setValidExampleCount(validExampleCount);
    }

    std::shared_ptr<DeviceResidentNamedBatchSession> sharedSelf =
        std::dynamic_pointer_cast<DeviceResidentNamedBatchSession>(shared_from_this());
    THOR_THROW_IF_FALSE(sharedSelf != nullptr);
    std::weak_ptr<DeviceResidentNamedBatchSession> weakSelf = sharedSelf;
    Thor::BatchSourceOwner sourceOwner(
        [weakSelf, exampleType, selection, ready](std::vector<Event> consumedEvents) mutable {
            if (consumedEvents.empty()) consumedEvents.push_back(ready);
            if (std::shared_ptr<DeviceResidentNamedBatchSession> session = weakSelf.lock()) {
                session->releaseSelection(
                    exampleType,
                    std::move(selection),
                    std::move(consumedEvents));
                return;
            }
            Event::synchronizeEachNoThrow(consumedEvents);
        });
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
        const TensorDescriptor expected(
            spec.dataType,
            batchDimensionsFor(spec.exampleDimensions, batchSize));
        if (!batch.contains(spec.name) || !batch.isDeviceBatchReference(spec.name)) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned batch is missing field '" +
                spec.name + "'.");
        }
        const Thor::DeviceBatchReference &reference = batch.getDeviceBatchReference(spec.name);
        if (!reference.isInitialized() || reference.isRagged() ||
            reference.getBatchCapacity() != batchSize ||
            reference.getOutputPlacement() != dataset->getPlacement() ||
            reference.getOutputDescriptor() != expected) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned field '" + spec.name +
                "' has the wrong reference metadata.");
        }
    }
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const Thor::DatasetField &field = dataset->getSchema().getField(fieldId);
        if (!batch.contains(field.name) || !batch.isDeviceBatchReference(field.name)) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned batch is missing ragged field '" +
                field.name + "'.");
        }
        const Thor::DeviceBatchReference &reference = batch.getDeviceBatchReference(field.name);
        if (!reference.isInitialized() || !reference.isRagged() ||
            reference.getOutputPlacement() != dataset->getPlacement() ||
            reference.getRaggedDescriptor() != requirement.raggedTensorDescriptor.value()) {
            throw std::runtime_error(
                "DeviceResidentNamedBatchSession returned ragged field '" +
                field.name + "' has the wrong placement or descriptor.");
        }
    }
}

void DeviceResidentNamedBatchSession::releaseSelection(
    ExampleType exampleType,
    std::shared_ptr<DeviceResidentBatchSelection> selection,
    std::vector<Event> consumedEvents) noexcept {
    if (selection == nullptr) {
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

    // The events are never empty: a batch no NetworkInput gathered comes back with its upload's event. Events already
    // complete need no wait at the next lease: the selection is available at once. A device error is not a
    // pending batch: it is recorded for the next lease to throw, since this callback cannot.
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
            "selection is not reused: " + std::string(e.what())));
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
            runtime.unreusableBatches.push_back(selection);
            runtime.batchesReturned += 1;
            runtime.notEmpty.notify_all();
            return;
        }
        if (consumedEvents.empty() || allComplete) {
            runtime.availableBatches.push_back(selection);
        } else {
            runtime.pendingBatches.push_back(
                SplitRuntime::PendingBatch{
                    selection,
                    consumedEvents});
        }
        runtime.batchesReturned += 1;
        runtime.notEmpty.notify_one();
        return;
    } catch (...) {
        requeueFailure = std::current_exception();
    }

    // Requeuing the selection failed (the queues allocate). Keep it alive until the gathers that read it complete, then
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
        THOR_THROW_IF_FALSE(runtime->batchesLeased == 0);
        THOR_THROW_IF_FALSE(runtime->batchesReturned == 0);
    }
}

void DeviceResidentNamedBatchSession::recycleBatch(
    ExampleType exampleType,
    Batch &&batch) {
    (void)exampleType;
    if (!cancelled.load(std::memory_order_acquire)) validateReturnedBatch(batch);
    // Clearing releases the batch's source owner, which returns the selection (releaseSelection), unless it already was.
    batch.clear();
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

Thor::BatchFieldSourceDescription
DeviceResidentNamedBatchSession::getBatchFieldSourceDescription(
    const std::string &fieldName) const {
    if (dataset->hasTensor(fieldName) || dataset->hasSnapshotRaggedField(fieldName)) {
        return Thor::BatchFieldSourceDescription::deviceReference(dataset->getPlacement());
    }
    return Thor::BatchFieldSourceDescription::materialized();
}

std::vector<Event> DeviceResidentNamedBatchSession::getSynchronizeEvents() const {
    std::vector<Event> events;
    events.reserve(splitRuntimes.size());
    for (const auto &entry : splitRuntimes) {
        if (entry.second == nullptr || entry.second->numExamples() == 0) {
            continue;
        }
        std::lock_guard<std::mutex> guard(entry.second->mutex);
        events.push_back(entry.second->selectionUploadStream.putEvent(false, true));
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
    stats.batchesLeased = runtime.batchesLeased;
    stats.batchesReturned = runtime.batchesReturned;
    stats.currentAvailableBatches = runtime.availableBatches.size();
    stats.batchQueueDepth = batchQueueDepth;
    return stats;
}

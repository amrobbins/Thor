#include "DeepLearning/Implementation/Data/Sessions/DeviceResidentFileNamedBatchSession.h"
#include "DeepLearning/Implementation/Data/BatchCardinality.h"

#include "DeepLearning/Implementation/Tensor/TensorSpan.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/SynchronizationDiagnostics.h"
#include "Utilities/Common/NotifiedWait.h"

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
using ThorImplementation::TensorSpan;

struct DeviceResidentFileSelectionState {
    uint64_t slotIndex = 0;
    uint32_t validExampleCount = 0;

    // Batch-varying compact selection metadata is one UINT64 allocation per side
    // and therefore one H2D transfer per selected batch. The row indices and each
    // window plan are spans (element offset + count) of these allocations, not
    // views. rowIndices spans the batchSize capacity, but only its first
    // validExampleCount entries are live; the rest of that range may be occupied
    // by packed plan records. Every span starts on an 8-byte boundary.
    Tensor selectionMetadataHost;
    Tensor selectionMetadataDevice;
    uint64_t selectionMetadataUploadBytes = 0;
    TensorSpan rowIndicesHost;
    TensorSpan rowIndicesDevice;
    std::vector<std::string> windowPlanNames;
    std::map<std::string, TensorSpan> windowPlansHost;
    std::map<std::string, TensorSpan> windowPlansDevice;
    Event rowsReadyEvent;
};

struct DeviceResidentFileSelectionSlot {
    std::shared_ptr<DeviceResidentFileSelectionState> state;
};

struct DeviceResidentFileDirectSlot {
    uint64_t slotIndex = 0;
    std::map<std::string, Tensor> directTensors;
};

struct DeviceResidentFileRaggedSlot {
    uint64_t slotIndex = 0;
    std::map<std::string, RaggedTensor> raggedTensors;
    std::map<std::string, Tensor> offsetsHostStaging;
    Event valuesReadyEvent;
};

struct DeviceResidentFilePendingSelection {
    std::shared_ptr<DeviceResidentFileSelectionSlot> slot;
    std::vector<Event> consumedEvents;
};

struct DeviceResidentFilePendingDirect {
    std::shared_ptr<DeviceResidentFileDirectSlot> slot;
    std::vector<Event> consumedEvents;
};

struct DeviceResidentFilePendingRagged {
    std::shared_ptr<DeviceResidentFileRaggedSlot> slot;
    std::vector<Event> consumedEvents;
};

namespace {

struct BatchFieldSpec {
    std::string name;
    DataType dataType = DataType::FP32;
    std::vector<uint64_t> exampleDimensions;
    bool windowed = false;
};

class CompactResidentFieldMaterializer final : public Thor::DeviceBatchMaterializer {
   public:
    CompactResidentFieldMaterializer(
        std::shared_ptr<const DeviceResidentNamedDataset> dataset,
        std::string fieldName,
        std::shared_ptr<const DeviceResidentFileSelectionState> selection,
        TensorDescriptor outputDescriptor,
        std::shared_ptr<const Thor::DeviceWindowL2CacheLease> l2CacheLease)
        : dataset(std::move(dataset)),
          fieldName(std::move(fieldName)),
          selection(std::move(selection)),
          outputDescriptor(std::move(outputDescriptor)),
          l2CacheLease(std::move(l2CacheLease)) {
        THOR_THROW_IF_FALSE(this->dataset != nullptr);
        THOR_THROW_IF_FALSE(this->dataset->hasCompactField(this->fieldName));
        THOR_THROW_IF_FALSE(!this->dataset->hasCompactRaggedField(this->fieldName));
        THOR_THROW_IF_FALSE(this->selection != nullptr);
        THOR_THROW_IF_FALSE(this->selection->rowIndicesDevice.isInitialized());
        windowPlanName = this->dataset->compactWindowPlanNameForField(this->fieldName);
        if (windowPlanName.has_value()) {
            THOR_THROW_IF_FALSE(
                this->selection->windowPlansDevice.find(windowPlanName.value()) !=
                this->selection->windowPlansDevice.end());
        }
    }

    TensorDescriptor getOutputDescriptor() const override { return outputDescriptor; }
    TensorPlacement getOutputPlacement() const override { return dataset->getPlacement(); }

    std::optional<Thor::DeviceBatchAccessPolicy> getAccessPolicy() const override {
        if (l2CacheLease == nullptr) return std::nullopt;
        const Thor::DeviceWindowL2CacheLeaseSnapshot snapshot = l2CacheLease->snapshot();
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

    void enqueueMaterialization(
        Tensor &destination,
        Stream &destinationStream) const override {
        THOR_THROW_IF_FALSE(destination.isInitialized());
        THOR_THROW_IF_FALSE(destination.getDescriptor() == outputDescriptor);
        THOR_THROW_IF_FALSE(destination.getPlacement() == dataset->getPlacement());
        THOR_THROW_IF_FALSE(selection->rowsReadyEvent.isInitialized());
        destinationStream.waitEvent(selection->rowsReadyEvent);
        TensorSpan noWindowPlan;
        const TensorSpan *windowPlan = &noWindowPlan;
        if (windowPlanName.has_value()) {
            windowPlan = &selection->windowPlansDevice.at(windowPlanName.value());
        }
        dataset->enqueueCompactFieldMaterialization(
            fieldName,
            selection->rowIndicesDevice,
            *windowPlan,
            selection->validExampleCount,
            destination,
            destinationStream);
    }

   private:
    std::shared_ptr<const DeviceResidentNamedDataset> dataset;
    std::string fieldName;
    std::shared_ptr<const DeviceResidentFileSelectionState> selection;
    TensorDescriptor outputDescriptor;
    std::shared_ptr<const Thor::DeviceWindowL2CacheLease> l2CacheLease;
    std::optional<std::string> windowPlanName;
};

uint64_t batchesFor(uint64_t numExamples, uint64_t batchSize) {
    THOR_THROW_IF_FALSE(batchSize > 0);
    return (numExamples / batchSize) + ((numExamples % batchSize) == 0 ? 0 : 1);
}

const char *splitNameFor(ExampleType exampleType) {
    if (exampleType == ExampleType::TRAIN) return "train";
    if (exampleType == ExampleType::VALIDATE) return "validate";
    if (exampleType == ExampleType::TEST) return "test";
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

std::vector<BatchFieldSpec> batchFieldSpecsFor(const DatasetLayout &layout) {
    std::vector<BatchFieldSpec> specs;
    specs.reserve(layout.tensors().size() + layout.windowedTensors().size() * 2);
    for (const DatasetLayout::TensorSpec &spec : layout.tensors()) {
        specs.push_back(BatchFieldSpec{spec.name, spec.dataType, spec.dimensions, false});
    }
    for (const DatasetLayout::WindowedTensorSpec &spec : layout.windowedTensors()) {
        specs.push_back(BatchFieldSpec{spec.name, spec.dataType, spec.dimensions, true});
        if (spec.maskName.has_value()) {
            specs.push_back(BatchFieldSpec{
                spec.maskName.value(), DataType::UINT8,
                std::vector<uint64_t>{spec.windowLength()}, true});
        }
    }
    return specs;
}

std::optional<BatchFieldSpec> findBatchFieldSpec(
    const DatasetLayout &layout,
    const std::string &name) {
    for (const BatchFieldSpec &spec : batchFieldSpecsFor(layout)) {
        if (spec.name == name) return spec;
    }
    return std::nullopt;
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

DeviceResidentFileNamedBatchSession::DeviceResidentFileNamedBatchSession(
    Thor::DatasetMaterializationDescription datasetDescription,
    Thor::DeviceDatasetSessionDescription sessionDescription,
    Thor::DeviceDatasetLease residentDataset,
    uint64_t batchQueueDepth,
    uint64_t readerQueueDepth,
    std::string datasetName)
    : Thor::BatchSession(std::move(datasetName)),
      datasetDescription(std::move(datasetDescription)),
      sessionDescription(std::move(sessionDescription)),
      residentDataset(std::move(residentDataset)),
      batchQueueDepth(batchQueueDepth),
      readerQueueDepth(readerQueueDepth) {
    if (!this->residentDataset) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession requires a device dataset.");
    }
    if (!this->datasetDescription.layout.hasWindowedTensors() &&
        !this->datasetDescription.layout.hasRaggedTensors()) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession requires at least one windowed or ragged tensor.");
    }
    if (!this->residentDataset->usesCompactFileStorage()) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession requires compact file device storage.");
    }
    if (batchQueueDepth == 0) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession batch_queue_depth must be >= 1.");
    }
    if (this->residentDataset->getDatasetId() != this->datasetDescription.datasetId ||
        this->residentDataset->getNumExamples() != this->datasetDescription.numExamples) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession resident dataset does not match source dataset description.");
    }
    const Thor::DatasetSplitManifest &splits = this->sessionDescription.getSplits();
    if (splits.getDatasetId() != this->datasetDescription.datasetId ||
        splits.getNumExamples() != this->datasetDescription.numExamples) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession split manifest does not match source dataset.");
    }

    this->batchSize = this->sessionDescription.getBatching().getBatchSize();
    fieldRequirements = this->sessionDescription.getFieldRequirements();
    if (fieldRequirements.empty()) {
        for (const Thor::DatasetField &field : this->datasetDescription.schema.getFields()) {
            if (field.kind == Thor::DatasetFieldKind::RAGGED) {
                throw std::runtime_error(
                    "DeviceResidentFileNamedBatchSession requires an explicit materialization descriptor for ragged field '" +
                    field.name + "'.");
            }
            fieldRequirements.emplace(
                field.id, Thor::DatasetFieldMaterializationRequirement::dense(field.id));
        }
    }
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (fieldId != requirement.fieldId) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession field requirement key/id mismatch.");
        }
        const Thor::DatasetField &field = this->datasetDescription.schema.getField(fieldId);
        if (field.kind == Thor::DatasetFieldKind::RAGGED) {
            if (!requirement.raggedTensorDescriptor.has_value()) {
                throw std::runtime_error(
                    "DeviceResidentFileNamedBatchSession ragged field '" + field.name +
                    "' requires a materialization descriptor.");
            }
            const RaggedTensorDescriptor &descriptor =
                requirement.raggedTensorDescriptor.value();
            if (descriptor.getValuesDataType() != field.dataType ||
                descriptor.getTrailingDimensions() != field.dimensions ||
                descriptor.getBatchSize() != this->batchSize) {
                throw std::runtime_error(
                    "DeviceResidentFileNamedBatchSession ragged materialization contract does not match field '" +
                    field.name + "'.");
            }
            if (!this->residentDataset->hasCompactRaggedField(field.name)) {
                throw std::runtime_error(
                    "DeviceResidentFileNamedBatchSession compact resident dataset is missing ragged field '" +
                    field.name + "'.");
            }
            raggedFieldNames.insert(field.name);
        } else if (requirement.raggedTensorDescriptor.has_value()) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession non-ragged field '" + field.name +
                "' cannot carry a RaggedTensor materialization descriptor.");
        }
    }

    uint64_t residentDirectFieldCount = 0;
    for (const BatchFieldSpec &spec : batchFieldSpecsFor(this->datasetDescription.layout)) {
        if (this->residentDataset->hasCompactField(spec.name)) {
            residentReferenceFieldNames.insert(spec.name);
            if (!spec.windowed) residentDirectFieldCount += 1;
        } else if (spec.windowed) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession compact resident dataset is missing window field '" +
                spec.name + "'.");
        } else {
            directFieldNames.insert(spec.name);
        }
    }
    if (residentDirectFieldCount != 0 && !directFieldNames.empty()) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession requires direct fields to be either all compact-resident or all CPU-backed.");
    }
    if (!directFieldNames.empty()) {
        if (readerQueueDepth == 0) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession reader_queue_depth must be >= 1 when CPU direct fields are used.");
        }
        this->reader = IndexedDatasetReader::openDataset(
            this->datasetDescription.datasetPath,
            this->datasetDescription.layout);
        if (this->reader->getNumExamples() != this->datasetDescription.numExamples) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession source dataset row count changed.");
        }
    }

    initializeWindowL2CacheLeases();

    initializeSplit(ExampleType::TRAIN, splits.getSharedTrain(),
                    this->sessionDescription.getBatching().getRandomizeTrain(),
                    this->sessionDescription.getBatching().getRandomSeed());
    initializeSplit(ExampleType::VALIDATE, splits.getSharedValidate(), false, std::nullopt);
    initializeSplit(ExampleType::TEST, splits.getSharedTest(), false, std::nullopt);
}

DeviceResidentFileNamedBatchSession::~DeviceResidentFileNamedBatchSession() {
    cancel();
    for (auto &entry : splitRuntimes) {
        if (entry.second == nullptr) continue;
        std::lock_guard<std::mutex> guard(entry.second->mutex);
        for (DeviceResidentFilePendingSelection &pending : entry.second->pendingSelections) {
            Event::synchronizeEachNoThrow(pending.consumedEvents);
        }
        for (DeviceResidentFilePendingDirect &pending : entry.second->pendingDirectSlots) {
            Event::synchronizeEachNoThrow(pending.consumedEvents);
        }
        for (DeviceResidentFilePendingRagged &pending : entry.second->pendingRaggedSlots) {
            Event::synchronizeEachNoThrow(pending.consumedEvents);
        }
    }
}

void DeviceResidentFileNamedBatchSession::cancel() {
    if (cancelled.exchange(true, std::memory_order_acq_rel)) return;
    // cancelled is not set under a split's mutex: taking the mutex before notifying ensures an acquire that found it unset
    // is already waiting, so the notification cannot fall between its check and its wait.
    for (auto &entry : splitRuntimes) {
        if (entry.second == nullptr) continue;
        { std::lock_guard<std::mutex> guard(entry.second->mutex); }
        entry.second->notEmpty.notify_all();
    }
}

void DeviceResidentFileNamedBatchSession::initializeWindowL2CacheLeases() {
    THOR_THROW_IF_FALSE(residentDataset);
    const TensorPlacement placement = residentDataset->getPlacement();
    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
    const int deviceNum = placement.getDeviceNum();
    const Thor::WindowedDeviceCache policy = sessionDescription.getWindowedDeviceCache();

    windowedDeviceCacheReport = Thor::WindowedDeviceCacheReport{};
    windowedDeviceCacheReport.requested = policy;

    std::map<uint64_t, DeviceResidentNamedDataset::CompactWindowSourceAccess>
        uniqueSources;
    auto addWindowSourceForField = [&](const std::string &fieldName) {
        const std::optional<DeviceResidentNamedDataset::CompactWindowSourceAccess> access =
            residentDataset->compactWindowSourceAccessForField(fieldName);
        if (!access.has_value()) return;
        uniqueSources.emplace(access->tensorId, access.value());
    };
    for (const std::string &fieldName : residentReferenceFieldNames) {
        addWindowSourceForField(fieldName);
    }
    for (const std::string &fieldName : raggedFieldNames) {
        addWindowSourceForField(fieldName);
    }

    windowedDeviceCacheReport.eligibleSources =
        static_cast<uint64_t>(uniqueSources.size());
    for (const auto &[tensorId, access] : uniqueSources) {
        (void)tensorId;
        if (windowedDeviceCacheReport.eligibleSourceBytes >
            std::numeric_limits<uint64_t>::max() - access.bytes) {
            windowedDeviceCacheReport.eligibleSourceBytes =
                std::numeric_limits<uint64_t>::max();
        } else {
            windowedDeviceCacheReport.eligibleSourceBytes += access.bytes;
        }
    }
    if (uniqueSources.empty()) {
        // Ordinary ragged fields and ordinary device tensors are not part of
        // the window-source persisting-L2 policy.
        return;
    }
    if (policy == Thor::WindowedDeviceCache::OFF) {
        windowedDeviceCacheReport.reason = "disabled_by_policy";
        return;
    }

    windowedDeviceCacheReport.attempted = true;
    std::string firstFailureReason;
    auto statusReason = [](Thor::DeviceWindowL2CacheLeaseStatus status) {
        switch (status) {
            case Thor::DeviceWindowL2CacheLeaseStatus::ACTIVE:
                return std::string("enabled");
            case Thor::DeviceWindowL2CacheLeaseStatus::UNSUPPORTED:
                return std::string("unsupported");
            case Thor::DeviceWindowL2CacheLeaseStatus::INVALID_ARGUMENT:
                return std::string("invalid_argument");
            case Thor::DeviceWindowL2CacheLeaseStatus::CUDA_ERROR:
                return std::string("cuda_error");
        }
        return std::string("unknown");
    };

    for (const auto &[tensorId, access] : uniqueSources) {
        Thor::DeviceWindowL2CacheLease lease =
            Thor::DeviceWindowL2CacheManager::instance().acquire(
                Thor::DeviceWindowL2CacheSource{
                    .deviceNum = deviceNum,
                    .tensorId = tensorId,
                    .base = access.base,
                    .bytes = access.bytes,
                });
        const Thor::DeviceWindowL2CacheLeaseSnapshot snapshot = lease.snapshot();
        if (!snapshot.active()) {
            if (firstFailureReason.empty()) {
                firstFailureReason = statusReason(snapshot.status);
            }
            if (policy == Thor::WindowedDeviceCache::REQUIRED) {
                std::string message =
                    "Required persisting-L2 cache could not be enabled for compact window source '" +
                    access.sourceName + "': " + firstFailureReason;
                if (!snapshot.detail.empty()) message += ": " + snapshot.detail;
                throw Thor::WindowedDeviceCacheRequiredError(message);
            }
            continue;
        }
        windowL2CacheLeases.emplace(
            tensorId,
            std::make_shared<Thor::DeviceWindowL2CacheLease>(std::move(lease)));
    }

    const Thor::DeviceWindowL2CacheManager::Telemetry telemetry =
        Thor::DeviceWindowL2CacheManager::instance().telemetry(deviceNum);
    windowedDeviceCacheReport.budgetBytes = telemetry.budgetBytes;
    windowedDeviceCacheReport.maxAccessPolicyWindowBytes =
        telemetry.maxAccessPolicyWindowBytes;
    windowedDeviceCacheReport.activeUniqueBytes = telemetry.activeUniqueBytes;

    float minHitRatio = 1.0f;
    for (const auto &[tensorId, lease] : windowL2CacheLeases) {
        (void)tensorId;
        const Thor::DeviceWindowL2CacheLeaseSnapshot snapshot = lease->snapshot();
        if (!snapshot.active()) continue;
        ++windowedDeviceCacheReport.activeSources;
        minHitRatio = std::min(minHitRatio, snapshot.hitRatio);
    }
    windowedDeviceCacheReport.used = windowedDeviceCacheReport.activeSources != 0;
    windowedDeviceCacheReport.hitRatio =
        windowedDeviceCacheReport.used ? minHitRatio : 0.0f;
    if (windowedDeviceCacheReport.activeSources ==
        windowedDeviceCacheReport.eligibleSources) {
        windowedDeviceCacheReport.reason = "enabled";
    } else if (windowedDeviceCacheReport.activeSources != 0) {
        windowedDeviceCacheReport.reason =
            firstFailureReason.empty() ? "partial"
                                       : "partial_" + firstFailureReason;
    } else {
        windowedDeviceCacheReport.reason =
            firstFailureReason.empty() ? "unavailable" : firstFailureReason;
    }
}

std::shared_ptr<const Thor::DeviceWindowL2CacheLease>
DeviceResidentFileNamedBatchSession::windowL2CacheLeaseForField(
    const std::string &fieldName) const {
    const std::optional<DeviceResidentNamedDataset::CompactWindowSourceAccess> access =
        residentDataset->compactWindowSourceAccessForField(fieldName);
    if (!access.has_value()) return nullptr;
    const auto found = windowL2CacheLeases.find(access->tensorId);
    if (found == windowL2CacheLeases.end()) return nullptr;
    return found->second;
}

void DeviceResidentFileNamedBatchSession::applyWindowL2CachePolicyForField(
    const std::string &fieldName,
    Stream &stream) const {
    const std::shared_ptr<const Thor::DeviceWindowL2CacheLease> lease =
        windowL2CacheLeaseForField(fieldName);
    if (lease == nullptr) {
        (void)stream.tryClearPersistingL2AccessPolicyWindow();
        return;
    }

    const Thor::DeviceWindowL2CacheLeaseSnapshot snapshot = lease->snapshot();
    if (!snapshot.active() || snapshot.deviceNum != stream.getGpuNum()) {
        (void)stream.tryClearPersistingL2AccessPolicyWindow();
        return;
    }

    const ThorImplementation::PersistingL2OperationResult result =
        stream.trySetPersistingL2AccessPolicyWindow(
            snapshot.base,
            snapshot.windowBytes,
            snapshot.hitRatio,
            snapshot.tensorId,
            snapshot.generation);
    if (!result.succeeded()) {
        // Persisting L2 is an optimization. Never let a late stream-attribute
        // failure invalidate an otherwise valid device-resident batch, and do
        // not leave a stale policy from a previously gathered source active.
        (void)stream.tryClearPersistingL2AccessPolicyWindow();
    }
}

void DeviceResidentFileNamedBatchSession::initializeSplit(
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
    runtime->selectionUploadStream = Stream(residentDataset->getPlacement());
    runtime->raggedGatherStream = Stream(residentDataset->getPlacement());

    if (runtime->numExamples() != 0) {
        if (reader != nullptr) runtime->readerSession = reader->createSession(readerQueueDepth);
        if (runtime->randomized) {
            runtime->randomizer = std::make_unique<FullPeriodRandom>(runtime->numExamples(), false);
            if (runtime->seed.has_value()) runtime->randomizer->reseed(runtime->seed.value());
        }
        for (uint64_t i = 0; i < batchQueueDepth; ++i) {
            runtime->availableSelections.push_back(allocateSelectionSlot(i));
            if (!directFieldNames.empty()) runtime->availableDirectSlots.push_back(allocateDirectSlot(i));
            if (!raggedFieldNames.empty()) runtime->availableRaggedSlots.push_back(allocateRaggedSlot(i));
        }
    }

    auto [it, inserted] = splitRuntimes.emplace(exampleType, std::move(runtime));
    THOR_THROW_IF_FALSE(inserted);
    (void)it;
}

std::map<std::string, Tensor>
DeviceResidentFileNamedBatchSession::allocateDirectTensorSet() const {
    std::map<std::string, Tensor> tensors;
    const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    for (const BatchFieldSpec &spec : batchFieldSpecsFor(datasetDescription.layout)) {
        if (directFieldNames.find(spec.name) == directFieldNames.end()) continue;
        tensors.emplace(
            spec.name,
            Tensor(cpuPlacement,
                   TensorDescriptor(spec.dataType,
                                    batchDimensionsFor(spec.exampleDimensions, batchSize))));
    }
    return tensors;
}

std::shared_ptr<DeviceResidentFileSelectionSlot>
DeviceResidentFileNamedBatchSession::allocateSelectionSlot(uint64_t slotIndex) const {
    auto slot = std::make_shared<DeviceResidentFileSelectionSlot>();
    slot->state = std::make_shared<DeviceResidentFileSelectionState>();
    slot->state->slotIndex = slotIndex;

    // Reserve one maximum-capacity selection block. Per batch, only the valid
    // row-index prefix is populated, and compact window plans are packed
    // immediately after that live prefix. This keeps one contiguous H2D upload
    // while avoiding both inactive row-index bytes and inactive plan capacity.
    slot->state->windowPlanNames = residentDataset->compactWindowPlanNames();
    uint64_t metadataWords = batchSize;
    for (const std::string &planName : slot->state->windowPlanNames) {
        const uint64_t bytesPerRow = residentDataset->compactWindowPlanBytesPerRow(planName);
        THOR_THROW_IF_FALSE(bytesPerRow % sizeof(uint64_t) == 0);
        const uint64_t wordsPerRow = bytesPerRow / sizeof(uint64_t);
        THOR_THROW_IF_FALSE(
            batchSize == 0 || wordsPerRow <= std::numeric_limits<uint64_t>::max() / batchSize);
        const uint64_t maxPlanWords = batchSize * wordsPerRow;
        THOR_THROW_IF_FALSE(maxPlanWords <= std::numeric_limits<uint64_t>::max() - metadataWords);
        metadataWords += maxPlanWords;
    }

    const TensorDescriptor metadataDescriptor(DataType::UINT64, {metadataWords});
    slot->state->selectionMetadataHost = Tensor(
        TensorPlacement(TensorPlacement::MemDevices::CPU), metadataDescriptor);
    slot->state->selectionMetadataDevice =
        Tensor(residentDataset->getPlacement(), metadataDescriptor);
    slot->state->rowIndicesHost = TensorSpan(slot->state->selectionMetadataHost, 0, batchSize);
    slot->state->rowIndicesDevice = TensorSpan(slot->state->selectionMetadataDevice, 0, batchSize);
    for (const std::string &planName : slot->state->windowPlanNames) {
        slot->state->windowPlansHost.emplace(planName, TensorSpan());
        slot->state->windowPlansDevice.emplace(planName, TensorSpan());
    }
    return slot;
}

std::shared_ptr<DeviceResidentFileDirectSlot>
DeviceResidentFileNamedBatchSession::allocateDirectSlot(uint64_t slotIndex) const {
    auto slot = std::make_shared<DeviceResidentFileDirectSlot>();
    slot->slotIndex = slotIndex;
    slot->directTensors = allocateDirectTensorSet();
    return slot;
}

std::shared_ptr<DeviceResidentFileRaggedSlot>
DeviceResidentFileNamedBatchSession::allocateRaggedSlot(uint64_t slotIndex) const {
    auto slot = std::make_shared<DeviceResidentFileRaggedSlot>();
    slot->slotIndex = slotIndex;
    for (const auto &[fieldId, requirement] : fieldRequirements) {
        if (!requirement.raggedTensorDescriptor.has_value()) continue;
        const Thor::DatasetField &field = datasetDescription.schema.getField(fieldId);
        const RaggedTensorDescriptor &descriptor = requirement.raggedTensorDescriptor.value();
        Tensor values(residentDataset->getPlacement(), descriptor.getValuesDescriptor());
        Tensor offsets(residentDataset->getPlacement(), descriptor.getOffsetsDescriptor());
        Tensor offsetsHost(
            TensorPlacement(TensorPlacement::MemDevices::CPU), descriptor.getOffsetsDescriptor());
        RowPartitionRuntime rowPartition(offsets, descriptor.getRowPartition());
        slot->raggedTensors.emplace(field.name, RaggedTensor(values, rowPartition));
        slot->offsetsHostStaging.emplace(field.name, std::move(offsetsHost));
    }
    return slot;
}

DeviceResidentFileNamedBatchSession::SplitRuntime &
DeviceResidentFileNamedBatchSession::runtimeFor(ExampleType exampleType) {
    const auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession does not contain requested split.");
    }
    return *found->second;
}

const DeviceResidentFileNamedBatchSession::SplitRuntime &
DeviceResidentFileNamedBatchSession::runtimeFor(ExampleType exampleType) const {
    const auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession does not contain requested split.");
    }
    return *found->second;
}

void DeviceResidentFileNamedBatchSession::fillRowIndexTensor(
    SplitRuntime &runtime,
    DeviceResidentFileSelectionSlot &selectionSlot,
    uint32_t validExampleCount) {
    THOR_THROW_IF_FALSE(runtime.numExamples() > 0);
    THOR_THROW_IF_FALSE(selectionSlot.state != nullptr);
    THOR_THROW_IF_FALSE(validExampleCount >= 1);
    THOR_THROW_IF_FALSE(validExampleCount <= batchSize);
    selectionSlot.state->validExampleCount = validExampleCount;
    uint64_t *rowIndices = selectionSlot.state->rowIndicesHost.data<uint64_t>();
    for (uint64_t slot = 0; slot < validExampleCount; ++slot) {
        uint64_t logicalPosition = 0;
        if (runtime.randomized) {
            THOR_THROW_IF_FALSE(runtime.randomizer != nullptr);
            logicalPosition = runtime.randomizer->getRandomNumber();
        } else {
            logicalPosition = runtime.nextLogicalPosition;
            runtime.nextLogicalPosition += 1;
            if (runtime.nextLogicalPosition == runtime.numExamples()) runtime.nextLogicalPosition = 0;
        }
        THOR_THROW_IF_FALSE(logicalPosition < runtime.numExamples());
        const uint64_t sourceRow = runtime.sourceIndices->at(logicalPosition);
        THOR_THROW_IF_FALSE(sourceRow < datasetDescription.numExamples);
        rowIndices[slot] = sourceRow;
    }
}

namespace {

// Takes a slot from a split's pool, a free one if there is one, else the oldest still being read, with the events
// marking those reads (the caller waits on them). The caller holds the pool's lock and has checked one is there.
template <typename Slot, typename Pending>
void takeSlot(std::deque<std::shared_ptr<Slot>> &available,
              std::deque<Pending> &pending,
              std::shared_ptr<Slot> &slot,
              std::vector<Event> &reads) {
    if (!available.empty()) {
        slot = std::move(available.front());
        available.pop_front();
        return;
    }
    THOR_THROW_IF_FALSE(!pending.empty());
    slot = std::move(pending.front().slot);
    reads = std::move(pending.front().consumedEvents);
    pending.pop_front();
}

// Returns a slot to its split's pool: to `available` when nothing still reads it, else to `pending` with the events
// marking its last reads (acquireBatch waits on those). The queues allocate. If requeuing fails, the slot is held until
// its reads complete and then dropped, and the split is failed, so no acquire waits forever for the missing slot.
template <typename Slot, typename Pending>
void requeueSlot(std::mutex &mutex,
                 std::condition_variable &notEmpty,
                 std::exception_ptr &splitFailure,
                 std::deque<std::shared_ptr<Slot>> &available,
                 std::deque<Pending> &pending,
                 std::shared_ptr<Slot> slot,
                 std::vector<Event> consumedEvents) noexcept {
    std::exception_ptr requeueFailure;
    if (consumedEvents.empty()) {
        try {
            std::lock_guard<std::mutex> guard(mutex);
#ifdef THOR_DEBUG
            if (ThorImplementation::detail::takeInjectedBatchRequeueFailureForTests()) throw std::bad_alloc();
#endif
            available.push_back(std::move(slot));
        } catch (...) {
            requeueFailure = std::current_exception();
        }
    } else {
        // Built first so it stays ours if the push throws: a deque push that throws has no effect.
        Pending entry{std::move(slot), std::move(consumedEvents)};
        try {
            std::lock_guard<std::mutex> guard(mutex);
#ifdef THOR_DEBUG
            if (ThorImplementation::detail::takeInjectedBatchRequeueFailureForTests()) throw std::bad_alloc();
#endif
            pending.push_back(std::move(entry));
        } catch (...) {
            requeueFailure = std::current_exception();
            Event::synchronizeEachNoThrow(entry.consumedEvents);
        }
    }
    if (requeueFailure == nullptr) {
        notEmpty.notify_one();
        return;
    }
    std::lock_guard<std::mutex> guard(mutex);
    if (splitFailure == nullptr) splitFailure = requeueFailure;
    notEmpty.notify_all();
}

}  // namespace

Batch DeviceResidentFileNamedBatchSession::acquireBatch(
    ExampleType exampleType,
    uint64_t &batchNum) {
    if (cancelled.load(std::memory_order_acquire)) {
        throw std::runtime_error("DeviceResidentFileNamedBatchSession has been cancelled.");
    }
    SplitRuntime &runtime = runtimeFor(exampleType);
    std::unique_lock<std::mutex> lock(runtime.mutex);
    if (runtime.numExamples() == 0) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession cannot get a batch from an empty split.");
    }
    ThorImplementation::waitForNotification(runtime.notEmpty, lock, ThorImplementation::kNotificationSafetyRecheckInterval, [&] {
        const bool selectionReady =
            !runtime.availableSelections.empty() || !runtime.pendingSelections.empty();
        const bool directReady = directFieldNames.empty() ||
                                 !runtime.availableDirectSlots.empty() ||
                                 !runtime.pendingDirectSlots.empty();
        const bool raggedReady = raggedFieldNames.empty() ||
                                 !runtime.availableRaggedSlots.empty() ||
                                 !runtime.pendingRaggedSlots.empty();
        return cancelled.load(std::memory_order_acquire) || runtime.failure != nullptr ||
               (selectionReady && directReady && raggedReady);
    });
    if (cancelled.load(std::memory_order_acquire)) {
        throw std::runtime_error("DeviceResidentFileNamedBatchSession has been cancelled.");
    }
    if (runtime.failure != nullptr) {
        std::rethrow_exception(runtime.failure);
    }

    // Every slot the batch needs is taken in this one locked section, so what the wait found ready is what is taken,
    // however many threads lease this split. (Thor leases a split from one thread, but nothing here depends on that.)
    // Slots still being read by an earlier batch come with the events marking those reads, all waited on together
    // below, outside the lock: one unlock at most, and none when every slot is already free.
    std::shared_ptr<DeviceResidentFileSelectionSlot> selectionSlot;
    std::shared_ptr<DeviceResidentFileDirectSlot> directSlot;
    std::shared_ptr<DeviceResidentFileRaggedSlot> raggedSlot;
    std::vector<Event> selectionReads;
    std::vector<Event> directReads;
    std::vector<Event> raggedReads;
    takeSlot(runtime.availableSelections, runtime.pendingSelections, selectionSlot, selectionReads);
    if (!directFieldNames.empty())
        takeSlot(runtime.availableDirectSlots, runtime.pendingDirectSlots, directSlot, directReads);
    if (!raggedFieldNames.empty())
        takeSlot(runtime.availableRaggedSlots, runtime.pendingRaggedSlots, raggedSlot, raggedReads);

    // With the lock held: back to the front of their pools, for slots no work of this batch has used.
    auto returnTakenSlotsLocked = [&]() {
        runtime.availableSelections.push_front(std::move(selectionSlot));
        if (directSlot != nullptr) runtime.availableDirectSlots.push_front(std::move(directSlot));
        if (raggedSlot != nullptr) runtime.availableRaggedSlots.push_front(std::move(raggedSlot));
    };

    if (!selectionReads.empty() || !directReads.empty() || !raggedReads.empty()) {
        lock.unlock();
        try {
            for (std::vector<Event> *reads : {&selectionReads, &directReads, &raggedReads}) {
                for (Event &event : *reads) event.synchronize();
            }
        } catch (...) {
            // A device error: the slots may still be read, so they are kept but never reused, and this and every later
            // acquire of the split throws it rather than wait for slots that will not come back.
            lock.lock();
            if (runtime.failure == nullptr) runtime.failure = std::current_exception();
            runtime.unreusableSlots.push_back(std::move(selectionSlot));
            if (directSlot != nullptr) runtime.unreusableSlots.push_back(std::move(directSlot));
            if (raggedSlot != nullptr) runtime.unreusableSlots.push_back(std::move(raggedSlot));
            runtime.notEmpty.notify_all();
            throw;
        }
        lock.lock();
    }

    if (cancelled.load(std::memory_order_acquire)) {
        returnTakenSlotsLocked();
        throw std::runtime_error("DeviceResidentFileNamedBatchSession has been cancelled.");
    }

    batchNum = runtime.nextBatchNum;
    uint32_t validExampleCount = 0;
    try {
        validExampleCount =
            usesWrappedBatchTailForRuntime()
                ? ThorImplementation::fullBatchValidExampleCount(batchSize)
                : ThorImplementation::validExamplesForBatch(
                      batchNum, runtime.numExamples(), batchSize);
        runtime.nextBatchNum = (runtime.nextBatchNum + 1) % runtime.batchesPerEpoch;
        fillRowIndexTensor(runtime, *selectionSlot, validExampleCount);

        // Repack the plan spans immediately after the live row-index prefix.
        // Inactive physical batch rows have no selection metadata and are not
        // materialized by any device-resident field path.
        uint64_t metadataWordsUsed = validExampleCount;
        for (const std::string &planName : selectionSlot->state->windowPlanNames) {
            const uint64_t bytesPerRow = residentDataset->compactWindowPlanBytesPerRow(planName);
            THOR_THROW_IF_FALSE(bytesPerRow % sizeof(uint64_t) == 0);
            const uint64_t wordsPerRow = bytesPerRow / sizeof(uint64_t);
            THOR_THROW_IF_FALSE(
                validExampleCount == 0 ||
                wordsPerRow <= std::numeric_limits<uint64_t>::max() / validExampleCount);
            const uint64_t planWords = static_cast<uint64_t>(validExampleCount) * wordsPerRow;
            THOR_THROW_IF_FALSE(planWords > 0);
            const uint64_t metadataCapacityWords =
                selectionSlot->state->selectionMetadataHost.getTotalNumElements();
            THOR_THROW_IF_FALSE(metadataWordsUsed <= metadataCapacityWords);
            THOR_THROW_IF_FALSE(planWords <= metadataCapacityWords - metadataWordsUsed);

            selectionSlot->state->windowPlansHost.at(planName) =
                TensorSpan(selectionSlot->state->selectionMetadataHost, metadataWordsUsed, planWords);
            selectionSlot->state->windowPlansDevice.at(planName) =
                TensorSpan(selectionSlot->state->selectionMetadataDevice, metadataWordsUsed, planWords);
            residentDataset->stageCompactWindowPlan(
                planName,
                selectionSlot->state->rowIndicesHost,
                validExampleCount,
                selectionSlot->state->windowPlansHost.at(planName));
            metadataWordsUsed += planWords;
        }
        THOR_THROW_IF_FALSE(
            metadataWordsUsed <= std::numeric_limits<uint64_t>::max() / sizeof(uint64_t));
        selectionSlot->state->selectionMetadataUploadBytes =
            metadataWordsUsed * sizeof(uint64_t);
    } catch (...) {
        // Only host staging has touched the slots: they go back to their pools whole.
        returnTakenSlotsLocked();
        throw;
    }
    lock.unlock();

    bool selectionManagedByOwner = false;
    bool directManagedByOwner = false;
    bool raggedManagedByOwner = false;
    Event raggedReadyEvent;
    try {
        if (directSlot != nullptr) {
            std::lock_guard<std::mutex> readerGuard(runtime.readerMutex);
            std::vector<uint8_t *> directPointers(reader->getTensorCount(), nullptr);
            for (const DatasetLayout::TensorSpec &spec : datasetDescription.layout.tensors()) {
                if (directFieldNames.find(spec.name) == directFieldNames.end()) continue;
                const uint64_t ordinal = reader->getLayoutTensorOrdinal(spec.name);
                directPointers.at(static_cast<size_t>(ordinal)) =
                    static_cast<uint8_t *>(directSlot->directTensors.at(spec.name).getMemPtr());
            }
            const uint64_t *sourceRows = selectionSlot->state->rowIndicesHost.data<uint64_t>();
            THOR_THROW_IF_FALSE(runtime.readerSession != nullptr);
            for (uint64_t slot = 0; slot < validExampleCount; ++slot) {
                runtime.readerSession->loadDirectExampleInto(
                    sourceRows[slot], slot, directPointers);
            }
            runtime.readerSession->drain();
        }

        if (raggedSlot != nullptr) {
            for (const std::string &fieldName : raggedFieldNames) {
                const Thor::DatasetField &field = datasetDescription.schema.getField(fieldName);
                const RaggedTensorDescriptor &descriptor =
                    fieldRequirements.at(field.id).raggedTensorDescriptor.value();
                const RaggedBatchExtent extent = residentDataset->validateCompactRaggedBatchCapacity(
                    fieldName,
                    selectionSlot->state->rowIndicesHost,
                    validExampleCount,
                    descriptor.getMaxTotalValues(),
                    descriptor.getMaxValuesPerRowOrZero());
                RowPartitionRuntime& rowPartition =
                    raggedSlot->raggedTensors.at(fieldName).getRowPartitionRuntime();
                rowPartition.setHostOffsets(extent.hostOffsets);
                stageRaggedOffsets(
                    extent.hostOffsets, raggedSlot->offsetsHostStaging.at(fieldName));
            }
        }

        // Row indices and every distinct compact window plan share one staging
        // allocation. Upload exactly the live contiguous prefix: one H2D
        // operation with no inactive row-index or plan records.
        selectionSlot->state->selectionMetadataHost.uploadSection(
            selectionSlot->state->selectionMetadataDevice,
            runtime.selectionUploadStream,
            /*sourceOffset=*/0,
            /*destOffset=*/0,
            selectionSlot->state->selectionMetadataUploadBytes);
        if (raggedSlot != nullptr) {
            for (const std::string &fieldName : raggedFieldNames) {
                Tensor deviceOffsets = raggedSlot->raggedTensors.at(fieldName).getOffsets();
                deviceOffsets.copyFromAsync(
                    raggedSlot->offsetsHostStaging.at(fieldName),
                    runtime.selectionUploadStream);
            }
        }
        runtime.selectionUploadStream.putEvent(selectionSlot->state->rowsReadyEvent);

        if (raggedSlot != nullptr) {
            runtime.raggedGatherStream.waitEvent(selectionSlot->state->rowsReadyEvent);
            for (const std::string &fieldName : raggedFieldNames) {
                RaggedTensor &ragged = raggedSlot->raggedTensors.at(fieldName);
                applyWindowL2CachePolicyForField(fieldName, runtime.raggedGatherStream);
                residentDataset->enqueueCompactRaggedFieldMaterialization(
                    fieldName,
                    selectionSlot->state->rowIndicesDevice,
                    validExampleCount,
                    ragged,
                    runtime.raggedGatherStream);
            }
            runtime.raggedGatherStream.putEvent(
                raggedSlot->valuesReadyEvent, false, true);
            raggedReadyEvent = raggedSlot->valuesReadyEvent;
        }

        Batch batch;
        for (const BatchFieldSpec &spec : batchFieldSpecsFor(datasetDescription.layout)) {
            const TensorDescriptor outputDescriptor(
                spec.dataType,
                batchDimensionsFor(spec.exampleDimensions, batchSize));
            if (residentReferenceFieldNames.find(spec.name) == residentReferenceFieldNames.end()) {
                THOR_THROW_IF_FALSE(directSlot != nullptr);
                batch.insert(spec.name, directSlot->directTensors.at(spec.name));
                continue;
            }
            std::shared_ptr<const Thor::DeviceBatchMaterializer> materializer =
                std::make_shared<CompactResidentFieldMaterializer>(
                    residentDataset.getShared(),
                    spec.name,
                    selectionSlot->state,
                    outputDescriptor,
                    windowL2CacheLeaseForField(spec.name));
            batch.insert(
                spec.name,
                Thor::DeviceBatchReference(
                    std::move(materializer),
                    ThorImplementation::fullBatchValidExampleCount(batchSize)));
        }
        if (raggedSlot != nullptr) {
            for (const std::string &fieldName : raggedFieldNames) {
                batch.insert(fieldName, raggedSlot->raggedTensors.at(fieldName));
            }
        }
        if (validExampleCount < batchSize) batch.setValidExampleCount(validExampleCount);

        std::shared_ptr<DeviceResidentFileNamedBatchSession> sharedSelf =
            std::dynamic_pointer_cast<DeviceResidentFileNamedBatchSession>(shared_from_this());
        THOR_THROW_IF_FALSE(sharedSelf != nullptr);
        std::weak_ptr<DeviceResidentFileNamedBatchSession> weakSelf = sharedSelf;

        if (directSlot != nullptr) {
            Thor::BatchSourceOwner directOwner(
                [weakSelf, exampleType, directSlot](std::vector<Event> consumedEvents) mutable {
                    if (auto session = weakSelf.lock()) {
                        session->releaseDirectSlot(
                            exampleType, std::move(directSlot), std::move(consumedEvents));
                    } else {
                        Event::synchronizeEachNoThrow(consumedEvents);
                    }
                });
            directManagedByOwner = true;
            addBatchSourceResource(batch, directFieldNames, std::move(directOwner));
        }

        if (raggedSlot != nullptr) {
            THOR_THROW_IF_FALSE(raggedReadyEvent.isInitialized());
            Thor::BatchSourceOwner raggedOwner(
                [weakSelf, exampleType, raggedSlot](std::vector<Event> consumedEvents) mutable {
                    if (auto session = weakSelf.lock()) {
                        session->releaseRaggedSlot(
                            exampleType, std::move(raggedSlot), std::move(consumedEvents));
                    } else {
                        Event::synchronizeEachNoThrow(consumedEvents);
                    }
                },
                raggedReadyEvent);
            raggedManagedByOwner = true;
            addBatchSourceResource(batch, raggedFieldNames, std::move(raggedOwner));
        }

        if (!residentReferenceFieldNames.empty()) {
            Thor::BatchSourceOwner selectionOwner(
                [weakSelf, exampleType, selectionSlot, raggedReadyEvent](
                    std::vector<Event> consumedEvents) mutable {
                    if (raggedReadyEvent.isInitialized()) {
                        consumedEvents.push_back(raggedReadyEvent);
                    } else if (consumedEvents.empty()) {
                        consumedEvents.push_back(selectionSlot->state->rowsReadyEvent);
                    }
                    if (auto session = weakSelf.lock()) {
                        session->releaseSelectionSlot(
                            exampleType, std::move(selectionSlot), std::move(consumedEvents));
                    } else {
                        Event::synchronizeEachNoThrow(consumedEvents);
                    }
                });
            selectionManagedByOwner = true;
            addBatchSourceResource(batch, residentReferenceFieldNames, std::move(selectionOwner));
        } else {
            std::vector<Event> selectionConsumedEvents;
            if (raggedReadyEvent.isInitialized()) {
                selectionConsumedEvents.push_back(raggedReadyEvent);
            } else {
                selectionConsumedEvents.push_back(selectionSlot->state->rowsReadyEvent);
            }
            releaseSelectionSlot(
                exampleType, std::move(selectionSlot), std::move(selectionConsumedEvents));
            selectionManagedByOwner = true;
        }

        validateReturnedBatch(batch);
        return batch;
    } catch (...) {
        std::vector<Event> producerEvents;
        if (raggedReadyEvent.isInitialized()) producerEvents.push_back(raggedReadyEvent);
        if (!selectionManagedByOwner) {
            releaseSelectionSlot(exampleType, std::move(selectionSlot), producerEvents);
        }
        if (directSlot != nullptr && !directManagedByOwner) {
            releaseDirectSlot(exampleType, std::move(directSlot), {});
        }
        if (raggedSlot != nullptr && !raggedManagedByOwner) {
            releaseRaggedSlot(exampleType, std::move(raggedSlot), std::move(producerEvents));
        }
        throw;
    }
}

void DeviceResidentFileNamedBatchSession::validateReturnedBatch(const Batch &batch) const {
    const std::vector<BatchFieldSpec> specs = batchFieldSpecsFor(datasetDescription.layout);
    if (batch.size() != specs.size() + raggedFieldNames.size()) {
        throw std::runtime_error(
            "DeviceResidentFileNamedBatchSession returned batch has wrong field count.");
    }
    for (const BatchFieldSpec &spec : specs) {
        if (!batch.contains(spec.name)) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession returned batch is missing field '" +
                spec.name + "'.");
        }
        if (!batch.getSourceReference(spec.name).has_value()) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession returned field '" + spec.name +
                "' is missing its source-resource reference.");
        }
        const TensorDescriptor expected(
            spec.dataType,
            batchDimensionsFor(spec.exampleDimensions, batchSize));
        if (residentReferenceFieldNames.find(spec.name) == residentReferenceFieldNames.end()) {
            if (!batch.isTensor(spec.name)) {
                throw std::runtime_error(
                    "DeviceResidentFileNamedBatchSession returned direct field '" +
                    spec.name + "' is not a tensor.");
            }
            const Tensor &tensor = batch.getTensor(spec.name);
            if (!tensor.isInitialized() ||
                tensor.getPlacement().getMemDevice() != TensorPlacement::MemDevices::CPU ||
                tensor.getDescriptor() != expected) {
                throw std::runtime_error(
                    "DeviceResidentFileNamedBatchSession returned direct field '" +
                    spec.name + "' has the wrong placement or descriptor.");
            }
            continue;
        }
        if (!batch.isDeviceBatchReference(spec.name)) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession returned resident field '" +
                spec.name + "' is not a device reference.");
        }
        const Thor::DeviceBatchReference &reference = batch.getDeviceBatchReference(spec.name);
        if (!reference.isInitialized() || reference.getBatchCapacity() != batchSize ||
            reference.getOutputPlacement() != residentDataset->getPlacement() ||
            reference.getOutputDescriptor() != expected) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession returned resident field '" +
                spec.name + "' has the wrong reference metadata.");
        }
    }

    for (const std::string &fieldName : raggedFieldNames) {
        if (!batch.contains(fieldName) || !batch.isRaggedTensor(fieldName) ||
            !batch.getSourceReference(fieldName).has_value()) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession returned ragged field '" +
                fieldName + "' with the wrong value/source kind.");
        }
        const Thor::DatasetField &field = datasetDescription.schema.getField(fieldName);
        const RaggedTensorDescriptor &expected =
            fieldRequirements.at(field.id).raggedTensorDescriptor.value();
        const RaggedTensor &ragged = batch.getRaggedTensor(fieldName);
        if (!ragged.isInitialized() || ragged.getPlacement() != residentDataset->getPlacement() ||
            ragged.getDescriptor() != expected) {
            throw std::runtime_error(
                "DeviceResidentFileNamedBatchSession returned ragged field '" +
                fieldName + "' with the wrong placement or descriptor.");
        }
    }
}

void DeviceResidentFileNamedBatchSession::releaseSelectionSlot(
    ExampleType exampleType,
    std::shared_ptr<DeviceResidentFileSelectionSlot> selectionSlot,
    std::vector<Event> consumedEvents) noexcept {
    if (selectionSlot == nullptr) return;
    auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        Event::synchronizeEachNoThrow(consumedEvents);
        return;
    }
    SplitRuntime &runtime = *found->second;
    requeueSlot(runtime.mutex, runtime.notEmpty, runtime.failure, runtime.availableSelections, runtime.pendingSelections,
                std::move(selectionSlot), std::move(consumedEvents));
}

void DeviceResidentFileNamedBatchSession::releaseDirectSlot(
    ExampleType exampleType,
    std::shared_ptr<DeviceResidentFileDirectSlot> directSlot,
    std::vector<Event> consumedEvents) noexcept {
    if (directSlot == nullptr) return;
    auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        Event::synchronizeEachNoThrow(consumedEvents);
        return;
    }
    SplitRuntime &runtime = *found->second;
    requeueSlot(runtime.mutex, runtime.notEmpty, runtime.failure, runtime.availableDirectSlots,
                runtime.pendingDirectSlots, std::move(directSlot), std::move(consumedEvents));
}

void DeviceResidentFileNamedBatchSession::releaseRaggedSlot(
    ExampleType exampleType,
    std::shared_ptr<DeviceResidentFileRaggedSlot> raggedSlot,
    std::vector<Event> consumedEvents) noexcept {
    if (raggedSlot == nullptr) return;
    auto found = splitRuntimes.find(exampleType);
    if (found == splitRuntimes.end() || found->second == nullptr) {
        Event::synchronizeEachNoThrow(consumedEvents);
        return;
    }
    SplitRuntime &runtime = *found->second;
    requeueSlot(runtime.mutex, runtime.notEmpty, runtime.failure, runtime.availableRaggedSlots,
                runtime.pendingRaggedSlots, std::move(raggedSlot), std::move(consumedEvents));
}

void DeviceResidentFileNamedBatchSession::setBatchTailModeForRuntimeImpl(
    ThorImplementation::BatchTailMode mode) {
    (void)mode;
    for (const auto &[exampleType, runtime] : splitRuntimes) {
        (void)exampleType;
        THOR_THROW_IF_FALSE(runtime != nullptr);
        std::lock_guard<std::mutex> lock(runtime->mutex);
        THOR_THROW_IF_FALSE(runtime->nextBatchNum == 0);
        THOR_THROW_IF_FALSE(runtime->pendingSelections.empty());
        THOR_THROW_IF_FALSE(runtime->pendingDirectSlots.empty());
        THOR_THROW_IF_FALSE(runtime->pendingRaggedSlots.empty());
    }
}

void DeviceResidentFileNamedBatchSession::recycleBatch(
    ExampleType exampleType,
    Batch &&batch) {
    (void)exampleType;
    if (!cancelled.load(std::memory_order_acquire)) validateReturnedBatch(batch);
    batch.clear();
}

uint64_t DeviceResidentFileNamedBatchSession::getNumBatchesPerEpoch(ExampleType exampleType) {
    return runtimeFor(exampleType).batchesPerEpoch;
}

uint64_t DeviceResidentFileNamedBatchSession::getNumExamples(ExampleType exampleType) {
    return runtimeFor(exampleType).numExamples();
}

uint64_t DeviceResidentFileNamedBatchSession::getNextBatchNum(ExampleType exampleType) {
    SplitRuntime &runtime = runtimeFor(exampleType);
    std::lock_guard<std::mutex> guard(runtime.mutex);
    return runtime.numExamples() == 0 ? 0 : runtime.nextBatchNum;
}

std::optional<TensorPlacement>
DeviceResidentFileNamedBatchSession::getBatchTensorPlacement(const std::string &tensorName) const {
    if (raggedFieldNames.find(tensorName) != raggedFieldNames.end()) {
        return residentDataset->getPlacement();
    }
    const std::optional<BatchFieldSpec> spec = findBatchFieldSpec(datasetDescription.layout, tensorName);
    if (!spec.has_value() ||
        residentReferenceFieldNames.find(tensorName) != residentReferenceFieldNames.end()) {
        return std::nullopt;
    }
    return TensorPlacement(TensorPlacement::MemDevices::CPU);
}

Thor::BatchFieldSourceDescription
DeviceResidentFileNamedBatchSession::getBatchFieldSourceDescription(
    const std::string &fieldName) const {
    if (raggedFieldNames.find(fieldName) != raggedFieldNames.end()) {
        return Thor::BatchFieldSourceDescription::materialized(residentDataset->getPlacement());
    }
    const std::optional<BatchFieldSpec> spec = findBatchFieldSpec(datasetDescription.layout, fieldName);
    if (!spec.has_value()) return Thor::BatchFieldSourceDescription::materialized();
    if (residentReferenceFieldNames.find(fieldName) != residentReferenceFieldNames.end()) {
        return Thor::BatchFieldSourceDescription::deviceReference(residentDataset->getPlacement());
    }
    return Thor::BatchFieldSourceDescription::materialized(
        TensorPlacement(TensorPlacement::MemDevices::CPU));
}

std::vector<Event> DeviceResidentFileNamedBatchSession::getSynchronizeEvents() const {
    std::vector<Event> events;
    for (const auto &entry : splitRuntimes) {
        if (entry.second == nullptr || entry.second->numExamples() == 0) continue;
        std::lock_guard<std::mutex> guard(entry.second->mutex);
        events.push_back(entry.second->selectionUploadStream.putEvent(false, true));
        events.push_back(entry.second->raggedGatherStream.putEvent(false, true));
        for (const DeviceResidentFilePendingSelection &pending : entry.second->pendingSelections) {
            events.insert(events.end(), pending.consumedEvents.begin(), pending.consumedEvents.end());
        }
        for (const DeviceResidentFilePendingDirect &pending : entry.second->pendingDirectSlots) {
            events.insert(events.end(), pending.consumedEvents.begin(), pending.consumedEvents.end());
        }
        for (const DeviceResidentFilePendingRagged &pending : entry.second->pendingRaggedSlots) {
            events.insert(events.end(), pending.consumedEvents.begin(), pending.consumedEvents.end());
        }
    }
    return events;
}

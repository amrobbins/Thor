#pragma once

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Api/Data/BatchFieldSource.h"
#include "DeepLearning/Api/Data/DeviceBatchReference.h"
#include "DeepLearning/Api/Data/BatchSourceResource.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/LayerSubmitDiagnostics.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/RaggedTailPoison.h"
#include "Utilities/TensorOperations/Masking/BatchValidity.h"

namespace ThorImplementation {

// To run the network forward, for every input NetworkInput, load the tensor and call forward(myInputTensor)
// Data type will be converted if necessary, memory will be copied across devices if necessary.
class NetworkInput : public Layer {
   public:
    ~NetworkInput() override {}

    enum class Mode { ExternalLoad, DeviceLoad, DeviceReference, PassThrough };

    NetworkInput(TensorPlacement networkPlacement,
                 std::optional<DataType> contentDataType,
                 std::optional<std::vector<unsigned long>> contentDimensions) {
        construct(networkPlacement, contentDataType, contentDimensions, Mode::ExternalLoad, std::nullopt);
    }

    NetworkInput(TensorPlacement networkPlacement,
                 std::optional<DataType> contentDataType,
                 std::optional<std::vector<unsigned long>> contentDimensions,
                 Mode mode,
                 std::optional<Tensor> passThroughSourceTensor = std::nullopt) {
        construct(networkPlacement, contentDataType, contentDimensions, mode, passThroughSourceTensor);
    }

    NetworkInput(Tensor exampleTensor) {
        THOR_THROW_IF_FALSE(exampleTensor.isInitialized());
        construct(exampleTensor.getPlacement(),
                  exampleTensor.getDescriptor().getDataType(),
                  exampleTensor.getDescriptor().getDimensions(),
                  Mode::ExternalLoad,
                  std::nullopt);
    }

    static NetworkInput passThrough(TensorPlacement networkPlacement,
                                    std::optional<DataType> contentDataType,
                                    std::optional<std::vector<unsigned long>> contentDimensions,
                                    Tensor sourceTensor) {
        return NetworkInput(networkPlacement, contentDataType, contentDimensions, Mode::PassThrough, sourceTensor);
    }

    void construct(TensorPlacement networkPlacement,
                   std::optional<DataType> contentDataType,
                   std::optional<std::vector<unsigned long>> contentDimensions,
                   Mode mode = Mode::ExternalLoad,
                   std::optional<Tensor> passThroughSourceTensor = std::nullopt) {
        THOR_THROW_IF_FALSE(contentDimensions.has_value() == contentDataType.has_value());
        THOR_THROW_IF_FALSE(mode == Mode::PassThrough || !passThroughSourceTensor.has_value());
        THOR_THROW_IF_FALSE((mode != Mode::DeviceLoad && mode != Mode::DeviceReference) ||
                            networkPlacement.getMemDevice() == TensorPlacement::MemDevices::GPU);
        this->networkPlacement = networkPlacement;
        this->contentDataType = contentDataType;
        this->contentDimensions = contentDimensions;
        this->mode = mode;
        int gpuNum = 0;
        if (networkPlacement.getMemDevice() == TensorPlacement::MemDevices::GPU)
            gpuNum = networkPlacement.getDeviceNum();
        this->stream = Stream(gpuNum);
        this->loadStream = Stream::getNextUploadStream(gpuNum);

        if (passThroughSourceTensor.has_value()) {
            configurePassThroughSource(passThroughSourceTensor.value());
        }
    }

    std::vector<Event> getSynchronizeEvents() override {
        std::vector<Event> events;
        std::set<uint64_t> synchronizedStreamIds;
        appendSynchronizeEvent(events, synchronizedStreamIds, stream);
        if (!isDeviceLoad() && !isDeviceReferenceLoad()) {
            appendSynchronizeEvent(events, synchronizedStreamIds, loadStream);
        }
        return events;
    }

    virtual bool isInput() { return mode != Mode::PassThrough; }
    virtual bool isPassThrough() const { return mode == Mode::PassThrough; }
    virtual bool isDeviceLoad() const { return mode == Mode::DeviceLoad; }
    virtual bool isDeviceReferenceLoad() const { return mode == Mode::DeviceReference; }
    virtual bool requiresBatchInput() const { return mode != Mode::PassThrough; }

    // Thor's partial-batch contract: a dense input whose leading dimension is the batch (the API stamps it so, with
    // the batch prepended) fills the inactive rows of a partial batch with copies of the last valid example. Every
    // value computed from those rows is then as finite as a real example's, and the loss's validity mask makes every
    // gradient from them exactly zero, so layers need no validity masking of their own. A full batch costs nothing.
    void setFillsPartialBatchTail(bool fills) { partialBatchTailFill = fills; }
    [[nodiscard]] bool fillsPartialBatchTail() const { return partialBatchTailFill; }

    // Read-only stamp-time view of the concrete payload descriptor selected by
    // the existing placement flow. API layers with logical
    // shapes may use this to build their physical execution descriptor without
    // mutating the logical model or threading placement state through Layer::stamp.
    [[nodiscard]] std::optional<TensorDescriptor> getContentDescriptorForStamp() const {
        if (!contentDimensions.has_value()) return std::nullopt;
        THOR_THROW_IF_FALSE(contentDataType.has_value());
        return TensorDescriptor(contentDataType.value(), contentDimensions.value());
    }

    /**
     * Configures how runtime batch values are loaded. Same-GPU materialized
     * tensors use DeviceLoad and copy directly into featureOutput. Device
     * references use a ring of small reference descriptors whose materializers
     * write directly into featureOutput. Other or unknown tensor placements use
     * the regular full-tensor staging ring. Initial configuration must precede
     * preallocateInputSlots().
     */
    virtual void configureBatchInputSource(const Thor::BatchFieldSourceDescription& source) {
        THOR_THROW_IF_FALSE(!isPassThrough());

        Mode requestedMode = Mode::ExternalLoad;
        if (source.kind == Thor::BatchFieldSourceKind::DEVICE_REFERENCE) {
            THOR_THROW_IF_FALSE(source.placement.has_value());
            THOR_THROW_IF_FALSE(source.placement.value().getMemDevice() == TensorPlacement::MemDevices::GPU);
            THOR_THROW_IF_FALSE(networkPlacement.getMemDevice() == TensorPlacement::MemDevices::GPU);
            THOR_THROW_IF_FALSE(source.placement.value() == networkPlacement);
            requestedMode = Mode::DeviceReference;
        } else {
            const bool directDeviceLoad = source.placement.has_value() &&
                                          source.placement.value().getMemDevice() == TensorPlacement::MemDevices::GPU &&
                                          networkPlacement.getMemDevice() == TensorPlacement::MemDevices::GPU &&
                                          source.placement.value() == networkPlacement;
            requestedMode = directDeviceLoad ? Mode::DeviceLoad : Mode::ExternalLoad;
        }

        // Setup may be repeated with the same mode after slots have been
        // allocated. A real mode change after slot allocation is forbidden
        // because queued users may still own those slot payloads.
        if (!inputSlots.empty()) {
            THOR_THROW_IF_FALSE(mode == requestedMode);
            return;
        }

        mode = requestedMode;
        activeInputSlot = 0;
    }

    virtual void configureBatchInputPlacement(std::optional<TensorPlacement> batchTensorPlacement) {
        configureBatchInputSource(Thor::BatchFieldSourceDescription::materialized(batchTensorPlacement));
    }

    [[nodiscard]] virtual uint32_t getNumInputSlots() const { return static_cast<uint32_t>(inputSlots.size()); }

    void connectToNextLayer(Layer *nextLayer, int driverConnectionType = 0, int loaderConnectionType = 0) override {
        THOR_THROW_IF_FALSE(!this->nextLayer.has_value());

        this->nextLayer = nextLayer;

        if (isPassThrough()) {
            THOR_THROW_IF_FALSE(featureOutput.has_value());
        } else {
            featureOutput = createFeatureOutputTensor();
        }

        const bool backPropagateThroughInput =
            isPassThrough() && previousLayer.has_value() && shouldConnectToBackPropErrorIn() && !isInferenceOnly();
        errorInput = nextLayer->connectToPreviousLayer(this, featureOutput, stream, backPropagateThroughInput, loaderConnectionType);

        // A pass-through NetworkInput is an identity edge.  If the upstream side
        // was connected first, it returned a provisional errorOutput tensor to
        // the producer.  Once the downstream layer exposes its real error input,
        // fuse the identity by making the producer listen to that downstream
        // tensor directly.  This is the same zero-copy gradient forwarding
        // pattern used by other identity/fanout layers.
        if (isPassThrough() && errorInput.has_value() && errorOutput.has_value() && previousLayer.has_value() &&
            errorOutput.value() != errorInput.value()) {
            previousLayer.value()->replaceErrorInput(errorOutput, errorInput);
            errorOutput = errorInput;
        }
    }

    std::optional<Tensor> connectToPreviousLayer(
        Layer *previousLayer, std::optional<Tensor> featureInput, Stream stream, bool backPropagateError, int connectionType = 0) override {
        (void)connectionType;
        THOR_THROW_IF_FALSE(isPassThrough());
        THOR_THROW_IF_FALSE(!this->previousLayer.has_value());
        THOR_THROW_IF_FALSE(!this->featureInput.has_value());
        if (backPropagateError) {
            THOR_THROW_IF_FALSE(featureInput.has_value());
        }

        this->previousLayer = previousLayer;
        this->stream = stream;
        configurePassThroughSource(featureInput);

        if (backPropagateError && !isInferenceOnly()) {
            // If the downstream side is already connected, return that gradient
            // tensor directly.  Otherwise create a temporary identity-gradient
            // edge; connectToNextLayer() will replace it with the downstream
            // tensor as soon as that side is connected.
            if (errorInput.has_value()) {
                errorOutput = errorInput;
            } else {
                errorOutput = gradientTensorLike(featureInput.value());
            }
        } else {
            errorOutput = std::nullopt;
        }

        return errorOutput;
    }

    std::optional<Tensor> createFeatureOutputTensor() override {
        if (isPassThrough()) {
            THOR_THROW_IF_FALSE(featureOutput.has_value());
            return featureOutput;
        }
        if (contentDimensions.has_value())
            return Tensor(networkPlacement, TensorDescriptor(contentDataType.value(), contentDimensions.value()));
        return std::nullopt;
    }

    virtual void setActiveInputSlot(uint32_t slotIndex) {
        if (isPassThrough() || isDeviceLoad() || !contentDimensions.has_value()) {
            return;
        }
        if (inputSlots.empty()) {
            // Synchronous inference does not preallocate a ring; its default
            // slot zero is allocated lazily by forward(). Queued callers must
            // preallocate before selecting any nonzero slot.
            THOR_THROW_IF_FALSE(slotIndex == 0);
            activeInputSlot = 0;
            return;
        }
        requireInputSlot(slotIndex);
        activeInputSlot = slotIndex;
    }

    virtual void preallocateInputSlots(uint32_t numSlots) {
        THOR_THROW_IF_FALSE(numSlots >= 1);
        if (isPassThrough() || isDeviceLoad() || !contentDimensions.has_value()) {
            return;
        }
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        allocateInputSlots(numSlots);
    }

    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream) override {}
    void backProp(std::optional<Tensor> dataIn, std::optional<Tensor> errorIn, std::optional<Tensor> errorOut, Stream stream) override {}

    // Only called for input endpoints
    // When the source tensor that will be sent to the input is loaded via a stream,
    // then this version of forward is used which causes the batch-source stream to wait till copy is finished.
    virtual void forward(std::optional<Tensor> featureInput,
                         bool validationPass,
                         Event copyToSourceTensorFinished,
                         uint32_t batchSize = 0) {
        forward(
            featureInput,
            validationPass,
            copyToSourceTensorFinished,
            batchSize,
            std::nullopt);
    }

    virtual void forward(
        std::optional<Tensor> featureInput,
        bool validationPass,
        Event copyToSourceTensorFinished,
        uint32_t batchSize,
        std::optional<Thor::BatchSourceReference> sourceReference) {
        if (isPassThrough() || isDeviceLoad()) {
            stream.waitEvent(copyToSourceTensorFinished);
        } else {
            loadStream.waitEvent(copyToSourceTensorFinished);
        }
        forward(
            featureInput,
            validationPass,
            batchSize,
            std::move(sourceReference));
    }

    // Only called for input endpoints
    // This version of forward expects that the memory in featureInput has already been populated before forward is called.
    void forward(std::optional<Tensor> featureInput, bool validationPass, uint32_t batchSize = 0) override {
        forward(featureInput, validationPass, batchSize, std::nullopt);
    }

    virtual void forward(
        std::optional<Tensor> featureInput,
        bool validationPass,
        uint32_t batchSize,
        std::optional<Thor::BatchSourceReference> sourceReference) {
        forwardMaterializedInput(
            featureInput,
            validationPass,
            batchSize,
            std::move(sourceReference));
    }

    // Explicit logical-ragged offsets boundary. Host offsets are the authoritative
    // partition state; the Tensor payload copied below is only its execution mirror.
    // Host offsets are mandatory at every executing partition-owning input boundary.
    virtual void forwardRowPartitionOffsets(
        std::optional<Tensor> featureInput,
        bool validationPass,
        RowPartitionDescriptor descriptor,
        uint32_t batchSize,
        std::vector<uint64_t> hostOffsets,
        std::optional<Thor::BatchSourceReference> sourceReference = std::nullopt) {
        forwardMaterializedInput(
            featureInput,
            validationPass,
            batchSize,
            std::move(sourceReference),
            descriptor,
            std::move(hostOffsets));
    }

    // Thor-managed physical row-partition carrier: the [B+1] offsets or the [1] active count. Its stamp writes this
    // batch's bytes into the carrier tensor itself (from the batch metadata ring, every carrier in one launch), so this
    // copies nothing and has no staging slots: it waits on carrierFilled (none when the bytes are already there in
    // this input's stream order), publishes the authoritative host partition on the carrier, and drives its consumers.
    virtual void forwardManagedRowPartitionCarrier(
        bool validationPass,
        RowPartitionDescriptor descriptor,
        uint32_t batchSize,
        std::vector<uint64_t> hostOffsets,
        std::optional<RowPartitionId> logicalRowPartitionId = std::nullopt,
        std::optional<Event> carrierFilled = std::nullopt) {
        THOR_THROW_IF_FALSE(!isPassThrough());
        THOR_THROW_IF_FALSE(!isDeviceLoad());
        THOR_THROW_IF_FALSE(!isDeviceReferenceLoad());
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        THOR_THROW_IF_FALSE(hostOffsets.size() == descriptor.getBatchSize() + 1);
        const TensorDescriptor carrier = featureOutput.value().getDescriptor();
        THOR_THROW_IF_FALSE(carrier == descriptor.getOffsetsDescriptor() ||
                            carrier == TensorDescriptor(descriptor.getOffsetsDataType(), {1}));
        if (carrierFilled.has_value()) stream.waitEvent(carrierFilled.value());
        const RowPartitionId rowPartitionId = logicalRowPartitionId.value_or(featureOutput.value().getTensorId());
        RowPartitionRuntime::publishHostState(featureOutput.value(), descriptor, rowPartitionId, std::move(hostOffsets));
        if (nextLayer.has_value()) nextLayer.value()->forward(featureOutput, validationPass, batchSize);
    }

    // Ordinary values input carrying authoritative host row-partition metadata.
    // The payload follows the normal NetworkInput path; only the metadata
    // publication is special and happens before downstream notification.
    virtual void forwardWithRowPartitionHostState(
        std::optional<Tensor> featureInput,
        bool validationPass,
        uint32_t batchSize,
        RowPartitionDescriptor descriptor,
        RowPartitionId logicalRowPartitionId,
        std::vector<uint64_t> hostOffsets,
        std::optional<Thor::BatchSourceReference> sourceReference = std::nullopt) {
        forwardMaterializedInput(
            featureInput,
            validationPass,
            batchSize,
            std::move(sourceReference),
            descriptor,
            std::move(hostOffsets),
            logicalRowPartitionId);
    }

    virtual void forwardRowPartitionOffsets(
        std::optional<Tensor> featureInput,
        bool validationPass,
        Event copyToSourceTensorFinished,
        RowPartitionDescriptor descriptor,
        uint32_t batchSize,
        std::vector<uint64_t> hostOffsets,
        std::optional<Thor::BatchSourceReference> sourceReference = std::nullopt) {
        if (isPassThrough() || isDeviceLoad()) {
            stream.waitEvent(copyToSourceTensorFinished);
        } else {
            loadStream.waitEvent(copyToSourceTensorFinished);
        }
        forwardRowPartitionOffsets(
            featureInput,
            validationPass,
            descriptor,
            batchSize,
            std::move(hostOffsets),
            std::move(sourceReference));
    }

   protected:
    // The network converts nothing at its inputs: an input of another type is the caller's to convert (or the graph's,
    // with a TypeConverter layer after a NetworkInput of the input's type).
    void requireContentDataType(DataType received) {
        if (received == contentDataType.value()) return;
        throw std::invalid_argument("NetworkInput '" + getName() + "' takes " +
                                    TensorDescriptor::getElementTypeName(contentDataType.value()) +
                                    " values and was given " + TensorDescriptor::getElementTypeName(received) +
                                    "; convert the input, or declare the NetworkInput in the input's type and "
                                    "add a TypeConverter layer after it");
    }

    // THOR_RAGGED_POISON_TAILS (RaggedTailPoison.h): the copied-in batch's values past its active ones are undefined;
    // fill them with all-ones bytes on this input's stream, after the copy and before any consumer is driven, so a
    // consumer that reads them without zeroing them first reads NaN rather than an earlier batch's values.
    void poisonInactiveValues(Tensor values, const RowPartitionDescriptor& descriptor, const std::vector<uint64_t>& hostOffsets) {
        if (hostOffsets.empty() || !raggedTailPoisonCovers(values.getDataType())) return;
        const uint64_t capacity = descriptor.getMaxTotalValues();
        const uint64_t active = hostOffsets.back();
        const uint64_t elements = values.getTotalNumElements();
        if (capacity == 0 || active >= capacity || elements % capacity != 0) return;
        const uint64_t elementsPerValue = elements / capacity;
        values.memsetElementsAsync(stream, static_cast<int8_t>(-1), active * elementsPerValue, (capacity - active) * elementsPerValue);
    }

    void forwardMaterializedInput(
        std::optional<Tensor> featureInput,
        bool validationPass,
        uint32_t batchSize,
        std::optional<Thor::BatchSourceReference> sourceReference,
        std::optional<RowPartitionDescriptor> rowPartitionDescriptor = std::nullopt,
        std::optional<std::vector<uint64_t>> rowPartitionHostOffsets = std::nullopt,
        std::optional<RowPartitionId> logicalRowPartitionId = std::nullopt) {
        const bool emitDiagnostics = layerSubmitDiagnosticsActive();
        const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        if (isPassThrough()) {
            validateOptionalForwardTensorMatchesPassThrough(featureInput);
        } else {
            THOR_THROW_IF_FALSE(!isDeviceReferenceLoad());
            THOR_THROW_IF_FALSE(contentDimensions.has_value() == featureInput.has_value());

            if (contentDimensions.has_value()) {
                THOR_THROW_IF_FALSE(featureInput.value().getDescriptor().getDimensions() == contentDimensions.value());
                requireContentDataType(featureInput.value().getDataType());
            }
        }

        const auto copyStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        uint64_t copyMicros = 0;
        std::optional<Tensor> downstreamFeatureOutput = featureOutput;
        if (contentDimensions.has_value() && !isPassThrough()) {
            THOR_THROW_IF_FALSE(featureOutput.has_value());
            if (isDeviceLoad()) {
                // Same-GPU materialized inputs copy directly into the statically
                // connected feature tensor. The source-resource event recorded
                // immediately after this copy lets its session slot recycle
                // independently of downstream network completion.
                THOR_THROW_IF_FALSE(featureInput.value().getPlacement() == networkPlacement);
                THOR_THROW_IF_FALSE(networkPlacement.getMemDevice() == TensorPlacement::MemDevices::GPU);
                if (sourceReference.has_value()) sourceReference->waitUntilReady(stream);
                featureOutput.value().copyFromAsync(featureInput.value(), stream);
                if (sourceReference.has_value()) sourceReference->recordConsumption(stream);
            } else {
                if (inputSlots.empty()) {
                    // Non-queued inference callers do not preallocate slots.
                    // Preserve that API while keeping queued-training
                    // allocations out of graph placement.
                    allocateInputSlots(1);
                }
                THOR_THROW_IF_FALSE(activeInputSlot < inputSlots.size());
                InputSlot &slot = inputSlots[activeInputSlot];
                THOR_THROW_IF_FALSE(slot.outputBuffer.has_value());

                // Only wait when reusing the same slot-local prefetch buffer.  Other
                // native-queued slots may upload into their own buffers while this
                // slot's previous buffer -> featureOutput copy is still pending on
                // the processing stream.
                loadStream.waitEvent(slot.outputBufferWritableEvent);

                // Copy into the slot-local prefetch buffer using the upload stream.
                if (sourceReference.has_value()) sourceReference->waitUntilReady(loadStream);
                slot.outputBuffer.value().copyFromAsync(featureInput.value(), loadStream);

                // The H2D copy completion is simultaneously the source-lifetime
                // boundary and the point the processing stream must wait for.
                // Reuse that one completion token instead of recording a second
                // outputBufferLoadedEvent at the exact same load-stream tail.
                if (sourceReference.has_value()) {
                    Event sourceConsumedEvent = sourceReference->recordConsumption(loadStream);
                    stream.waitEvent(sourceConsumedEvent);
                } else {
                    loadStream.putEvent(slot.outputBufferLoadedEvent);
                    stream.waitEvent(slot.outputBufferLoadedEvent);
                }

                // Copy from the slot-local prefetch buffer into the connected public
                // NetworkInput feature tensor.  The public feature tensor remains
                // single-address/statically connected to downstream layers, so this
                // ring only removes false dependencies on the staging buffer.
                featureOutput.value().copyFromAsync(slot.outputBuffer.value(), stream);
                stream.putEvent(slot.outputBufferWritableEvent);
            }
            if (!rowPartitionDescriptor.has_value())
                fillPartialBatchTail(batchSize);
        }
        if (rowPartitionDescriptor.has_value()) {
            THOR_THROW_IF_FALSE(contentDimensions.has_value());
            THOR_THROW_IF_FALSE(!isPassThrough());
            THOR_THROW_IF_FALSE(featureOutput.has_value());
            if (!rowPartitionHostOffsets.has_value()) {
                throw std::runtime_error(
                    "NetworkInput row-partition execution requires authoritative host offsets for the current batch.");
            }
            poisonInactiveValues(featureOutput.value(), rowPartitionDescriptor.value(), rowPartitionHostOffsets.value());
            const RowPartitionId rowPartitionId =
                logicalRowPartitionId.value_or(featureOutput.value().getTensorId());
            RowPartitionRuntime::publishHostState(
                featureOutput.value(),
                rowPartitionDescriptor.value(),
                rowPartitionId,
                std::move(rowPartitionHostOffsets.value()));
        } else {
            THOR_THROW_IF_FALSE(!rowPartitionHostOffsets.has_value());
            THOR_THROW_IF_FALSE(!logicalRowPartitionId.has_value());
        }
        if (!contentDimensions.has_value() && sourceReference.has_value()) {
            sourceReference->recordConsumption(stream);
        }
        if (emitDiagnostics) {
            copyMicros = layerSubmitDiagnosticElapsedMicros(copyStart, layerSubmitDiagnosticNow());
        }

        if (!nextLayer.has_value()) {
            if (emitDiagnostics) {
                emitLayerSubmitDiagnostic(
                    "network_input_forward",
                    layerSubmitDiagnosticLabel("NetworkInput", getId(), getName()),
                    getId(),
                    layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                    {{"copy_us", copyMicros}, {"downstream_us", 0}, {"has_content", contentDimensions.has_value() ? 1UL : 0UL}});
            }
            return;
        }

        const auto downstreamStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        nextLayer.value()->forward(downstreamFeatureOutput, validationPass, batchSize);
        const uint64_t downstreamMicros =
            emitDiagnostics ? layerSubmitDiagnosticElapsedMicros(downstreamStart, layerSubmitDiagnosticNow()) : 0;

        if (emitDiagnostics) {
            emitLayerSubmitDiagnostic(
                "network_input_forward",
                layerSubmitDiagnosticLabel("NetworkInput", getId(), getName()),
                getId(),
                layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                {{"copy_us", copyMicros}, {"downstream_us", downstreamMicros}, {"has_content", contentDimensions.has_value() ? 1UL : 0UL}});
        }
    }

   public:
    // Only called for input endpoints configured for reference-valued batch fields.
    // The small reference value is retained in the selected NetworkInput ring slot;
    // its materializer writes directly into the statically connected featureOutput.
    virtual void forward(const Thor::DeviceBatchReference& deviceBatchReference,
                         bool validationPass,
                         uint32_t validExampleCount) {
        forward(
            deviceBatchReference,
            validationPass,
            validExampleCount,
            std::nullopt);
    }

    virtual void forward(
        const Thor::DeviceBatchReference& deviceBatchReference,
        bool validationPass,
        uint32_t validExampleCount,
        std::optional<Thor::BatchSourceReference> sourceReference) {
        forwardDeviceReference(deviceBatchReference, validationPass, validExampleCount, std::move(sourceReference));
    }

    // The packed values of a partition-owning ragged input: the materializer writes them into featureOutput, and the
    // batch's authoritative host partition is published on it before any consumer is driven.
    virtual void forwardWithRowPartitionHostState(
        const Thor::DeviceBatchReference& deviceBatchReference,
        bool validationPass,
        uint32_t validExampleCount,
        RowPartitionDescriptor descriptor,
        RowPartitionId logicalRowPartitionId,
        std::vector<uint64_t> hostOffsets,
        std::optional<Thor::BatchSourceReference> sourceReference = std::nullopt) {
        forwardDeviceReference(deviceBatchReference,
                               validationPass,
                               validExampleCount,
                               std::move(sourceReference),
                               descriptor,
                               std::move(hostOffsets),
                               logicalRowPartitionId);
    }

   protected:
    // rowPartitionDescriptor, rowPartitionHostOffsets and logicalRowPartitionId: all three, or none.
    void forwardDeviceReference(
        const Thor::DeviceBatchReference& deviceBatchReference,
        bool validationPass,
        uint32_t validExampleCount,
        std::optional<Thor::BatchSourceReference> sourceReference,
        std::optional<RowPartitionDescriptor> rowPartitionDescriptor = std::nullopt,
        std::optional<std::vector<uint64_t>> rowPartitionHostOffsets = std::nullopt,
        std::optional<RowPartitionId> logicalRowPartitionId = std::nullopt) {
        THOR_THROW_IF_FALSE(rowPartitionDescriptor.has_value() == rowPartitionHostOffsets.has_value());
        THOR_THROW_IF_FALSE(rowPartitionDescriptor.has_value() == logicalRowPartitionId.has_value());
        THOR_THROW_IF_FALSE(isDeviceReferenceLoad());
        THOR_THROW_IF_FALSE(deviceBatchReference.isInitialized());
        THOR_THROW_IF_FALSE(contentDimensions.has_value());
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        requireContentDataType(deviceBatchReference.getOutputDescriptor().getDataType());
        THOR_THROW_IF_FALSE(deviceBatchReference.getOutputDescriptor() == featureOutput.value().getDescriptor());
        THOR_THROW_IF_FALSE(deviceBatchReference.getOutputPlacement() == networkPlacement);
        THOR_THROW_IF_FALSE(validExampleCount >= 1);
        THOR_THROW_IF_FALSE(validExampleCount <= deviceBatchReference.getBatchCapacity());

        const bool emitDiagnostics = layerSubmitDiagnosticsActive();
        const auto totalStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        const auto materializeStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();

        if (inputSlots.empty()) {
            // Synchronous callers retain the existing lazy slot-zero behavior.
            allocateInputSlots(1);
        }
        THOR_THROW_IF_FALSE(activeInputSlot < inputSlots.size());
        InputSlot& slot = inputSlots[activeInputSlot];
        THOR_THROW_IF_FALSE(!slot.outputBuffer.has_value());
        slot.deviceBatchReference = deviceBatchReference;
        if (sourceReference.has_value()) sourceReference->waitUntilReady(stream);

        // A device reference may identify a compact source whose repeated
        // reads have an active persisting-L2 lease. NetworkInput owns the
        // processing stream, so this is the boundary where the descriptive
        // batch hint becomes a CUDA stream access-policy window. Applying or
        // clearing the hint is deliberately best-effort: L2 persistence is a
        // performance optimization and must never make materialization fail.
        const std::optional<Thor::DeviceBatchAccessPolicy> accessPolicy =
            slot.deviceBatchReference.value().getAccessPolicy();
        if (accessPolicy.has_value() &&
            accessPolicy->deviceNum == stream.getGpuNum()) {
            const ThorImplementation::PersistingL2OperationResult result =
                stream.trySetPersistingL2AccessPolicyWindow(
                    accessPolicy->base,
                    accessPolicy->bytes,
                    accessPolicy->persistingHitRatio,
                    accessPolicy->tensorId,
                    accessPolicy->generation);
            if (!result.succeeded()) {
                // Do not leave a previously configured window active when a
                // new hint cannot be applied. Stream caches successful set/clear
                // state, so steady-state batches do not issue CUDA attribute calls.
                (void)stream.tryClearPersistingL2AccessPolicyWindow();
            }
        } else {
            (void)stream.tryClearPersistingL2AccessPolicyWindow();
        }

        slot.deviceBatchReference.value().enqueueMaterialization(featureOutput.value(), stream);
        if (sourceReference.has_value()) sourceReference->recordConsumption(stream);
        if (rowPartitionDescriptor.has_value()) {
            poisonInactiveValues(featureOutput.value(), rowPartitionDescriptor.value(), rowPartitionHostOffsets.value());
            RowPartitionRuntime::publishHostState(featureOutput.value(),
                                                  rowPartitionDescriptor.value(),
                                                  logicalRowPartitionId.value(),
                                                  std::move(rowPartitionHostOffsets.value()));
        } else {
            fillPartialBatchTail(validExampleCount);
        }

        const uint64_t materializeMicros =
            emitDiagnostics ? layerSubmitDiagnosticElapsedMicros(materializeStart, layerSubmitDiagnosticNow()) : 0;

        if (!nextLayer.has_value()) {
            if (emitDiagnostics) {
                emitLayerSubmitDiagnostic(
                    "network_input_forward_reference",
                    layerSubmitDiagnosticLabel("NetworkInput", getId(), getName()),
                    getId(),
                    layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                    {{"materialize_us", materializeMicros}, {"downstream_us", 0}, {"has_content", 1UL}});
            }
            return;
        }

        const auto downstreamStart = emitDiagnostics ? layerSubmitDiagnosticNow() : LayerSubmitDiagnosticTimePoint();
        nextLayer.value()->forward(featureOutput, validationPass, validExampleCount);
        const uint64_t downstreamMicros =
            emitDiagnostics ? layerSubmitDiagnosticElapsedMicros(downstreamStart, layerSubmitDiagnosticNow()) : 0;

        if (emitDiagnostics) {
            emitLayerSubmitDiagnostic(
                "network_input_forward_reference",
                layerSubmitDiagnosticLabel("NetworkInput", getId(), getName()),
                getId(),
                layerSubmitDiagnosticElapsedMicros(totalStart, layerSubmitDiagnosticNow()),
                {{"materialize_us", materializeMicros}, {"downstream_us", downstreamMicros}, {"has_content", 1UL}});
        }
    }

   public:
    void backward(std::optional<Tensor> incomingErrorInput, uint32_t batchSize = 0) override {
        if (!isPassThrough()) {
            return;
        }
        if (!incomingErrorInput.has_value()) {
            return;
        }
        if (errorInput.has_value()) {
            THOR_THROW_IF_FALSE(incomingErrorInput.value() == errorInput.value());
        }
        if (!previousLayer.has_value() || !errorOutput.has_value()) {
            return;
        }
        previousLayer.value()->backward(errorOutput, batchSize);
    }

   protected:
    struct InputSlot {
        std::optional<Tensor> outputBuffer;
        std::optional<Thor::DeviceBatchReference> deviceBatchReference;
        Event outputBufferLoadedEvent;
        Event outputBufferWritableEvent;
    };

    void initializeInputSlotZero() {
        THOR_THROW_IF_FALSE(!isPassThrough());
        THOR_THROW_IF_FALSE(!isDeviceLoad());
        THOR_THROW_IF_FALSE(featureOutput.has_value() == contentDimensions.has_value());
        if (!contentDimensions.has_value()) {
            return;
        }
        THOR_THROW_IF_FALSE(inputSlots.empty());
        InputSlot slot;
        if (isDeviceReferenceLoad()) {
            // The slot retains only the small type-erased reference.  Its
            // materializer writes directly into featureOutput on stream.
            slot.outputBuffer = std::nullopt;
        } else {
            slot.outputBuffer = createFeatureOutputTensor();
            // Pre-initialize and record the slot-local events so the hot path never
            // allocates Events and first use can wait on already-complete events.
            loadStream.putEvent(slot.outputBufferLoadedEvent);
            loadStream.putEvent(slot.outputBufferWritableEvent);
        }
        inputSlots.push_back(slot);
    }

    void requireInputSlot(uint32_t slotIndex) const {
        if (!contentDimensions.has_value()) {
            return;
        }
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        THOR_THROW_IF_FALSE(slotIndex < inputSlots.size());
    }

    void configurePassThroughSource(std::optional<Tensor> sourceTensor) {
        THOR_THROW_IF_FALSE(isPassThrough());
        THOR_THROW_IF_FALSE(contentDimensions.has_value() == sourceTensor.has_value());
        if (!sourceTensor.has_value()) {
            featureInput = std::nullopt;
            featureOutput = std::nullopt;
            return;
        }

        const TensorDescriptor expectedDescriptor(contentDataType.value(), contentDimensions.value());
        THOR_THROW_IF_FALSE(sourceTensor.value().getDescriptor() == expectedDescriptor);
        THOR_THROW_IF_FALSE(sourceTensor.value().getPlacement() == networkPlacement);
        featureInput = sourceTensor;
        featureOutput = sourceTensor;
    }

    void validateOptionalForwardTensorMatchesPassThrough(std::optional<Tensor> suppliedTensor) const {
        THOR_THROW_IF_FALSE(featureOutput.has_value() == contentDimensions.has_value());
        if (!contentDimensions.has_value()) {
            THOR_THROW_IF_FALSE(!suppliedTensor.has_value());
            return;
        }
        if (suppliedTensor.has_value()) {
            THOR_THROW_IF_FALSE(suppliedTensor.value() == featureOutput.value());
        }
    }

    void allocateInputSlots(uint32_t numSlots) {
        THOR_THROW_IF_FALSE(!isPassThrough());
        THOR_THROW_IF_FALSE(!isDeviceLoad());
        THOR_THROW_IF_FALSE(contentDimensions.has_value());
        THOR_THROW_IF_FALSE(featureOutput.has_value());
        THOR_THROW_IF_FALSE(numSlots >= 1);

        if (inputSlots.empty()) {
            initializeInputSlotZero();
        }

        while (inputSlots.size() < numSlots) {
            InputSlot slot;
            if (isDeviceReferenceLoad()) {
                slot.outputBuffer = std::nullopt;
            } else {
                slot.outputBuffer = createFeatureOutputTensor();
                // Eagerly allocate/reuse-initialize the events as well as the tensor.
                loadStream.putEvent(slot.outputBufferLoadedEvent);
                loadStream.putEvent(slot.outputBufferWritableEvent);
            }
            inputSlots.push_back(slot);
        }
    }

    std::optional<std::vector<unsigned long>> contentDimensions;
    TensorPlacement networkPlacement;
    std::optional<DataType> contentDataType;

    uint32_t activeInputSlot = 0;
    std::vector<InputSlot> inputSlots;
    Stream loadStream;
    Mode mode = Mode::ExternalLoad;
    bool partialBatchTailFill = false;

    // validExampleCount 0 means a full batch.
    void fillPartialBatchTail(uint32_t validExampleCount) {
        if (!partialBatchTailFill || validExampleCount == 0 || !featureOutput.has_value())
            return;
        Tensor output = featureOutput.value();
        if (output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU)
            return;
        if (validExampleCount >= output.getDimensions().front())
            return;
        replicateLastValidBatchRow(output, validExampleCount, stream);
    }
    uint64_t logicalByteCountForward(uint64_t validExampleCount) override {
        (void)validExampleCount;
        return 0;
    }
    uint64_t logicalByteCountBackward(uint64_t validExampleCount) override {
        (void)validExampleCount;
        return 0;
    }

};

}  // namespace ThorImplementation

#pragma once
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Data/BatchFieldSource.h"
#include "DeepLearning/Api/Parameter/BoundParameter.h"
#include "DeepLearning/Api/Parameter/ParameterReference.h"
#include "DeepLearning/Implementation/Tensor/RaggedTensor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/TarFile/TarWriter.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ThorImplementation {
class DeviceStartupGuard;
}

namespace Thor {

using InferenceOutputValue = std::variant<ThorImplementation::Tensor, ThorImplementation::RaggedTensor>;

/**
 * A placed network owns one or more independent physical stamps. Submission methods do
 * not serialize host access to a stamp: callers must not submit concurrently to the same
 * stampIndex from multiple host threads. Each submission may use multiple asynchronous
 * CUDA streams internally. Different stamps may be scheduled independently, while
 * placement-wide operations document their stronger coordination requirements separately.
 */
class PlacedNetwork {
   public:
    // Deep-copy the network; steal stamps from caller's lvalue vector
    PlacedNetwork(const std::string& networkName, const Network& network, std::vector<ThorImplementation::StampedNetwork>& initialStamps)
        : networkName(networkName), network(network), stampedNetworks(std::exchange(initialStamps, {})) {
        // FIXME: Make a Network deep copy constructor
        THOR_THROW_IF_FALSE(stampedNetworks.size() >= 1);
    }

    ~PlacedNetwork();

    // Deep-copy the network; move the rvalue
    PlacedNetwork(const Network& network, std::vector<ThorImplementation::StampedNetwork>&& initialStamps)
        : network(network), stampedNetworks(std::move(initialStamps)) {
        THOR_THROW_IF_FALSE(stampedNetworks.size() >= 1);
    }

    void save(const std::string& directory, bool overwrite, bool saveOptimizerState);

    /**
     * Records synchronization events for every physical layer in every stamp.
     * Synchronizing every returned event guarantees that all work enqueued for
     * this placed network before the call has completed. Callers must prevent
     * concurrent batch submission while taking this synchronization snapshot.
     */
    std::vector<Event> getSynchronizeEvents() const;

    /**
     * Waits for all work already enqueued for this placed network without
     * draining unrelated work on the same CUDA devices.
     */
    void synchronize() const;

    // Changes transient training execution policy without changing configured
    // dropout rates or serialized architecture. This synchronizes all work
    // already submitted by the placement before switching modes. Callers must
    // prevent concurrent batch submission while this method executes.
    void setTrainingDropoutEnabled(bool enabled);
    [[nodiscard]] bool isTrainingDropoutEnabled() const;
    [[nodiscard]] uint32_t getNumTrainingDropoutControllableLayers() const;

    /**
     * Deterministically release this placement's physical GPU graph and its
     * startup-residency lease while the PlacedNetwork object may still have
     * other shared owners. The operation is idempotent.
     *
     * Callers must prevent concurrent submission. Work already submitted by
     * this placement is synchronized without draining unrelated device work.
     */
    void releaseGpuResources();

    // Broad fallback retained for explicit callers that truly require a
    // device-wide barrier, including work outside the physical layer hierarchy.
    // Training startup/retry cleanup does not use it.
    void synchronizeDevices() const;

    // Dense-only compatibility surface. Networks with logical RaggedNetworkInput
    // boundaries must use Batch so values and row-partition structure remain atomic.
    std::map<std::string, ThorImplementation::Tensor> infer(std::map<std::string, ThorImplementation::Tensor> batchInputs,
                                                            uint64_t stampIndex = 0);
    std::map<std::string, ThorImplementation::Tensor> infer(const Batch& batchInputs, uint64_t stampIndex = 0);
    std::map<std::string, InferenceOutputValue> inferLogical(const Batch& batchInputs, uint64_t stampIndex = 0);
    // The Tensor-map submit overloads are dense-only compatibility surfaces.
    // Use Batch for any network with RaggedNetworkInput boundaries.
    Event submitBatch(uint64_t stampIndex,
                      std::map<std::string, ThorImplementation::Tensor> batchInputs,
                      std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                      std::map<std::string, Event>& outputReadyEvents,
                      bool isInferenceOnly,
                      Event* reusableProcessingFinishedEvent = nullptr,
                      bool waitForOutputsOnProcessingStream = true,
                      ThorImplementation::BatchSubmissionTiming* submitTiming = nullptr,
                      std::optional<uint32_t> outputSlotIndex = std::nullopt);
    Event submitBatch(uint64_t stampIndex,
                      std::map<std::string, ThorImplementation::Tensor> batchInputs,
                      const std::map<std::string, Event>& inputReadyEvents,
                      std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                      std::map<std::string, Event>& outputReadyEvents,
                      bool isInferenceOnly,
                      Event* reusableProcessingFinishedEvent = nullptr,
                      bool waitForOutputsOnProcessingStream = true,
                      ThorImplementation::BatchSubmissionTiming* submitTiming = nullptr,
                      std::optional<uint32_t> outputSlotIndex = std::nullopt);
    Event submitBatch(uint64_t stampIndex,
                      std::map<std::string, ThorImplementation::Tensor> batchInputs,
                      std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                      std::map<std::string, Event>& outputReadyEvents,
                      bool isInferenceOnly,
                      const std::vector<Tensor>& activeTrainingLossRoots,
                      Event* reusableProcessingFinishedEvent = nullptr,
                      bool waitForOutputsOnProcessingStream = true,
                      ThorImplementation::BatchSubmissionTiming* submitTiming = nullptr,
                      std::optional<uint32_t> outputSlotIndex = std::nullopt);
    Event submitBatch(uint64_t stampIndex,
                      const Batch& batchInputs,
                      std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                      std::map<std::string, Event>& outputReadyEvents,
                      bool isInferenceOnly,
                      Event* reusableProcessingFinishedEvent = nullptr,
                      bool waitForOutputsOnProcessingStream = true,
                      ThorImplementation::BatchSubmissionTiming* submitTiming = nullptr,
                      std::optional<uint32_t> outputSlotIndex = std::nullopt);
    Event submitBatch(uint64_t stampIndex,
                      const Batch& batchInputs,
                      std::map<std::string, ThorImplementation::Tensor>& batchOutputs,
                      std::map<std::string, Event>& outputReadyEvents,
                      bool isInferenceOnly,
                      const std::vector<Tensor>& activeTrainingLossRoots,
                      Event* reusableProcessingFinishedEvent = nullptr,
                      bool waitForOutputsOnProcessingStream = true,
                      ThorImplementation::BatchSubmissionTiming* submitTiming = nullptr,
                      std::optional<uint32_t> outputSlotIndex = std::nullopt);
    std::vector<uint64_t> getActiveTrainingRawLossOriginalIdsForDebug(uint64_t stampIndex = 0) const;

    void extendOutputWritableEvents(uint64_t stampIndex, Event event, std::optional<uint32_t> outputSlotIndex = std::nullopt);
    [[nodiscard]] std::map<std::string, ThorImplementation::MetricBatchStatisticTensors>
    getMetricBatchStatisticTensorsForSlot(uint64_t stampIndex, uint32_t slotIndex) const;
    void extendMetricStatisticWritableEvents(uint64_t stampIndex,
                                             Event event,
                                             std::optional<uint32_t> outputSlotIndex = std::nullopt);

    /**
     * Configures each physical NetworkInput from the effective batch-session
     * value kind resolved through the executable plan's input bindings.
     * Same-GPU materialized tensors use direct device loading. Device references
     * use a staging ring of reference descriptors and materialize directly into
     * featureOutput. Unknown/materialized placements use tensor staging.
     */
    void configureBatchInputSources(
        const std::map<std::string, BatchFieldSourceDescription> &sourcesByNetworkInput);
    void configureBatchInputPlacements(
        const std::map<std::string, std::optional<ThorImplementation::TensorPlacement>> &placementsByNetworkInput);
    void preallocateInputSlots(uint32_t numSlots);
    void preallocateOutputSlots(uint32_t numSlots);

    // Copy parameter storage (and optimizer-owned tensor state when present)
    // from a previous placement of the same API network.  This lets Trainer.fit
    // rebuild a fresh physical graph after phase mutations without resetting
    // learned weights.
    void copyTrainingStateFrom(PlacedNetwork& source);

    // Copy parameter/optimizer state for layers that share a stable clone-source
    // identity.  This is used by composed phase graphs, where fresh placement may
    // introduce new API layer ids while preserving phase/source-layer identity.
    // No ordinal/type/name fallback is used because phase handoff must prove the
    // exact intended parameter identity.
    void copyMatchingTrainingStateFrom(PlacedNetwork& source);

    // Load parameter/optimizer state directly from a saved artifact produced by
    // the same reconstructed API graph. Matching uses stable serialized layer
    // position plus parameter name, with layer type/version and tensor-size
    // compatibility checks, so process-global API layer ids need not match.
    void loadTrainingStateFromSameNetworkArtifact(const std::string& artifactDirectory, const std::string& artifactNetworkName);

    // Load matching parameter/optimizer state directly from a saved artifact into
    // this already-placed network.  Unlike copyMatchingTrainingStateFrom(), this
    // does not place the saved source network, so phase handoff does not require
    // old/new/source GPU residency overlap.  Matching requires clone-source
    // identity; artifacts without that metadata are rejected rather than guessed.
    void loadMatchingTrainingStateFromArtifact(const std::string& artifactDirectory, const std::string& artifactNetworkName);

    uint64_t getNumStamps() { return stampedNetworks.size(); }
    ThorImplementation::StampedNetwork& getStampedNetwork(uint64_t i) {
        THOR_THROW_IF_FALSE(i < stampedNetworks.size());
        return stampedNetworks[i];
    }
    virtual std::string getNetworkName() { return networkName; }
    uint32_t getNumTrainableLayers() { return network.getNumTrainableLayers(); }
    [[nodiscard]] std::vector<ThorImplementation::PartialBatchIncompatibility>
    getPartialBatchIncompatibilities();
    std::vector<ParameterReference> getTrainableParameterReferences(bool trainingEnabledOnly = true);

    BoundParameter resolveParameterReference(const ParameterReference& parameterReference);
    std::vector<BoundParameter> resolveParameterReferences(const std::vector<ParameterReference>& parameterReferences);

    bool hasApiTensor(const Tensor& tensor);
    Tensor resolveApiTensor(const Tensor& tensor);
    std::vector<Tensor> resolveApiTensors(const std::vector<Tensor>& tensors);

    bool hasNetworkInput(const std::string& name);
    std::vector<std::string> getNetworkInputNames(uint64_t stampIndex = 0);

   private:
    friend class ThorImplementation::DeviceStartupGuard;

    // Opaque implementation-owned lifetime token. It is reset only after this
    // placement has released its GPU tensors so waiting model startups observe
    // the actual memory-release boundary.
    std::shared_ptr<void> deviceModelResidencyLease = nullptr;

   protected:
    // Sets the stamp's losses up for one training batch: requestedRoots == nullptr means all of the network's loss
    // roots. When the stamp's AppliedTrainingLossRoots record shows the same request already applied, nothing is
    // resolved or changed (the network does not change after placement).
    void applyTrainingLossRoots(uint64_t stampIndex,
                                const std::vector<Tensor>* requestedRoots,
                                ThorImplementation::BatchSubmissionTiming* submitTiming);

    std::string networkName;
    Thor::Network network;
    std::vector<ThorImplementation::StampedNetwork> stampedNetworks;

    std::shared_ptr<thor_file::TarWriter> archiveWriter = nullptr;
};

}  // namespace Thor

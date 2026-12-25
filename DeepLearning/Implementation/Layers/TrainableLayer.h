#pragma once

#include <optional>
#include <unordered_set>
#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Layers/Layer.h"
#include "DeepLearning/Implementation/Layers/LatestProducerCompletionJoin.h"
#include "DeepLearning/Implementation/Layers/MultiConnectionLayer.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Parameter/Parameterizable.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"

namespace ThorImplementation {

/**
 *  Simplifying assumptions for this round:
 *     1. A layer is stamped only once.
 *         If there were more than one stamp, I would have to accumulate into a master gradient and then distribute the weights.
 */
// : public MultiConnectionLayer
class TrainableLayer : public MultiConnectionLayer, public Parameterizable {
   public:
    ~TrainableLayer() override = default;

    // All real stamped id's will have positive values
    TrainableLayer(const TensorPlacement &placement, bool inferenceOnly, int64_t stampedId = -1)
        : placement(placement), stampedId(stampedId) {
        setConstructForInferenceOnly(inferenceOnly);
    }

    void setOptimizer(const std::string &parameterName, const std::shared_ptr<Optimizer> &optimizer) {
        THOR_THROW_IF_FALSE(parameterIndexByName.contains(parameterName));
        parameters[parameterIndexByName[parameterName]]->setOptimizer(optimizer);
    }
    void compileImpl() override {
        // MultiConnectionLayer::compileImpl();

        // Ensure state is clear
        isStartOfForward = true;
        isStartOfBackward = false;
        numBackwardConnectionsMade = 0;
        errorOutHasBeenComputedEvents.clear();
        if (errorInputReadyEvents.size() < streams.size()) {
            errorInputReadyEvents.resize(streams.size());
        }
        if (errorInputLastReadEvents.size() < streams.size()) {
            errorInputLastReadEvents.resize(streams.size());
        }
        weightsAreUpToDateEventValid = false;
        // It is assumed gradient update streams are best distributed via round-robin on first compile,
        // so once one is assigned, never clear it.

        std::unordered_set<uint64_t> dataStreamsSet;
        uniqueDataStreams.clear();
        for (Stream &dataStream : streams) {
            uint64_t dataStreamId = dataStream.getId();
            auto [it, inserted] = dataStreamsSet.insert(dataStreamId);
            if (inserted) {
                // first time seeing this stream
                uniqueDataStreams.push_back(dataStream);
            }
        }

        // Compile happens after all inputs and outputs are connected
        std::optional<Tensor> aFeatureInput = getFirstPresentTensor(featureInputs);
        THOR_THROW_IF_FALSE(aFeatureInput.has_value());
        THOR_THROW_IF_FALSE(aFeatureInput.value().getPlacement() == placement);

        refreshNumBackwardConnectionsFromCurrentErrorInputs();
        attachGradientUpdateStream();
    }

    void cleanup() override {
        errorOutHasBeenComputedEvents.clear();
        errorInputReadyEvents.clear();
        errorInputLastReadEvents.clear();
        weightsAreUpToDateEvent = Event();
        weightsAreUpToDateEventValid = false;
        MultiConnectionLayer::cleanup();
    }

    void replaceErrorInput(std::optional<Tensor> oldErrorInput, std::optional<Tensor> newErrorInput) override {
        MultiConnectionLayer::replaceErrorInput(oldErrorInput, newErrorInput);

        // Dynamic active-loss-root pruning can remove a downstream gradient edge after compile.
        // TrainableLayer uses numBackwardConnections to decide when all gradients for the
        // current batch have arrived and when it may apply the optimizer update.  If this
        // count remains at the compile-time value, the layer waits forever for the pruned
        // branch and the next forward observes stale weights.
        refreshNumBackwardConnectionsFromCurrentErrorInputs();
    }

    // Backward tensor pool. A connection's error input is read in its backward, on the data stream and on the
    // gradient-update stream (parameter gradients), and the data stream waits for both before the upstream layers'
    // backward (for a pooled input, see backward()). That holds only where this layer passes a gradient upstream.
    bool readsErrorInputOnlyBeforeUpstreamBackward(const Tensor &errorInput) const override {
        for (size_t flat = 0; flat < errorInputs.size(); ++flat) {
            if (!errorInputs[flat].has_value() || errorInputs[flat].value() != errorInput)
                continue;
            return flat < errorOutputs.size() && errorOutputs[flat].has_value() &&
                   errorOutputs[flat].value() != errorInput && flat < previousLayers.size() &&
                   previousLayers[flat].has_value();
        }
        return false;
    }

    void errorInputIsPooled(const Tensor &errorInput) override { pooledErrorInputIds.insert(errorInput.getTensorId()); }

    // Each connection runs its own backward.
    uint32_t backwardUnitOfErrorInput(const Tensor &errorInput) const override {
        for (uint32_t flat = 0; flat < errorInputs.size(); ++flat)
            if (errorInputs[flat].has_value() && errorInputs[flat].value() == errorInput)
                return flat;
        THOR_THROW_IF_FALSE(false);
        return 0;
    }
    uint32_t backwardUnitOfErrorOutput(const Tensor &errorOutput) const override {
        for (uint32_t flat = 0; flat < errorOutputs.size(); ++flat)
            if (errorOutputs[flat].has_value() && errorOutputs[flat].value() == errorOutput)
                return flat;
        THOR_THROW_IF_FALSE(false);
        return 0;
    }

    bool canReplaceErrorOutput() const override { return true; }

    bool replaceErrorOutput(const Tensor &oldErrorOutput, const Tensor &newErrorOutput) override {
        THOR_THROW_IF_FALSE(!isCompiled());
        THOR_THROW_IF_FALSE(oldErrorOutput.getDescriptor() == newErrorOutput.getDescriptor());
        THOR_THROW_IF_FALSE(oldErrorOutput.getPlacement() == newErrorOutput.getPlacement());
        for (size_t flat = 0; flat < errorOutputs.size(); ++flat) {
            if (!errorOutputs[flat].has_value() || errorOutputs[flat].value() != oldErrorOutput)
                continue;
            if (previousLayers[flat].has_value())
                previousLayers[flat].value()->replaceErrorInput(oldErrorOutput, newErrorOutput);
            errorOutputs[flat] = newErrorOutput;
            return true;
        }
        return false;
    }

   private:
    void refreshNumBackwardConnectionsFromCurrentErrorInputs() {
        numBackwardConnections = 0;
        for (const auto &errorInput : errorInputs) {
            if (errorInput.has_value())
                numBackwardConnections += 1;
        }
    }

    class UnsupportedBackwardImplementation : public std::logic_error {
       public:
        explicit UnsupportedBackwardImplementation(const std::string &message) : std::logic_error(message) {}
    };

    struct BackwardRequirements {
        bool needsInputGradient = false;
        bool needsParameterGradients = false;

        [[nodiscard]] bool needsAnyWork() const { return needsInputGradient || needsParameterGradients; }
    };

   public:
    void forward(std::optional<Tensor> featureInput, bool isValidation, uint32_t batchSize = 0) override {
        THOR_THROW_IF_FALSE(running);

        unsigned int connectionNumber = 0;
        for (; connectionNumber < featureInputs.size(); ++connectionNumber) {
            if (featureInputs[connectionNumber].has_value() && featureInput.value() == featureInputs[connectionNumber].value())
                break;
        }
        THOR_THROW_IF_FALSE(connectionNumber != featureInputs.size());

        if (isStartOfForward) {
            if (weightsAreUpToDateEventValid) {
                THOR_THROW_IF_FALSE(gradientUpdateStream.has_value());
                for (const Stream &dataStream : uniqueDataStreams) {
                    // External data streams must block forward until the gradient stream is done updating weights.
                    // If a data stream aliases the gradient stream, stream ordering already provides the dependency.
                    if (dataStream != gradientUpdateStream.value())
                        dataStream.waitEvent(weightsAreUpToDateEvent);
                }
            }
            weightsAreUpToDateEventValid = false;
            isStartOfForward = false;
            isStartOfBackward = true;
        }

        // Compute feature output on the data stream
        computeFeatureOut(connectionNumber);

        if (!nextLayers[connectionNumber].has_value())
            return;

        // Expecting to get tail-recursion optimization of -O3 so that stack space does not build up here.
        nextLayers[connectionNumber].value()->forward(featureOutputs[connectionNumber], isValidation, batchSize);
    }

    void backward(std::optional<Tensor> errorInput, uint32_t batchSize = 0) override {
        THOR_THROW_IF_FALSE(running);
        THOR_THROW_IF_FALSE(errorInput.has_value());

        unsigned int connectionNumber = 0;
        for (; connectionNumber < errorInputs.size(); ++connectionNumber) {
            if (errorInputs[connectionNumber].has_value() && errorInput.value() == errorInputs[connectionNumber].value())
                break;
        }
        THOR_THROW_IF_FALSE(connectionNumber != errorInputs.size());

        const BackwardRequirements requirements = backwardRequirements(connectionNumber);

        bool clearGradientFirst = false;
        if (isStartOfBackward) {
            clearGradientFirst = true;
            isStartOfBackward = false;
        }

        // Record the point at which the incoming error tensor is ready on the data stream.
        // Parameter-gradient work can then run on the gradient stream without racing the
        // downstream producer of errorInput.
        Event* errorInputReadyEvent = nullptr;
        if (requirements.needsAnyWork() && gradientUpdateStream.has_value() &&
            streams[connectionNumber] != gradientUpdateStream.value()) {
            THOR_THROW_IF_FALSE(connectionNumber < errorInputReadyEvents.size());
            streams[connectionNumber].putEvent(errorInputReadyEvents[connectionNumber]);
            errorInputReadyEvent = &errorInputReadyEvents[connectionNumber];
        }

        std::optional<detail::ProducerCompletionEvent> inputGradientReadyEvent = std::nullopt;
        if (requirements.needsAnyWork()) {
            if (backwardGradientMode == BackwardGradientMode::Unknown && usesFusedBackwardImplementation()) {
                backwardGradientMode = BackwardGradientMode::Fused;
            }

            if (backwardGradientMode != BackwardGradientMode::Fused) {
                try {
                    if (requirements.needsInputGradient) {
                        inputGradientReadyEvent = computeErrorOut(connectionNumber);
                    }

                    if (requirements.needsParameterGradients) {
                        if (gradientUpdateStream.has_value() && errorInputReadyEvent != nullptr) {
                            gradientUpdateStream.value().waitEvent(*errorInputReadyEvent);
                        }
                        accumulateWeightsGradient(connectionNumber, clearGradientFirst);
                    }

                    backwardGradientMode = BackwardGradientMode::Unfused;
                } catch (const UnsupportedBackwardImplementation &) {
                    // No upstream consumer has run yet, so a fused implementation may safely
                    // replace the unsupported split implementation for this connection.
                    inputGradientReadyEvent.reset();
                    backwardGradientMode = BackwardGradientMode::Fused;
                }
            }

            if (backwardGradientMode == BackwardGradientMode::Fused) {
                try {
                    if (gradientUpdateStream.has_value() && errorInputReadyEvent != nullptr) {
                        gradientUpdateStream.value().waitEvent(*errorInputReadyEvent);
                    }

                    inputGradientReadyEvent =
                        computeErrorOutAccumulateWeightsGradienFused(connectionNumber, clearGradientFirst);
                } catch (const UnsupportedBackwardImplementation &) {
                    throw std::runtime_error(
                        getLayerType() +
                        " must implement either:\n"
                        "  (1) the required subset of computeErrorOut(...) and accumulateWeightsGradient(...)\n"
                        "or\n"
                        "  (2) computeErrorOutAccumulateWeightsGradienFused(...).\n");
                }
            }

            // A pooled error input: an upstream layer's backward may write its buffer, so the data stream (which
            // upstream backward is ordered after) waits for any read of it on the gradient-update stream.
            if (gradientUpdateStream.has_value() && streams[connectionNumber] != gradientUpdateStream.value() &&
                pooledErrorInputIds.contains(errorInputs[connectionNumber].value().getTensorId())) {
                THOR_THROW_IF_FALSE(connectionNumber < errorInputLastReadEvents.size());
                gradientUpdateStream.value().putEvent(errorInputLastReadEvents[connectionNumber]);
                streams[connectionNumber].waitEvent(errorInputLastReadEvents[connectionNumber]);
            }

            if (requirements.needsInputGradient && inputGradientReadyEvent.has_value()) {
                // A fused implementation may produce dx on the gradient-update stream. The
                // completion carries its producer stream explicitly so publication back to the
                // connection data stream can elide the same-stream case without guessing from
                // the implementation mode.
                const detail::ProducerCompletionEvent& completion = inputGradientReadyEvent.value();
                if (streams[connectionNumber].getId() != completion.producerStreamId)
                    streams[connectionNumber].waitEvent(completion.completionEvent);
                errorOutHasBeenComputedEvents.push_back(completion);
            }
        }

        numBackwardConnectionsMade += 1;
        bool gradientComplete = false;
        if (numBackwardConnectionsMade == numBackwardConnections) {
            gradientComplete = true;
            numBackwardConnectionsMade = 0;
        }
        THOR_THROW_IF_FALSE(numBackwardConnectionsMade < numBackwardConnections);

        if (gradientComplete) {
            weightsAreUpToDateEventValid = false;

            // Weights cannot be updated until every requested input gradient that reads the
            // old weights has completed.
            if (gradientUpdateStream.has_value() && shouldApplyParameterUpdatesForBatch(batchSize)) {
                detail::waitForLatestCompletionPerProducerStream(
                    gradientUpdateStream.value(), errorOutHasBeenComputedEvents);

                bool anyWeightsUpdated = false;
                for (const auto &parameter : parameters) {
                    anyWeightsUpdated |= parameter->applyGradient(batchSize * numBackwardConnections);
                }
                if (anyWeightsUpdated) {
                    gradientUpdateStream.value().putEvent(weightsAreUpToDateEvent);
                    weightsAreUpToDateEventValid = true;
                }
            }
            errorOutHasBeenComputedEvents.clear();
            isStartOfForward = true;
        }

        if (!requirements.needsInputGradient)
            return;

        THOR_THROW_IF_FALSE(previousLayers[connectionNumber].has_value());
        THOR_THROW_IF_FALSE(errorOutputs[connectionNumber].has_value());

        // Propagate the now-ready input gradient to the previous layer on the data stream.
        previousLayers[connectionNumber].value()->backward(errorOutputs[connectionNumber], batchSize);
    }

    // The following abstract methods need to be implemented, and then the layer will work.

    // Weights are up-to-date by end of data stream
    virtual void computeFeatureOut(uint32_t connectionNumber) = 0;

    // Return the completion event and the physical stream that produced errorOut.
    virtual std::optional<detail::ProducerCompletionEvent> computeErrorOut(uint32_t connectionNumber) {
        throw UnsupportedBackwardImplementation("computeErrorOut(...) not implemented.");
    }

    // Error in is up-to-date by the end of the gradient stream.
    // Gradient accumulation must be performed on the gradient stream, for serialization.
    virtual void accumulateWeightsGradient(uint32_t connectionNumber, bool clearGradientFirst) {
        throw UnsupportedBackwardImplementation("accumulateWeightsGradient(...) not implemented.");
    }

    // Return the fused backward completion and the physical stream that produced it.
    // Parameter-gradient accumulation remains serialized by the implementation's chosen stream.
    virtual std::optional<detail::ProducerCompletionEvent> computeErrorOutAccumulateWeightsGradienFused(uint32_t connectionNumber, bool clearWeightsGradientFirstIfFused) {
        throw UnsupportedBackwardImplementation("computeErrorOutAccumulateWeightsGradienFused(...) not implemented.");
    }

    virtual bool usesFusedBackwardImplementation() const { return false; }

    [[nodiscard]] bool hasTrainingEnabledParameter() {
        if (isInferenceOnly())
            return false;
        for (const auto &parameter : parameters) {
            if (parameter != nullptr && parameter->isTrainingEnabled())
                return true;
        }
        return false;
    }

    [[nodiscard]] BackwardRequirements backwardRequirements(uint32_t connectionNumber) {
        THOR_THROW_IF_FALSE(connectionNumber < previousLayers.size());
        THOR_THROW_IF_FALSE(connectionNumber < errorOutputs.size());
        return BackwardRequirements{
            .needsInputGradient = previousLayers[connectionNumber].has_value() && errorOutputs[connectionNumber].has_value(),
            .needsParameterGradients = hasTrainingEnabledParameter(),
        };
    }

   private:
    virtual bool shouldApplyParameterUpdatesForBatch(
        uint32_t validExampleCount) const {
        (void)validExampleCount;
        return true;
    }

   public:
    // Return the name of the layer type
    virtual std::string getLayerType() = 0;
    virtual uint64_t flopCountForward() = 0;
    virtual uint64_t flopCountBackward() = 0;

    // Trainable layers may own runtime-active logical extents whose
    // semantic work depends on the valid row prefix of a partial batch. Default
    // implementations preserve their existing batch-local count; runtime-active
    // implementations can override these overloads without changing execution.
    virtual uint64_t flopCountForward(uint64_t validExampleCount) {
        (void)validExampleCount;
        return flopCountForward();
    }
    virtual uint64_t flopCountBackward(uint64_t validExampleCount) {
        (void)validExampleCount;
        return flopCountBackward();
    }

    // Trainable layers already own batch-local stamped execution state, so
    // their logical-byte surfaces are expressed for the whole current batch.
    // Runtime-active/ragged layers may override the valid-example overload for their
    // specialization; fixed-shape implementations delegate to the no-argument
    // semantic count here.
    uint64_t logicalByteCountForward(uint64_t validExampleCount) override {
        (void)validExampleCount;
        return logicalByteCountForward();
    }
    uint64_t logicalByteCountBackward(uint64_t validExampleCount) override {
        (void)validExampleCount;
        return logicalByteCountBackward();
    }
    virtual uint64_t logicalByteCountForward() {
        return MultiConnectionLayer::logicalByteCountForward(0);
    }
    virtual uint64_t logicalByteCountBackward() {
        return MultiConnectionLayer::logicalByteCountBackward(0);
    }

   public:
    bool isBackPropStub() override {
        // A trainable layer still requires a downstream error tensor when it has
        // parameter gradients to compute, even if no input gradient is requested.
        return !hasTrainingEnabledParameter() && MultiConnectionLayer::isBackPropStub();
    }

    // Setters/Getters
    // -1 when the layer was not given one. Multi-stamp placement, which is to use it, is not supported yet.
    int64_t getStampedId() const { return stampedId; }
    std::optional<Stream> getGradientUpdateStream() const { return gradientUpdateStream; }

    void setGradientUpdateStreamPool(const std::shared_ptr<GradientUpdateStreamPool>& streamPool) {
        THOR_THROW_IF_FALSE(streamPool != nullptr);
        THOR_THROW_IF_FALSE(streamPool->getDeviceNum() == static_cast<uint32_t>(placement.getDeviceNum()));

        if (gradientUpdateStreamPool != nullptr) {
            THOR_THROW_IF_FALSE(gradientUpdateStreamPool == streamPool);
        } else {
            THOR_THROW_IF_FALSE(!gradientUpdateStream.has_value());
            gradientUpdateStreamPool = streamPool;
        }

        // CustomLayer can prepare parameter storage and optimizer expressions
        // while graph connections are being formed, before compileImpl().
        // Attach immediately once model ownership is known.
        attachGradientUpdateStream();
    }

    std::vector<Stream> getProcessingStreams() override {
        // Parameter-gradient accumulation/update work may continue after the
        // ordinary data streams advance, and it can still read feature/error
        // tensors from the current batch. It therefore participates in the
        // stamp's processingFinished reuse barrier.
        std::vector<Stream> processingStreams = MultiConnectionLayer::getProcessingStreams();
        if (gradientUpdateStream.has_value())
            processingStreams.push_back(gradientUpdateStream.value());
        return processingStreams;
    }

    std::vector<Event> getSynchronizeEvents() override {
        std::vector<Event> events;
        std::set<uint64_t> synchronizedStreamIds;
        for (const Stream &stream : streams)
            appendSynchronizeEvent(events, synchronizedStreamIds, stream);
        if (gradientUpdateStream.has_value())
            appendSynchronizeEvent(events, synchronizedStreamIds, gradientUpdateStream.value());
        return events;
    }

   protected:
    virtual PhysicalParameter::StorageContext buildParameterStorageContext() const {
        std::optional<Tensor> aFeatureInput = getFirstPresentTensor(featureInputs);
        THOR_THROW_IF_FALSE(aFeatureInput.has_value());

        std::vector<Tensor> connectedFeatureInputs;
        connectedFeatureInputs.reserve(featureInputs.size());
        for (const auto &featureInput : featureInputs) {
            if (featureInput.has_value())
                connectedFeatureInputs.push_back(featureInput.value());
        }

        return PhysicalParameter::StorageContext(aFeatureInput.value());
    }

    void attachGradientUpdateStream() {
        if (gradientUpdateStream.has_value())
            return;

        if (isInferenceOnly())
            return;

        bool hasTrainingEnabledParameter = false;
        for (const auto& parameter : parameters) {
            if (parameter->isTrainingEnabled()) {
                hasTrainingEnabledParameter = true;
                break;
            }
        }
        if (!hasTrainingEnabledParameter)
            return;

        // Network placement installs one shared pool on every trainable layer in
        // the physical model. Direct implementation-layer tests may compile a
        // layer outside a StampedNetwork; give those standalone layers their own
        // owner-scoped pool as well.
        if (gradientUpdateStreamPool == nullptr) {
            gradientUpdateStreamPool =
                std::make_shared<GradientUpdateStreamPool>(static_cast<uint32_t>(placement.getDeviceNum()));
        }
        if (gradientUpdateStreamPool->onDataStreams()) {
            // The layer's first connected data stream; none connected yet, and the next attach (compile's) takes it.
            for (size_t connection = 0; connection < featureInputs.size() && connection < streams.size(); ++connection) {
                if (featureInputs[connection].has_value()) {
                    gradientUpdateStream = streams[connection];
                    return;
                }
            }
            return;
        }
        gradientUpdateStream = gradientUpdateStreamPool->getNext();
    }

    // Whether the model's gradient work runs on the data streams (Network::setGradientStreamsEnabled(false)): then the
    // gradient-update stream is the layer's data stream, and its backward plans run their stages in order on it.
    [[nodiscard]] bool gradientsOnDataStreams() const {
        return gradientUpdateStreamPool != nullptr && gradientUpdateStreamPool->onDataStreams();
    }

   protected:
    std::vector<Stream> uniqueDataStreams;
    std::shared_ptr<GradientUpdateStreamPool> gradientUpdateStreamPool;
    std::optional<Stream> gradientUpdateStream;
    std::vector<detail::ProducerCompletionEvent> errorOutHasBeenComputedEvents;
    std::vector<Event> errorInputReadyEvents;
    // Backward tensor pool: error inputs shared with other edges, and per connection the point on the gradient-update
    // stream after its last read of the error input.
    std::unordered_set<uint64_t> pooledErrorInputIds;
    std::vector<Event> errorInputLastReadEvents;
    Event weightsAreUpToDateEvent;
    bool weightsAreUpToDateEventValid = false;

    bool isStartOfForward = true;
    bool isStartOfBackward = false;

    uint32_t numBackwardConnectionsMade = 0;
    uint32_t numBackwardConnections = 0;

    TensorPlacement placement;

   private:
    // stampedId is used to identify which layers correspond to which other layers across multiple stamps of the same network.
    // So it is the id of the API layer.
    const int64_t stampedId;

    enum class BackwardGradientMode : uint8_t { Unknown, Unfused, Fused };

    BackwardGradientMode backwardGradientMode = BackwardGradientMode::Unknown;

   private:
    // Using a pattern that includes gradient updates, rather than this one that is wired through MultiConnectionLayer:
    void infer(std::optional<Tensor> inputTensor, std::optional<Tensor> outputTensor, Stream stream, unsigned int connectionNumber) override {
        THOR_UNREACHABLE();
    }
    void backProp(std::optional<Tensor> dataIn,
                  std::optional<Tensor> errorIn,
                  std::optional<Tensor> errorOut,
                  Stream stream,
                  unsigned int connectionNumber) override {
        THOR_UNREACHABLE();
    }
};

}  // namespace ThorImplementation
